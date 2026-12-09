//! Read the tensor-only zip archives written by PyTorch's torch.save.

use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::io::{BufReader, Cursor, Read};
use std::path::Path;

use candle_core::pickle::{Object, Stack};
use tch::{Kind, Tensor};
use zip::ZipArchive;

use crate::training_model::{BoardConfig, LocatorConfig};

pub type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const MAX_METADATA: u64 = 8 * 1024 * 1024;
const MAX_TENSOR_BYTES: usize = 1024 * 1024 * 1024;
const MAX_OBJECT_NODES: usize = 250_000;

pub struct LegacyCheckpoint {
    pub board_config: BoardConfig,
    pub locator_config: Option<LocatorConfig>,
    pub tensors: HashMap<String, Tensor>,
    pub step: usize,
}

pub fn load_checkpoint(path: &Path) -> Result<LegacyCheckpoint> {
    let (mut archive, prefix, metadata) = open_checkpoint(path)?;
    let metadata = dictionary(&metadata)?;
    let board_config: BoardConfig = parse_config(required(&metadata, "board_config")?)?;
    let board = dictionary(required(&metadata, "board")?)?;
    let locator = match metadata.get("locator") {
        None | Some(Object::None) => None,
        Some(object) => {
            let values = dictionary(object)?;
            (!values.is_empty()).then_some(values)
        }
    };
    let locator_config = locator
        .as_ref()
        .map(|_| parse_config(required(&metadata, "locator_config")?))
        .transpose()?;
    let step = metadata
        .get("step")
        .map(|value| integer(value).and_then(|step| Ok(usize::try_from(step)?)))
        .transpose()?
        .unwrap_or(0);
    let mut budget = MAX_TENSOR_BYTES;
    let mut tensors = read_tensors(&mut archive, &prefix, board, "board.", &mut budget)?;
    if let Some(locator) = locator {
        tensors.extend(read_tensors(
            &mut archive,
            &prefix,
            locator,
            "locator.",
            &mut budget,
        )?);
    }
    validate_board_dimensions(board_config, &tensors)?;
    Ok(LegacyCheckpoint {
        board_config,
        locator_config,
        tensors,
        step,
    })
}

/// Read a flat model state dictionary, such as a TorchVision pretrained file.
pub fn load_state_dict(path: &Path) -> Result<HashMap<String, Tensor>> {
    let (mut archive, prefix, metadata) = open_checkpoint(path)?;
    let mut budget = MAX_TENSOR_BYTES;
    read_tensors(
        &mut archive,
        &prefix,
        dictionary(&metadata)?,
        "",
        &mut budget,
    )
}

type CheckpointArchive = ZipArchive<BufReader<File>>;

fn open_checkpoint(path: &Path) -> Result<(CheckpointArchive, String, Object)> {
    let mut archive = ZipArchive::new(BufReader::new(File::open(path)?))?;
    let metadata_name = {
        let mut candidates = archive
            .file_names()
            .filter(|name| name.ends_with("/data.pkl"));
        let name = candidates.next().ok_or("checkpoint has no data.pkl")?;
        if candidates.next().is_some() {
            return Err("checkpoint has multiple data.pkl records".into());
        }
        name.to_owned()
    };
    let prefix = metadata_name
        .strip_suffix("/data.pkl")
        .ok_or("invalid data.pkl name")?
        .to_owned();
    if let Ok(file) = archive.by_name(&format!("{prefix}/byteorder")) {
        let mut order = String::new();
        file.take(16).read_to_string(&mut order)?;
        if order != "little" || cfg!(target_endian = "big") {
            return Err("checkpoint requires little-endian tensor storage".into());
        }
    }
    let mut file = archive.by_name(&metadata_name)?;
    if file.size() > MAX_METADATA {
        return Err("checkpoint metadata exceeds 8 MiB".into());
    }
    let mut data = Vec::new();
    file.by_ref()
        .take(MAX_METADATA + 1)
        .read_to_end(&mut data)?;
    drop(file);
    if data.len() as u64 > MAX_METADATA {
        return Err("checkpoint metadata exceeds 8 MiB".into());
    }
    let metadata = parse_pickle(&data)?;
    Ok((archive, prefix, metadata))
}

fn parse_pickle(data: &[u8]) -> Result<Object> {
    let mut cursor = Cursor::new(data);
    let mut stack = Stack::empty();
    let mut memo_cost = HashMap::new();
    let mut clone_budget = 2_000_000_usize;
    loop {
        let rest = &data[cursor.position() as usize..];
        match rest {
            [0x80, version, ..] if *version != 2 => {
                return Err(format!("unsupported checkpoint pickle protocol {version}").into());
            }
            [b'X', a, b, c, d, contents @ ..] => {
                if u32::from_le_bytes([*a, *b, *c, *d]) as usize > contents.len() {
                    return Err("checkpoint string exceeds metadata length".into());
                }
            }
            [0x8a, size, ..] if *size > 8 => {
                return Err("checkpoint integer exceeds 64 bits".into());
            }
            [b'c', global @ ..] => validate_global(global)?,
            [b'q', id, ..] => {
                memoize(&stack, &mut memo_cost, &mut clone_budget, u32::from(*id))?;
            }
            [b'r', a, b, c, d, ..] => {
                memoize(
                    &stack,
                    &mut memo_cost,
                    &mut clone_budget,
                    u32::from_le_bytes([*a, *b, *c, *d]),
                )?;
            }
            [b'h', id, ..] => {
                consume_memo(&memo_cost, &mut clone_budget, u32::from(*id))?;
            }
            [b'j', a, b, c, d, ..] => {
                consume_memo(
                    &memo_cost,
                    &mut clone_budget,
                    u32::from_le_bytes([*a, *b, *c, *d]),
                )?;
            }
            [0x81 | b'd', ..] => return Err("unsupported checkpoint pickle operation".into()),
            _ => {}
        }
        if stack.read(&mut cursor)? {
            if stack.stack().len() != 1 || cursor.position() != data.len() as u64 {
                return Err("invalid terminal checkpoint pickle state".into());
            }
            return Ok(stack.finalize()?);
        }
        if stack.stack().len() > MAX_OBJECT_NODES {
            return Err("too many checkpoint pickle values".into());
        }
        if matches!(
            rest.first(),
            Some(b't' | b'Q' | b'R' | b's' | b'u' | b'b' | b'a' | b'e' | 0x85..=0x87)
        ) {
            let value = stack
                .stack()
                .last()
                .ok_or("missing checkpoint pickle value")?;
            object_cost(value)?;
        }
    }
}

fn validate_global(data: &[u8]) -> Result<()> {
    let mut parts = data.splitn(3, |&byte| byte == b'\n');
    let module = parts.next().ok_or("missing checkpoint pickle module")?;
    let name = parts.next().ok_or("missing checkpoint pickle global")?;
    let _ = parts
        .next()
        .ok_or("unterminated checkpoint pickle global")?;
    if matches!(
        (module, name),
        (b"collections", b"OrderedDict") | (b"torch._utils", b"_rebuild_tensor_v2")
    ) || (module == b"torch" && kind_for_storage(name).is_some())
    {
        return Ok(());
    }
    Err(format!(
        "unsupported checkpoint pickle global: {}.{}",
        String::from_utf8_lossy(&module[..module.len().min(128)]),
        String::from_utf8_lossy(&name[..name.len().min(128)])
    )
    .into())
}

fn memoize(
    stack: &Stack,
    memo_cost: &mut HashMap<u32, usize>,
    budget: &mut usize,
    id: u32,
) -> Result<()> {
    let value = stack
        .stack()
        .last()
        .ok_or("missing checkpoint memo value")?;
    let cost = object_cost(value)?;
    charge(budget, cost, "checkpoint pickle memo limit exceeded")?;
    memo_cost.insert(id, cost);
    Ok(())
}

fn consume_memo(memo_cost: &HashMap<u32, usize>, budget: &mut usize, id: u32) -> Result<()> {
    let cost = *memo_cost.get(&id).ok_or("missing checkpoint memo slot")?;
    charge(budget, cost, "checkpoint pickle memo limit exceeded")
}

fn object_cost(value: &Object) -> Result<usize> {
    fn visit(value: &Object, depth: usize, budget: &mut usize) -> Result<()> {
        if depth > 64 {
            return Err("checkpoint metadata is nested too deeply".into());
        }
        let cost = match value {
            Object::Unicode(name) => 1 + name.len().div_ceil(32),
            _ => 1,
        };
        charge(budget, cost, "checkpoint metadata has too many values")?;
        match value {
            Object::Tuple(values) | Object::List(values) => {
                for value in values {
                    visit(value, depth + 1, budget)?;
                }
            }
            Object::Dict(values) => {
                for (key, value) in values {
                    visit(key, depth + 1, budget)?;
                    visit(value, depth + 1, budget)?;
                }
            }
            Object::Reduce { callable, args } | Object::Build { callable, args } => {
                visit(callable, depth + 1, budget)?;
                visit(args, depth + 1, budget)?;
            }
            Object::PersistentLoad(value) => visit(value, depth + 1, budget)?,
            _ => {}
        }
        Ok(())
    }
    let mut budget = MAX_OBJECT_NODES;
    visit(value, 0, &mut budget)?;
    Ok(MAX_OBJECT_NODES - budget)
}

fn charge(budget: &mut usize, amount: usize, message: &'static str) -> Result<()> {
    *budget = budget.checked_sub(amount).ok_or(message)?;
    Ok(())
}

fn dictionary(value: &Object) -> Result<HashMap<&str, &Object>> {
    let Object::Dict(pairs) = value else {
        return Err("expected checkpoint dictionary".into());
    };
    let mut dict = HashMap::with_capacity(pairs.len());
    for (name, value) in pairs {
        let name = string(name)?;
        if dict.insert(name, value).is_some() {
            return Err(format!("duplicate checkpoint key {name}").into());
        }
    }
    Ok(dict)
}

fn required<'a>(dict: &HashMap<&str, &'a Object>, name: &str) -> Result<&'a Object> {
    dict.get(name)
        .copied()
        .ok_or_else(|| format!("missing checkpoint key {name}").into())
}

fn parse_config<T: serde::de::DeserializeOwned>(value: &Object) -> Result<T> {
    let mut config = serde_json::Map::new();
    for (name, value) in dictionary(value)? {
        let scalar = match value {
            Object::Unicode(value) => serde_json::Value::from(value.as_str()),
            Object::Int(value) => serde_json::Value::from(*value),
            Object::Long(value) => serde_json::Value::from(*value),
            _ => return Err(format!("invalid checkpoint config field {name}").into()),
        };
        config.insert(name.to_owned(), scalar);
    }
    Ok(serde_json::from_value(serde_json::Value::Object(config))?)
}

fn string(value: &Object) -> Result<&str> {
    match value {
        Object::Unicode(value) => Ok(value),
        _ => Err("expected checkpoint string".into()),
    }
}

fn integer(value: &Object) -> Result<i64> {
    match value {
        Object::Int(value) => Ok(i64::from(*value)),
        Object::Long(value) => Ok(*value),
        _ => Err("expected checkpoint integer".into()),
    }
}

fn dimensions(value: &Object) -> Result<Vec<i64>> {
    let Object::Tuple(values) = value else {
        return Err("expected checkpoint tensor dimensions".into());
    };
    if values.len() > 8 {
        return Err("checkpoint tensor rank exceeds 8".into());
    }
    values.iter().map(integer).collect()
}

fn kind_for_storage(name: &[u8]) -> Option<Kind> {
    match name {
        b"FloatStorage" => Some(Kind::Float),
        b"DoubleStorage" => Some(Kind::Double),
        b"HalfStorage" => Some(Kind::Half),
        b"BFloat16Storage" => Some(Kind::BFloat16),
        b"LongStorage" => Some(Kind::Int64),
        b"IntStorage" => Some(Kind::Int),
        b"ShortStorage" => Some(Kind::Int16),
        b"CharStorage" => Some(Kind::Int8),
        b"ByteStorage" => Some(Kind::Uint8),
        b"BoolStorage" => Some(Kind::Bool),
        _ => None,
    }
}

fn read_tensors(
    archive: &mut CheckpointArchive,
    prefix: &str,
    state: HashMap<&str, &Object>,
    key_prefix: &str,
    budget: &mut usize,
) -> Result<HashMap<String, Tensor>> {
    state
        .into_iter()
        .filter(|(name, _)| *name != "_metadata")
        .map(|(name, value)| {
            let tensor = read_tensor(archive, prefix, value, budget)
                .map_err(|error| format!("checkpoint tensor {name}: {error}"))?;
            Ok((format!("{key_prefix}{name}"), tensor))
        })
        .collect()
}

fn read_tensor(
    archive: &mut CheckpointArchive,
    prefix: &str,
    value: &Object,
    budget: &mut usize,
) -> Result<Tensor> {
    let Object::Reduce { callable, args } = value else {
        return Err("expected a torch tensor".into());
    };
    let Object::Class {
        module_name,
        class_name,
    } = callable.as_ref()
    else {
        return Err("invalid tensor builder".into());
    };
    if module_name != "torch._utils" || class_name != "_rebuild_tensor_v2" {
        return Err("unsupported tensor builder".into());
    }
    let Object::Tuple(parts) = args.as_ref() else {
        return Err("invalid tensor arguments".into());
    };
    let [
        Object::PersistentLoad(storage),
        offset,
        size,
        stride,
        Object::Bool(_),
        Object::Dict(_),
        ..,
    ] = parts.as_slice()
    else {
        return Err("invalid tensor arguments".into());
    };
    let Object::Tuple(storage) = storage.as_ref() else {
        return Err("invalid tensor storage".into());
    };
    let [
        tag,
        Object::Class {
            module_name,
            class_name,
        },
        key,
        device,
        elements,
    ] = storage.as_slice()
    else {
        return Err("invalid tensor storage".into());
    };
    if string(tag)? != "storage" || module_name != "torch" {
        return Err("invalid tensor storage type".into());
    }
    let kind = kind_for_storage(class_name.as_bytes()).ok_or("unsupported tensor data type")?;
    let key = string(key)?;
    let _ = string(device)?;
    if key.is_empty() || !key.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err("invalid tensor storage key".into());
    }
    let storage_elements = usize::try_from(integer(elements)?)?;
    let storage_bytes = storage_elements
        .checked_mul(kind.elt_size_in_bytes())
        .ok_or("tensor storage is too large")?;
    let offset = integer(offset)?;
    let size = dimensions(size)?;
    let stride = dimensions(stride)?;
    validate_layout(&size, &stride, offset, storage_elements)?;
    charge(budget, storage_bytes, "checkpoint tensors exceed 1 GiB")?;
    let mut file = archive.by_name(&format!("{prefix}/data/{key}"))?;
    if file.size() != storage_bytes as u64 {
        return Err("tensor storage length does not match checkpoint metadata".into());
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(storage_bytes)?;
    file.by_ref()
        .take(storage_bytes as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() != storage_bytes {
        return Err("tensor storage is truncated".into());
    }
    let tensor = Tensor::f_from_data_size(&bytes, &[storage_elements as i64], kind)?;
    Ok(tensor
        .f_as_strided(&size, &stride, Some(offset))?
        .f_contiguous()?)
}

fn validate_layout(size: &[i64], stride: &[i64], offset: i64, storage: usize) -> Result<()> {
    if offset < 0 || size.len() != stride.len() {
        return Err("invalid tensor layout".into());
    }
    let mut extent = offset as u64;
    let mut elements = 1_u64;
    for (&size, &stride) in size.iter().zip(stride) {
        let size = u64::try_from(size)?;
        let stride = u64::try_from(stride)?;
        extent = extent
            .checked_add(
                size.saturating_sub(1)
                    .checked_mul(stride)
                    .ok_or("tensor stride overflow")?,
            )
            .ok_or("tensor stride overflow")?;
        elements = elements.checked_mul(size).ok_or("tensor size overflow")?;
    }
    if elements > storage as u64 || (elements != 0 && extent >= storage as u64) {
        return Err("tensor layout exceeds its storage".into());
    }
    Ok(())
}

pub(crate) fn validate_board_dimensions(
    config: BoardConfig,
    tensors: &HashMap<String, Tensor>,
) -> Result<()> {
    let BoardConfig {
        d, layers, heads, ..
    } = config;
    let hidden = d
        .checked_mul(4)
        .ok_or("invalid board transformer dimensions")?;
    if d <= 0 || heads <= 0 || d % heads != 0 || layers == 0 || layers > tensors.len() {
        return Err("invalid board transformer dimensions".into());
    }
    for index in 0..layers {
        let name = format!("board.encoder.layers.{index}.linear1.weight");
        if !tensors
            .get(&name)
            .is_some_and(|tensor| tensor.size() == [hidden, d])
        {
            return Err(format!("checkpoint tensor {name} does not match board config").into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_checkpoint_globals_outside_tensor_grammar() {
        let error = parse_pickle(b"\x80\x02cunknown_module\nunknown_type\n).").unwrap_err();
        assert!(
            error
                .to_string()
                .contains("unsupported checkpoint pickle global")
        );
    }

    #[test]
    fn rejects_truncated_unicode_before_decoding() {
        let error = parse_pickle(b"\x80\x02X\xff\xff\xff\x7f.").unwrap_err();
        assert!(error.to_string().contains("exceeds metadata length"));
    }
}
