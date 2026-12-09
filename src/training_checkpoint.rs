//! Store model configuration and tensors in a versioned checkpoint archive.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use tch::{Device, Tensor, nn, no_grad};

use crate::onnx::Result;
use crate::training_model::{BoardConfig, LocatorConfig};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Metadata {
    format_version: u32,
    pub board: BoardConfig,
    pub locator: Option<LocatorConfig>,
    pub step: usize,
}

impl Metadata {
    pub fn new(board: BoardConfig, locator: Option<LocatorConfig>, step: usize) -> Self {
        Self {
            format_version: 1,
            board,
            locator,
            step,
        }
    }
}

pub struct Checkpoint {
    pub metadata: Metadata,
    pub tensors: HashMap<String, Tensor>,
    pub optimizer: Option<HashMap<String, Tensor>>,
}

pub fn read_any(path: &Path) -> Result<Checkpoint> {
    if path
        .extension()
        .is_some_and(|extension| matches!(extension.to_str(), Some("pt" | "pth")))
    {
        let legacy = crate::legacy_checkpoint::load_checkpoint(path)?;
        return Ok(Checkpoint {
            metadata: Metadata::new(legacy.board_config, legacy.locator_config, legacy.step),
            tensors: legacy.tensors,
            optimizer: None,
        });
    }
    read(path)
}

pub fn read(path: &Path) -> Result<Checkpoint> {
    let mut archive = zip::ZipArchive::new(File::open(path)?)?;
    let metadata: Metadata = serde_json::from_reader(archive.by_name("metadata.json")?)?;
    if metadata.format_version != 1 {
        return Err(format!("unsupported checkpoint version {}", metadata.format_version).into());
    }
    let tensors = tensor_file(&mut archive, "model.safetensors")?;
    let optimizer = archive
        .index_for_name("optimizer.safetensors")
        .map(|_| tensor_file(&mut archive, "optimizer.safetensors"))
        .transpose()?;
    Ok(Checkpoint {
        metadata,
        tensors,
        optimizer,
    })
}

fn tensor_file(archive: &mut zip::ZipArchive<File>, name: &str) -> Result<HashMap<String, Tensor>> {
    let mut file = tempfile::NamedTempFile::new()?;
    io::copy(&mut archive.by_name(name)?, file.as_file_mut())?;
    Ok(Tensor::read_safetensors(file.path())?.into_iter().collect())
}

pub fn apply(
    store: &nn::VarStore,
    tensors: &HashMap<String, Tensor>,
    resize_locator: bool,
) -> Result<()> {
    no_grad(|| {
        for (name, mut weight) in store.variables() {
            let source = tensors
                .get(&name)
                .ok_or_else(|| format!("checkpoint is missing {name}"))?;
            if source.size() != weight.size() {
                if resize_locator && name.starts_with("locator.head.4.") {
                    continue;
                }
                return Err(format!(
                    "checkpoint tensor {name} has shape {:?}, expected {:?}",
                    source.size(),
                    weight.size()
                )
                .into());
            }
            weight.f_copy_(source)?;
        }
        Ok(())
    })
}

pub fn write(
    path: &Path,
    metadata: Metadata,
    store: &nn::VarStore,
    optimizer: Option<&[(String, Tensor)]>,
) -> Result<()> {
    let parent = path.parent().ok_or("checkpoint has no parent directory")?;
    let mut temporary = tempfile::NamedTempFile::new_in(parent)?;
    let mut archive = zip::ZipWriter::new(temporary.as_file_mut());
    let options =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    archive.start_file("metadata.json", options)?;
    serde_json::to_writer(&mut archive, &metadata)?;
    let weights: Vec<_> = store.variables().into_iter().collect();
    write_tensors(&mut archive, "model.safetensors", &weights, options)?;
    if let Some(optimizer) = optimizer {
        write_tensors(&mut archive, "optimizer.safetensors", optimizer, options)?;
    }
    archive.finish()?.flush()?;
    temporary.as_file().sync_all()?;
    temporary.persist(path)?;
    Ok(())
}

fn write_tensors(
    writer: &mut zip::ZipWriter<&mut File>,
    name: &str,
    tensors: &[(String, Tensor)],
    options: zip::write::SimpleFileOptions,
) -> Result<()> {
    let file = tempfile::NamedTempFile::new()?;
    let cpu: Vec<_> = tensors
        .iter()
        .map(|(name, tensor)| {
            (
                name.as_str(),
                tensor.detach().to_device(Device::Cpu).contiguous(),
            )
        })
        .collect();
    Tensor::write_safetensors(&cpu, file.path())?;
    writer.start_file(name, options)?;
    io::copy(&mut File::open(file.path())?, writer)?;
    Ok(())
}
