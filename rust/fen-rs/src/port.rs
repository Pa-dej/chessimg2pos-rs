//! Adapt Python values to the Rust FEN functions.

#![forbid(unsafe_code)]

use chessimg2pos_fen as fen;
use serde_json::Value;

fn placement(value: &Value) -> Result<&str, String> {
    value.as_str().ok_or_else(|| {
        if value.get("$bytes").is_some() {
            "TypeError: cannot use a string pattern on a bytes-like object".into()
        } else {
            "TypeError: expected string or bytes-like object".into()
        }
    })
}

pub fn expand(p: Value) -> Result<Value, String> {
    Ok(fen::expand(placement(&p)?).into())
}

pub fn compress(p: Value) -> Result<Value, String> {
    Ok(fen::compress(placement(&p)?).into())
}

pub fn flip(p: Value) -> Result<Value, String> {
    Ok(fen::flip(placement(&p)?).into())
}

pub fn to_indices(p: Value) -> Result<Value, String> {
    fen::to_indices(placement(&p)?)
        .map(Value::from)
        .map_err(|symbol| format!("KeyError: {symbol:?}"))
}

const BAD_INDEX: &str = "TypeError: string indices must be integers";
const OUT_OF_RANGE: &str = "IndexError: string index out of range";

fn class_index(value: &Value) -> Result<i64, String> {
    let index = if let Some(flag) = value.as_bool() {
        i64::from(flag)
    } else if let Some(index) = value.as_i64() {
        index
    } else if let Some(digits) = value.get("$int").and_then(Value::as_str) {
        digits
            .parse()
            .map_err(|_| "IndexError: cannot fit 'int' into an index-sized integer")?
    } else {
        return Err(BAD_INDEX.into());
    };
    if (-13..13).contains(&index) {
        Ok(index)
    } else {
        Err(OUT_OF_RANGE.into())
    }
}

pub fn from_indices(idx: Value) -> Result<Value, String> {
    let indices = match &idx {
        Value::Array(values) => values
            .iter()
            .map(class_index)
            .collect::<Result<Vec<_>, _>>()?,
        Value::Object(object) if object.is_empty() => Vec::new(),
        Value::Object(object) if object.contains_key("$int") => {
            return Err("TypeError: 'int' object is not iterable".into());
        }
        Value::Object(object) => {
            if let Some(values) = ["$tuple", "$bytes", "$set"]
                .iter()
                .find_map(|key| object.get(*key).and_then(Value::as_array))
            {
                values
                    .iter()
                    .map(class_index)
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                return Err(BAD_INDEX.into());
            }
        }
        Value::String(text) if text.is_empty() => Vec::new(),
        Value::String(_) => return Err(BAD_INDEX.into()),
        scalar => {
            let name = match scalar {
                Value::Null => "NoneType",
                Value::Bool(_) => "bool",
                Value::Number(number) if number.is_f64() => "float",
                _ => "int",
            };
            return Err(format!("TypeError: '{name}' object is not iterable"));
        }
    };
    fen::from_indices(indices)
        .map(Value::from)
        .map_err(|_| OUT_OF_RANGE.into())
}
