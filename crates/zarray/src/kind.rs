//! What the values of an array are.

use bolide_base::{DType, Result};
use serde_json::Value;

use crate::error::{argument, damaged, unsupported};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Number(DType),
    /// Text with room for so many letters, each of which has 4 bytes.
    Letters(usize),
    /// Text in so many bytes.
    Bytes(usize),
    /// Text of any length.
    Text,
}

impl Kind {
    /// From a name of version 2 as in NumPy, such as `<f4`. It also says whether the bytes are swapped.
    pub fn version_2(name: &str) -> Result<(Kind, bool)> {
        let unknown = || unsupported!("there is no type {name:?}");
        let (order, rest) = name.split_at_checked(1).ok_or_else(unknown)?;
        let (letter, size) = rest.split_at_checked(1).ok_or_else(unknown)?;
        if (order, letter) == ("|", "O") {
            return Ok((Kind::Text, false));
        }
        let size: usize = size.parse().map_err(|_| unknown())?;
        let kind = match (letter, size) {
            ("b", 1) => Kind::Number(DType::Bool),
            ("i", 1) => Kind::Number(DType::Int8),
            ("i", 2) => Kind::Number(DType::Int16),
            ("i", 4) => Kind::Number(DType::Int32),
            ("i", 8) => Kind::Number(DType::Int64),
            ("u", 1) => Kind::Number(DType::UInt8),
            ("u", 2) => Kind::Number(DType::UInt16),
            ("u", 4) => Kind::Number(DType::UInt32),
            ("u", 8) => Kind::Number(DType::UInt64),
            ("f", 4) => Kind::Number(DType::Float32),
            ("f", 8) => Kind::Number(DType::Float64),
            ("c", 8) => Kind::Number(DType::Complex64),
            ("c", 16) => Kind::Number(DType::Complex128),
            ("U", 1..=0xffff) => Kind::Letters(size),
            ("S", 1..=0xffff) => Kind::Bytes(size),
            _ => return Err(unknown()),
        };
        let is_big = match order {
            "<" => false,
            ">" => true,
            "|" => cfg!(target_endian = "big"),
            _ => return Err(unknown()),
        };
        Ok((kind, is_big != cfg!(target_endian = "big")))
    }

    pub fn version_3(about: &Value) -> Result<Kind> {
        let name = about.as_str().or(about.get("name").and_then(Value::as_str));
        let length = || {
            let length = about.pointer("/configuration/length_bytes").and_then(Value::as_u64);
            let length = length.filter(|length| (1..1 << 18).contains(length));
            length
                .map(|length| length as usize)
                .ok_or_else(|| damaged!("text needs a length, and has {about}"))
        };
        Ok(match name {
            Some("fixed_length_utf32") => Kind::Letters(length()?.div_ceil(4)),
            Some("null_terminated_bytes") => Kind::Bytes(length()?),
            Some("string") => Kind::Text,
            Some(name) if DType::named(name).is_some() => Kind::Number(DType::named(name).unwrap()),
            _ => return Err(unsupported!("there is no type {about}")),
        })
    }

    pub fn dtype(self) -> Result<DType> {
        match self {
            Kind::Number(dtype) => Ok(dtype),
            _ => Err(argument!("this is text, which tensors cannot have")),
        }
    }

    /// Bytes of a value. Text of any length has no such number.
    pub fn size(self) -> Option<usize> {
        match self {
            Kind::Number(dtype) => Some(dtype.size()),
            Kind::Letters(n) => Some(4 * n),
            Kind::Bytes(n) => Some(n),
            Kind::Text => None,
        }
    }

    /// Bytes of what is swapped in another order of bytes.
    pub fn unit(self) -> usize {
        match self {
            Kind::Number(dtype) => dtype.unit(),
            Kind::Letters(_) => 4,
            _ => 1,
        }
    }

    /// The bytes of the value that chunks have which nobody wrote.
    pub fn fill(self, value: &Value) -> Result<Vec<u8>> {
        let size = self.size().unwrap_or(0);
        let Kind::Number(dtype) = self else {
            return match value {
                Value::Null => Ok(vec![0; size]),
                Value::String(text) if text.is_empty() => Ok(vec![0; size]),
                _ => Err(unsupported!("empty text is {value}")),
            };
        };
        if value.is_null() {
            return Ok(vec![0; size]);
        }
        let wrong = || damaged!("the value {value} of empty chunks is no {}", dtype.name());
        let float = |value: &Value| match value.as_str() {
            Some("NaN") => Some(f64::NAN),
            Some("Infinity") => Some(f64::INFINITY),
            Some("-Infinity") => Some(f64::NEG_INFINITY),
            Some(_) => None,
            None => value.as_f64(),
        };
        let pair = || match value.as_array().map(Vec::as_slice) {
            Some([real, imaginary]) => Some((float(real)?, float(imaginary)?)),
            _ => float(value).map(|real| (real, 0.0)),
        };
        let whole = || {
            // Some writers put a decimal point behind whole numbers.
            let float = || {
                value
                    .as_f64()
                    .filter(|number| number.fract() == 0.0)
                    .map(|number| number as i128)
            };
            let whole = value.as_i64().map(i128::from).or(value.as_u64().map(i128::from));
            whole.or_else(float).or(value.as_bool().map(i128::from))
        };
        let bytes = match dtype {
            DType::Float32 => float(value).map(|x| (x as f32).to_ne_bytes().to_vec()),
            DType::Float64 => float(value).map(|x| x.to_ne_bytes().to_vec()),
            DType::Complex64 => pair().map(|(re, im)| [(re as f32).to_ne_bytes(), (im as f32).to_ne_bytes()].concat()),
            DType::Complex128 => pair().map(|(re, im)| [re.to_ne_bytes(), im.to_ne_bytes()].concat()),
            DType::Bool => whole().map(|x| vec![u8::from(x != 0)]),
            DType::Int8 => whole()
                .and_then(|x| i8::try_from(x).ok())
                .map(|x| x.to_ne_bytes().to_vec()),
            DType::UInt8 => whole().and_then(|x| u8::try_from(x).ok()).map(|x| vec![x]),
            DType::Int16 => whole()
                .and_then(|x| i16::try_from(x).ok())
                .map(|x| x.to_ne_bytes().to_vec()),
            DType::UInt16 => whole()
                .and_then(|x| u16::try_from(x).ok())
                .map(|x| x.to_ne_bytes().to_vec()),
            DType::Int32 => whole()
                .and_then(|x| i32::try_from(x).ok())
                .map(|x| x.to_ne_bytes().to_vec()),
            DType::UInt32 => whole()
                .and_then(|x| u32::try_from(x).ok())
                .map(|x| x.to_ne_bytes().to_vec()),
            DType::Int64 => whole()
                .and_then(|x| i64::try_from(x).ok())
                .map(|x| x.to_ne_bytes().to_vec()),
            DType::UInt64 => whole()
                .and_then(|x| u64::try_from(x).ok())
                .map(|x| x.to_ne_bytes().to_vec()),
            _ => None,
        };
        bytes.ok_or_else(wrong)
    }
}
