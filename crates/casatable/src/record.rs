//! Keywords of tables and columns: names with values, which can be records themselves.

use bolide_base::{DType, Result};

use crate::aips::{AipsIo, Writer};
use crate::cells::volume;
use crate::error::{argument, damaged, unsupported};

/// Records in records. No table comes close, and a damaged one could use up the stack.
const DEEPEST: usize = 50;

/// What a number or a cell is, in the names that casacore uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DataType {
    Bool,
    Char,
    UChar,
    Short,
    UShort,
    Int,
    UInt,
    Int64,
    Float,
    Double,
    Complex,
    DComplex,
    String,
    /// A record in every row, which nothing in a Measurement Set has.
    Record,
}

impl DataType {
    pub(crate) fn from_code(code: i32) -> Result<DataType> {
        use DataType::*;
        const CODES: [DataType; 12] = [
            Bool, Char, UChar, Short, UShort, Int, UInt, Float, Double, Complex, DComplex, String,
        ];
        match code {
            0..=11 => Ok(CODES[code as usize]),
            25 => Ok(Record),
            29 => Ok(Int64),
            _ => Err(damaged!("there is no data type {code}")),
        }
    }

    pub(crate) fn code(self) -> i32 {
        use DataType::*;
        match self {
            Bool => 0,
            Char => 1,
            UChar => 2,
            Short => 3,
            UShort => 4,
            Int => 5,
            UInt => 6,
            Float => 7,
            Double => 8,
            Complex => 9,
            DComplex => 10,
            String => 11,
            Record => 25,
            Int64 => 29,
        }
    }

    /// The type of columns for tensors of this one, if casacore has such numbers.
    pub fn of(dtype: DType) -> Option<DataType> {
        use DataType::*;
        let all = [
            Bool, UChar, Short, UShort, Int, UInt, Int64, Float, Double, Complex, DComplex,
        ];
        all.into_iter().find(|here| here.dtype() == Some(dtype))
    }

    /// The type that tensors have for it. There is none for strings and records.
    pub fn dtype(self) -> Option<DType> {
        use DataType::*;
        Some(match self {
            Bool => DType::Bool,
            Char => DType::Int8,
            UChar => DType::UInt8,
            Short => DType::Int16,
            UShort => DType::UInt16,
            Int => DType::Int32,
            UInt => DType::UInt32,
            Int64 => DType::Int64,
            Float => DType::Float32,
            Double => DType::Float64,
            Complex => DType::Complex64,
            DComplex => DType::Complex128,
            String | Record => return None,
        })
    }
}

/// Values of an array, in the order of the file.
#[derive(Clone, Debug, PartialEq)]
pub enum Values {
    Bool(Vec<bool>),
    Int(Vec<i64>),
    Float(Vec<f64>),
    Complex(Vec<(f64, f64)>),
    String(Vec<String>),
}

impl Values {
    fn read(io: &mut AipsIo, dtype: DataType, n: usize) -> Result<Values> {
        use DataType::*;
        Ok(match dtype {
            Bool => Values::Bool(io.bools(n)?),
            Char => Values::Int(io.list(n, 1, |io| Ok(io.i8()?.into()))?),
            UChar => Values::Int(io.list(n, 1, |io| Ok(io.u8()?.into()))?),
            Short => Values::Int(io.list(n, 2, |io| Ok(io.i16()?.into()))?),
            UShort => Values::Int(io.list(n, 2, |io| Ok(io.u16()?.into()))?),
            Int => Values::Int(io.list(n, 4, |io| Ok(io.i32()?.into()))?),
            UInt => Values::Int(io.list(n, 4, |io| Ok(io.u32()?.into()))?),
            Int64 => Values::Int(io.list(n, 8, AipsIo::i64)?),
            Float => Values::Float(io.list(n, 4, |io| Ok(io.f32()?.into()))?),
            Double => Values::Float(io.list(n, 8, AipsIo::f64)?),
            Complex => Values::Complex(io.list(n, 8, |io| Ok((io.f32()?.into(), io.f32()?.into())))?),
            DComplex => Values::Complex(io.list(n, 16, |io| Ok((io.f64()?, io.f64()?)))?),
            String => Values::String(io.list(n, 4, AipsIo::string)?),
            Record => return Err(damaged!("a record cannot be the value of an array")),
        })
    }

    fn len(&self) -> usize {
        match self {
            Values::Bool(values) => values.len(),
            Values::Int(values) => values.len(),
            Values::Float(values) => values.len(),
            Values::Complex(values) => values.len(),
            Values::String(values) => values.len(),
        }
    }

    /// Write them in this type, which is an error if it cannot have them.
    pub(crate) fn write(&self, io: &mut Writer, dtype: DataType) -> Result<()> {
        use DataType::*;
        let wrong = || argument!("{self:?} cannot be a keyword of the type {dtype:?}");
        /// Whole numbers that fit into another type.
        macro_rules! whole {
            ($values:expr, $type:ty) => {
                for &value in $values {
                    io.number(<$type>::try_from(value).map_err(|_| wrong())?.to_le_bytes());
                }
            };
        }
        match (self, dtype) {
            (Values::Bool(values), Bool) => {
                for bits in values.chunks(8) {
                    io.u8(bits.iter().rev().fold(0, |byte, &bit| byte << 1 | u8::from(bit)));
                }
            }
            (Values::Int(values), Char) => whole!(values, i8),
            (Values::Int(values), UChar) => whole!(values, u8),
            (Values::Int(values), Short) => whole!(values, i16),
            (Values::Int(values), UShort) => whole!(values, u16),
            (Values::Int(values), Int) => whole!(values, i32),
            (Values::Int(values), UInt) => whole!(values, u32),
            (Values::Int(values), Int64) => whole!(values, i64),
            (Values::Float(values), Float) => {
                for &value in values {
                    io.number((value as f32).to_le_bytes());
                }
            }
            (Values::Float(values), Double) => {
                for &value in values {
                    io.number(value.to_le_bytes());
                }
            }
            (Values::Complex(values), Complex) => {
                for &(re, im) in values {
                    io.number((re as f32).to_le_bytes()).number((im as f32).to_le_bytes());
                }
            }
            (Values::Complex(values), DComplex) => {
                for &(re, im) in values {
                    io.number(re.to_le_bytes()).number(im.to_le_bytes());
                }
            }
            (Values::String(values), String) => {
                for value in values {
                    io.string(value);
                }
            }
            _ => return Err(wrong()),
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Scalar(DataType, Values),
    /// The shape has the slowest axis first, as in PyTorch and NumPy.
    Array {
        dtype: DataType,
        shape: Vec<usize>,
        values: Values,
    },
    /// The name of another table, as it is written in the file. [`crate::Table::subtable`] opens it.
    Table(String),
    Record(Record),
}

impl Value {
    pub fn text(text: impl Into<String>) -> Value {
        Value::Scalar(DataType::String, Values::String(vec![text.into()]))
    }

    pub fn texts(texts: Vec<String>) -> Value {
        Value::Array {
            dtype: DataType::String,
            shape: vec![texts.len()],
            values: Values::String(texts),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Scalar(_, Values::String(values)) => values.first().map(String::as_str),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Record {
    pub fields: Vec<(String, Value)>,
}

/// What a record holds. It is written in front of the values.
struct Description {
    fields: Vec<(String, Kind)>,
}

enum Kind {
    Scalar(DataType),
    Array(DataType),
    Table,
    Record(Description),
}

impl Record {
    pub fn get(&self, name: &str) -> Option<&Value> {
        self.fields.iter().find(|field| field.0 == name).map(|field| &field.1)
    }

    pub(crate) fn read(io: &mut AipsIo) -> Result<Record> {
        Record::read_at_depth(io, 0)
    }

    /// Set a field, in the place of the one that has this name.
    pub fn set(&mut self, name: &str, value: Value) {
        match self.fields.iter_mut().find(|field| field.0 == name) {
            Some(field) => field.1 = value,
            None => self.fields.push((name.to_owned(), value)),
        }
    }

    /// Write it as `name`, which is `TableRecord`, or `Record` outside of the keywords of tables.
    pub(crate) fn write(&self, io: &mut Writer, name: &str) -> Result<()> {
        io.start(name, 1).start("RecordDesc", 2).count(self.fields.len());
        for (name, value) in &self.fields {
            io.string(name);
            match value {
                Value::Scalar(dtype, _) => io.i32(dtype.code()),
                Value::Array { dtype, .. } => {
                    // Arrays of any shape have this one.
                    let code = if *dtype == DataType::Int64 {
                        30
                    } else {
                        dtype.code() + 13
                    };
                    io.i32(code).start("IPosition", 1).u32(1).i32(-1).end()
                }
                Value::Table(_) => io.i32(12).string(""),
                // An empty description stands for a record that brings its own.
                Value::Record(_) => io.i32(25).start("RecordDesc", 2).u32(0).end(),
            };
            io.string("");
        }
        // Fields can be added later.
        io.end().i32(1);
        for (name, value) in &self.fields {
            let mut write = || match value {
                Value::Scalar(dtype, values) if values.len() == 1 => values.write(io, *dtype),
                Value::Array { dtype, shape, values } if volume(shape)? == values.len() && !shape.is_empty() => {
                    io.start("Array", 3).count(shape.len());
                    for &n in shape.iter().rev() {
                        io.count(n);
                    }
                    io.count(values.len());
                    values.write(io, *dtype)?;
                    io.end();
                    Ok(())
                }
                Value::Table(name) => {
                    io.string(name);
                    Ok(())
                }
                Value::Record(record) => record.write(io, "TableRecord"),
                _ => Err(argument!("the values do not have the shape that the keyword says")),
            };
            write().map_err(|error| error.at(format_args!("the keyword {name}")))?;
        }
        io.end();
        Ok(())
    }

    fn read_at_depth(io: &mut AipsIo, depth: usize) -> Result<Record> {
        let name = io.next_name()?;
        if name.ends_with("KeywordSet") {
            return Err(unsupported!(
                "the keywords are written as {name}, which casacore stopped using in 1995"
            ));
        }
        // Records outside of the keywords of tables have another name, and the same content.
        let object = io.start(if name == "Record" { "Record" } else { "TableRecord" })?;
        let description = Description::read(io, depth)?;
        io.i32()?; // whether fields can be added
        let record = Record::values(io, &description, depth)?;
        io.end(object)?;
        Ok(record)
    }

    fn values(io: &mut AipsIo, description: &Description, depth: usize) -> Result<Record> {
        if depth > DEEPEST {
            return Err(damaged!("there are more than {DEEPEST} records in each other"));
        }
        let mut fields = Vec::with_capacity(description.fields.len());
        for (name, kind) in &description.fields {
            let value = match kind {
                Kind::Scalar(dtype) => Value::Scalar(*dtype, Values::read(io, *dtype, 1)?),
                Kind::Array(dtype) => array(io, *dtype)?,
                Kind::Table => Value::Table(io.string()?),
                // An empty description stands for a record that brings its own.
                Kind::Record(inner) if inner.fields.is_empty() => Value::Record(Record::read_at_depth(io, depth + 1)?),
                Kind::Record(inner) => Value::Record(Record::values(io, inner, depth + 1)?),
            };
            fields.push((name.clone(), value));
        }
        Ok(Record { fields })
    }
}

impl Description {
    fn read(io: &mut AipsIo, depth: usize) -> Result<Description> {
        if depth > DEEPEST {
            return Err(damaged!("there are more than {DEEPEST} records in each other"));
        }
        let object = io.start("RecordDesc")?;
        let n = io.u32()? as usize;
        let version = object.version;
        let fields = io.list(n, 8, |io| {
            let name = io.string()?;
            let kind = match io.i32()? {
                12 => {
                    io.string()?; // the name of a description, which nothing needs
                    Kind::Table
                }
                code @ (13..=24 | 30) => {
                    io.position_object()?; // the array itself has its shape again
                    Kind::Array(DataType::from_code(if code == 30 { 29 } else { code - 13 })?)
                }
                25 => Kind::Record(Description::read(io, depth + 1)?),
                code => Kind::Scalar(DataType::from_code(code)?),
            };
            if version > 1 {
                io.string()?; // a comment
            }
            Ok((name, kind))
        })?;
        io.end(object)?;
        Ok(Description { fields })
    }
}

fn array(io: &mut AipsIo, dtype: DataType) -> Result<Value> {
    // Files from before 2000 name the type as well, as in Array<Int>.
    let name = io.next_name()?;
    let object = io.start(if name.starts_with("Array<") { &name } else { "Array" })?;
    let ndim = io.u32()? as usize;
    if object.version < 3 {
        io.list(ndim, 4, AipsIo::i32)?; // the origin, which casacore ignores as well
    }
    let mut shape = io.list(ndim, 4, |io| Ok(io.u32()? as usize))?;
    let n = io.u32()? as usize;
    // An array without axes has no values.
    let wanted = if ndim == 0 {
        Some(0)
    } else {
        shape.iter().try_fold(1usize, |all, &n| all.checked_mul(n))
    };
    if wanted != Some(n) {
        return Err(damaged!("an array of shape {shape:?} has {n} values"));
    }
    shape.reverse();
    let values = Values::read(io, dtype, n)?;
    io.end(object)?;
    Ok(Value::Array { dtype, shape, values })
}
