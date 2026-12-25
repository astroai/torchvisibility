//! Keywords of tables and columns: names with values, which can be records themselves.

use bolide_base::{DType, Result};

use crate::aips::AipsIo;
use crate::error::{damaged, unsupported};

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
    pub fn len(&self) -> usize {
        match self {
            Values::Bool(values) => values.len(),
            Values::Int(values) => values.len(),
            Values::Float(values) => values.len(),
            Values::Complex(values) => values.len(),
            Values::String(values) => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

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
