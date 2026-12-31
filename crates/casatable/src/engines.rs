//! Columns that have no files of their own. Their values are made from those of another column in the same table, such as
//! numbers of 16 bits with a scale and an offset, or are those of a column in another table.

use std::ops::Range;
use std::sync::Arc;

use bolide_base::{Array, DType, Element, Result};
use bolide_gather::Goal;

use crate::cells::{Rows, Section, Span};
use crate::description::ColumnDescription;
use crate::error::{damaged, unsupported};
use crate::manager::{Context, Edit, Lazy, StorageManager};
use crate::record::{DataType, Record, Value, Values};
use crate::table::{Column, Table};

/// So many bytes of the other column are read before they are unpacked, or one row.
const TOGETHER: usize = 1 << 19;

/// Whether a storage manager has its values from other columns.
pub(crate) fn is_engine(kind: &str) -> bool {
    let name = kind.split('<').next().unwrap_or_default();
    matches!(
        name,
        "CompressFloat"
            | "CompressComplex"
            | "CompressComplexSD"
            | "ScaledArrayEngine"
            | "ScaledComplexData"
            | "MappedArrayEngine"
            | "BitFlagsEngine"
            | "ForwardColumnEngine"
            | "ForwardColumnIndexedRowEngine"
    )
}

/// The bits that casacore has for a number that is none.
const NAN: f32 = f32::from_bits(u32::MAX);

/// The same number for all rows, or one for each in another column. A real number has no second part.
enum Factor {
    Fixed([f64; 2]),
    Column(String),
}

enum How {
    /// Each number stands for a float.
    Float,
    /// Each number has the real part in its upper half, and the imaginary part in the lower one.
    Complex,
    /// The same, but numbers whose last bit is not set only have a real part, with 31 bits.
    SingleDish,
    /// Only another type, and maybe another scale.
    Real,
    /// The real and the imaginary part are numbers next to each other, and have a scale each.
    Parts,
    /// Bits of a number, of which some are flags.
    Flags { mask: u32, names: Vec<String> },
}

/// A column whose values are made from those of another one.
pub(crate) struct Engine {
    how: How,
    dtype: DataType,
    stored: String,
    scale: Factor,
    offset: Factor,
}

/// The keywords of a column that tell how its values are made. They have the name of the engine in front.
struct Notes<'a> {
    keywords: &'a Record,
    engine: &'a str,
}

impl Notes<'_> {
    fn get(&self, name: &str) -> Option<&Value> {
        self.keywords.get(&format!("_{}_{name}", self.engine))
    }

    fn is_set(&self, name: &str) -> bool {
        matches!(self.get(name), Some(Value::Scalar(_, Values::Bool(bits))) if bits.first() == Some(&true))
    }

    /// `Fixed` says whether there is one number for all rows.
    fn factor(&self, name: &str, fixed: &str) -> Result<Factor> {
        let missing = || damaged!("the keyword _{}_{name} is missing, or is no number", self.engine);
        if !self.is_set(fixed) {
            let column = self.get(&format!("{name}Name")).and_then(Value::as_str);
            return column.map(|name| Factor::Column(name.to_owned())).ok_or_else(missing);
        }
        match self.get(name) {
            Some(Value::Scalar(_, Values::Float(values))) if values.len() == 1 => Ok(Factor::Fixed([values[0], 0.0])),
            Some(Value::Scalar(_, Values::Complex(values))) if values.len() == 1 => {
                Ok(Factor::Fixed([values[0].0, values[0].1]))
            }
            _ => Err(missing()),
        }
    }
}

/// A column that somebody else has the values of. Engines do not build on each other, which could go round in circles.
fn stored(table: &Table, name: &str) -> Result<Column> {
    let column = table.column(name)?;
    if column.is_made_from_others()? {
        return Err(unsupported!(
            "its values are made from those of the column {name}, which are made from others as well"
        ));
    }
    Ok(column)
}

impl Engine {
    pub fn open(kind: &str, column: &ColumnDescription) -> Result<Engine> {
        let engine = kind.split('<').next().unwrap_or_default();
        // Both have the same keywords.
        let named = if engine == "CompressComplexSD" {
            "CompressComplex"
        } else {
            engine
        };
        let notes = Notes {
            keywords: &column.keywords,
            engine: named,
        };
        let stored = column
            .keywords
            .get("_BaseMappedArrayEngine_Name")
            .and_then(Value::as_str);
        let stored = stored.ok_or_else(|| damaged!("no keyword says which column has its values"))?;
        let nothing = || (Factor::Fixed([1.0, 1.0]), Factor::Fixed([0.0; 2]));
        let (how, (scale, offset), wanted) = match engine {
            "CompressFloat" | "CompressComplex" | "CompressComplexSD" => {
                let factors = (notes.factor("Scale", "Fixed")?, notes.factor("Offset", "Fixed")?);
                match engine {
                    "CompressFloat" => (How::Float, factors, DataType::Float),
                    "CompressComplex" => (How::Complex, factors, DataType::Complex),
                    _ => (How::SingleDish, factors, DataType::Complex),
                }
            }
            "ScaledArrayEngine" | "ScaledComplexData" => {
                let factors = (
                    notes.factor("Scale", "FixedScale")?,
                    notes.factor("Offset", "FixedOffset")?,
                );
                let how = if engine == "ScaledComplexData" {
                    How::Parts
                } else {
                    How::Real
                };
                (how, factors, column.dtype)
            }
            "MappedArrayEngine" => (How::Real, nothing(), column.dtype),
            "BitFlagsEngine" => {
                let mask = match notes.get("ReadMask") {
                    Some(Value::Scalar(_, Values::Int(mask))) => mask.first().map(|&mask| mask as u32),
                    _ => None,
                };
                let names = match notes.get("ReadMaskKeys") {
                    Some(Value::Array {
                        values: Values::String(names),
                        ..
                    }) => names.clone(),
                    _ => Vec::new(),
                };
                let mask = mask.ok_or_else(|| damaged!("no keyword says which bits are flags"))?;
                (How::Flags { mask, names }, nothing(), DataType::Bool)
            }
            _ => unreachable!("the table knows its engines"),
        };
        use DataType::{Complex, DComplex, Double, Float};
        let is_known = match how {
            How::Real => matches!(column.dtype, Float | Double | Complex | DComplex),
            How::Parts => matches!(column.dtype, Complex | DComplex),
            _ => column.dtype == wanted,
        };
        if !is_known {
            return Err(unsupported!("{kind} for the type {:?}", column.dtype));
        }
        Ok(Engine {
            how,
            dtype: column.dtype,
            stored: stored.to_owned(),
            scale,
            offset,
        })
    }

    /// The same part of the cells in the other column.
    fn section(&self, section: &Section) -> Section {
        let mut section = section.clone();
        if let How::Parts = self.how {
            section.shape.push(2);
            section.spans.push(Span::first(2));
        }
        section
    }

    /// The scale or the offset of each of these rows.
    fn factors(&self, table: &Table, factor: &Factor, rows: &Rows) -> Result<Vec<[f64; 2]>> {
        let name = match factor {
            Factor::Fixed(value) => return Ok(vec![*value; rows.len()]),
            Factor::Column(name) => name,
        };
        let column = stored(table, name)?;
        let dtype = column.dtype()?;
        let mut values = Array::new(dtype, &[rows.len()])?;
        column.read_once(rows, &Section::all(&[]), values.bytes_mut(), 1)?;
        Ok(match dtype {
            DType::Float32 => values.numbers::<f32>().iter().map(|&x| [x.into(), 0.0]).collect(),
            DType::Float64 => values.numbers::<f64>().iter().map(|&x| [x, 0.0]).collect(),
            DType::Complex64 | DType::Complex128 => {
                let parts = reals(&values)?;
                parts.as_chunks().0.to_vec()
            }
            _ => return Err(damaged!("the column {name} should have scales or offsets")),
        })
    }
}

/// The parts of complex numbers.
fn reals(values: &Array) -> Result<Vec<f64>> {
    let bytes = values.bytes();
    Ok(match values.dtype() {
        DType::Complex64 => {
            let parts = bytes.as_chunks().0.iter();
            parts.map(|&part| f32::from_ne_bytes(part).into()).collect()
        }
        _ => {
            let parts = bytes.as_chunks().0.iter();
            parts.map(|&part| f64::from_ne_bytes(part)).collect()
        }
    })
}

/// A number that somebody has stored.
trait Number: Element {
    /// Whether arithmetic with it needs 64 bits, as in C++.
    const IS_DOUBLE: bool = false;
    fn single(self) -> f32;
    fn double(self) -> f64;
}

macro_rules! numbers {
    ($($type:ty),*) => { $(
        impl Number for $type {
            fn single(self) -> f32 { self as f32 }
            fn double(self) -> f64 { self as f64 }
        }
    )* };
}
numbers!(i8, u8, i16, u16, i32, u32, i64, f32);

impl Number for f64 {
    const IS_DOUBLE: bool = true;
    fn single(self) -> f32 {
        self as f32
    }
    fn double(self) -> f64 {
        self
    }
}

/// Scale numbers with the arithmetic that casacore has: with 64 bits if one of the types has them. Where a number is
/// stored for each part of a complex one, `step` is 2, and each part has its own scale.
fn scaled<T: Number>(from: &[T], out: &mut [u8], is_double: bool, scale: [f64; 2], offset: [f64; 2], step: usize) {
    for part in 0..step {
        let (scale, offset) = (scale[part], offset[part]);
        // Adding nothing would change the sign of zeros.
        let has_offset = offset != 0.0;
        let long = |x: T| {
            let x = x.double() * scale;
            if has_offset { x + offset } else { x }
        };
        let from = from.iter().skip(part).step_by(step);
        if is_double {
            let out = out.as_chunks_mut::<8>().0.iter_mut().skip(part).step_by(step);
            from.zip(out).for_each(|(&x, out)| *out = long(x).to_ne_bytes());
            continue;
        }
        let out = out.as_chunks_mut::<4>().0.iter_mut().skip(part).step_by(step);
        if T::IS_DOUBLE {
            from.zip(out)
                .for_each(|(&x, out)| *out = (long(x) as f32).to_ne_bytes());
        } else {
            let (scale, offset) = (scale as f32, offset as f32);
            from.zip(out).for_each(|(&x, out)| {
                let x = x.single() * scale;
                *out = if has_offset { x + offset } else { x }.to_ne_bytes();
            });
        }
    }
}

fn pair(re: f32, im: f32) -> [u8; 8] {
    let mut bytes = [0; 8];
    bytes[..4].copy_from_slice(&re.to_ne_bytes());
    bytes[4..].copy_from_slice(&im.to_ne_bytes());
    bytes
}

/// The upper and the lower half of a number, which was once `upper * 65536 + lower` with signs for both.
fn halves(number: i32) -> (i32, i32) {
    let lower = number as i16;
    // The highest numbers less a lower half do not fit into 32 bits.
    (((i64::from(number) - i64::from(lower)) >> 16) as i32, lower.into())
}

fn compressed(number: i32, scale: f32, offset: f32) -> [u8; 8] {
    if number == i32::MIN {
        return pair(NAN, NAN);
    }
    let (re, im) = halves(number);
    pair(re as f32 * scale + offset, im as f32 * scale + offset)
}

fn single_dish(number: i32, scale: f32, offset: f32) -> [u8; 8] {
    if number == i32::MIN {
        return pair(NAN, NAN);
    }
    if number & 1 == 0 {
        return pair((number >> 1) as f32 * (scale / 32768.0) + offset, 0.0);
    }
    let (re, im) = halves(number);
    pair(re as f32 * scale + offset, (im >> 1) as f32 * (scale * 2.0) + offset)
}

impl StorageManager for Engine {
    fn rows(&self) -> Option<u64> {
        None
    }

    /// The columns that it computes from have their own.
    fn extend(&self, _table: &Table, _rows: Range<u64>, _shapes: &[Option<Vec<usize>>]) -> Result<Option<Edit>> {
        Ok(None)
    }

    fn shape(&self, table: &Table, _column: usize, row: u64) -> Result<Option<Vec<usize>>> {
        let shape = stored(table, &self.stored)?.shape_once(row)?;
        match (&self.how, shape) {
            (How::Parts, Some(mut shape)) => match shape.pop() {
                Some(2) => Ok(Some(shape)),
                _ => Err(damaged!(
                    "the column {} should have two parts for each value",
                    self.stored
                )),
            },
            (_, shape) => Ok(shape),
        }
    }

    fn read(&self, table: &Table, _column: usize, rows: &Rows, section: &Section, goal: Goal) -> Result<()> {
        let column = stored(table, &self.stored)?;
        let there = self.section(section);
        let Some(out) = goal.memory() else {
            column.ask(rows, &there);
            return Ok(());
        };
        if out.is_empty() {
            return Ok(());
        }
        let dtype = column.dtype()?;
        let row_bytes = out.len() / rows.len();
        let step = (TOGETHER / (there.len() * dtype.size()).max(1)).max(1);
        for (i, out) in out.chunks_mut(step * row_bytes).enumerate() {
            let rows = rows.part(i * step..rows.len().min((i + 1) * step));
            let mut numbers = Array::new(dtype, &[rows.len(), there.len()])?;
            column.read_once(&rows, &there, numbers.bytes_mut(), 1)?;
            self.unpack(table, &column, &rows, &numbers, out)?;
        }
        Ok(())
    }

    fn strings(&self, _table: &Table, _column: usize, _rows: &Rows) -> Result<Vec<Vec<String>>> {
        Err(unsupported!("strings that are made from another column"))
    }

    fn rows_together(&self, table: &Table, _column: usize) -> u64 {
        let column = stored(table, &self.stored);
        column.and_then(|column| column.rows_together()).unwrap_or(1)
    }
}

impl Engine {
    /// The values that the numbers of some rows stand for.
    fn unpack(&self, table: &Table, column: &Column, rows: &Rows, numbers: &Array, out: &mut [u8]) -> Result<()> {
        let wrong = || {
            damaged!(
                "the column {} has the type {}, which should not be there",
                self.stored,
                numbers.dtype().name()
            )
        };
        if let How::Flags { mask, names } = &self.how {
            let mask = flag_mask(column, *mask, names);
            macro_rules! flags {
                ($type:ty) => {
                    for (&bits, out) in numbers.numbers::<$type>().iter().zip(out) {
                        *out = u8::from(bits & mask as $type != 0);
                    }
                };
            }
            match numbers.dtype() {
                DType::UInt8 => flags!(u8),
                DType::Int16 => flags!(i16),
                DType::Int32 => flags!(i32),
                _ => return Err(wrong()),
            }
            return Ok(());
        }
        let scales = self.factors(table, &self.scale, rows)?;
        let offsets = self.factors(table, &self.offset, rows)?;
        let (n, bytes) = (numbers.shape()[1], out.len() / rows.len());
        let each = out.chunks_mut(bytes).zip(scales.into_iter().zip(offsets)).enumerate();
        for (i, (out, (scale, offset))) in each {
            let of_row = i * n..(i + 1) * n;
            let (one_scale, one_offset) = (scale[0] as f32, offset[0] as f32);
            match (&self.how, numbers.dtype()) {
                (How::Float, DType::Int16) => {
                    let numbers = &numbers.numbers::<i16>()[of_row];
                    for (&x, out) in numbers.iter().zip(out.as_chunks_mut().0) {
                        // The lowest number stands for all that are not finite, and so it does for complex ones.
                        let value = if x == i16::MIN {
                            NAN
                        } else {
                            f32::from(x) * one_scale + one_offset
                        };
                        *out = value.to_ne_bytes();
                    }
                }
                (How::Complex | How::SingleDish, DType::Int32) => {
                    let numbers = numbers.numbers::<i32>()[of_row].iter().zip(out.as_chunks_mut().0);
                    if let How::Complex = self.how {
                        numbers.for_each(|(&x, out)| *out = compressed(x, one_scale, one_offset));
                    } else {
                        numbers.for_each(|(&x, out)| *out = single_dish(x, one_scale, one_offset));
                    }
                }
                (How::Real | How::Parts, dtype) => {
                    let is_complex = matches!(self.dtype, DataType::Complex | DataType::DComplex);
                    let is_double = matches!(self.dtype, DataType::Double | DataType::DComplex);
                    let step = if is_complex { 2 } else { 1 };
                    macro_rules! scale {
                        ($type:ty) => {
                            scaled(
                                &numbers.numbers::<$type>()[of_row],
                                out,
                                is_double,
                                scale,
                                offset,
                                step,
                            )
                        };
                    }
                    match dtype {
                        DType::Complex64 | DType::Complex128 if is_complex && matches!(self.how, How::Real) => {
                            let bytes = &numbers.bytes()[of_row.start * dtype.size()..of_row.end * dtype.size()];
                            complex(bytes, dtype, out, is_double, scale, offset)?;
                        }
                        // Complex numbers from real ones have no imaginary part, and nobody has written such tables.
                        _ if is_complex && matches!(self.how, How::Real) => return Err(wrong()),
                        DType::Int8 => scale!(i8),
                        DType::UInt8 => scale!(u8),
                        DType::Int16 => scale!(i16),
                        DType::UInt16 => scale!(u16),
                        DType::Int32 => scale!(i32),
                        DType::UInt32 => scale!(u32),
                        DType::Int64 => scale!(i64),
                        DType::Float32 => scale!(f32),
                        DType::Float64 => scale!(f64),
                        _ => return Err(wrong()),
                    }
                }
                _ => return Err(wrong()),
            }
        }
        Ok(())
    }
}

/// Complex numbers in the other precision.
fn complex(
    from: &[u8],
    dtype: DType,
    out: &mut [u8],
    is_double: bool,
    scale: [f64; 2],
    offset: [f64; 2],
) -> Result<()> {
    if scale != [1.0, 1.0] || offset != [0.0; 2] {
        return Err(unsupported!("complex numbers that are multiplied with a complex scale"));
    }
    match (dtype, is_double) {
        (DType::Complex64, true) => {
            let from = from.as_chunks().0.iter().zip(out.as_chunks_mut().0);
            from.for_each(|(&x, out)| *out = f64::from(f32::from_ne_bytes(x)).to_ne_bytes());
        }
        (DType::Complex128, false) => {
            let from = from.as_chunks().0.iter().zip(out.as_chunks_mut().0);
            from.for_each(|(&x, out)| *out = (f64::from_ne_bytes(x) as f32).to_ne_bytes());
        }
        _ => out.copy_from_slice(from),
    }
    Ok(())
}

/// The bits that are flags. They can have names, which the column with the bits knows.
fn flag_mask(column: &Column, mask: u32, names: &[String]) -> u32 {
    let Some(Value::Record(sets)) = column.description().keywords.get("FLAGSETS") else {
        return mask;
    };
    if names.is_empty() {
        return mask;
    }
    let bits = |name: &String| match sets.get(name) {
        Some(Value::Scalar(_, Values::Int(bits))) => bits.first().map_or(0, |&bits| bits as u32),
        _ => 0,
    };
    names.iter().fold(0, |mask, name| mask | bits(name))
}

/// Columns whose values are those of the columns with the same names in another table.
pub(crate) struct Forward {
    context: Context,
    columns: Vec<String>,
    /// The other table of each column.
    paths: Vec<String>,
    tables: Vec<Lazy<Table>>,
    /// The column with the row in the other table, if that is not the same one.
    rows: Option<String>,
}

impl Forward {
    pub fn open(context: Context, columns: &[Arc<ColumnDescription>], rows: Option<String>) -> Result<Forward> {
        // The keyword can have the name of the engine behind this.
        let path = |column: &Arc<ColumnDescription>| {
            let mut fields = column.keywords.fields.iter();
            let path = fields.find(|(name, _)| name.starts_with("_ForwardColumn_TableName"));
            let path = path.and_then(|(_, value)| value.as_str());
            path.map(str::to_owned)
                .ok_or_else(|| damaged!("no keyword says which table has the column {}", column.name))
        };
        Ok(Forward {
            context,
            paths: columns.iter().map(path).collect::<Result<_>>()?,
            columns: columns.iter().map(|column| column.name.clone()).collect(),
            tables: columns.iter().map(|_| Lazy::default()).collect(),
            rows,
        })
    }

    fn column(&self, column: usize) -> Result<Column> {
        let table = self.tables[column].get(|| Table::open_in(self.context.folder.other(&self.paths[column])?))?;
        let column = table.column(&self.columns[column])?;
        if column.is_forwarded()? {
            return Err(unsupported!("the values are in a table that has them from a third one"));
        }
        Ok(column)
    }

    /// The rows in the other table.
    fn rows_there(&self, table: &Table, rows: &Rows) -> Result<Rows<'static>> {
        let Some(name) = &self.rows else {
            return Ok(match rows {
                Rows::Range(range) => Rows::Range(range.clone()),
                Rows::List(list) => Rows::List(list.to_vec().into()),
            });
        };
        let column = stored(table, name)?;
        let mut numbers = Array::new(column.dtype()?, &[rows.len()])?;
        column.read_once(rows, &Section::all(&[]), numbers.bytes_mut(), 1)?;
        let there: Option<Vec<u64>> = match numbers.dtype() {
            DType::UInt32 => numbers.numbers::<u32>().iter().map(|&row| Some(row.into())).collect(),
            DType::Int32 => numbers
                .numbers::<i32>()
                .iter()
                .map(|&row| row.try_into().ok())
                .collect(),
            DType::Int64 => numbers
                .numbers::<i64>()
                .iter()
                .map(|&row| row.try_into().ok())
                .collect(),
            _ => None,
        };
        let there = there.ok_or_else(|| damaged!("the column {name} should have the rows of another table"))?;
        Ok(Rows::List(there.into()))
    }
}

impl StorageManager for Forward {
    fn rows(&self) -> Option<u64> {
        None
    }

    fn shape(&self, table: &Table, column: usize, row: u64) -> Result<Option<Vec<usize>>> {
        let there = self.rows_there(table, &Rows::Range(row..row + 1))?;
        self.column(column)?.shape(there.get(0))
    }

    fn read(&self, table: &Table, column: usize, rows: &Rows, section: &Section, goal: Goal) -> Result<()> {
        let there = self.rows_there(table, rows)?;
        let column = self.column(column)?;
        match goal.memory() {
            Some(out) => column.read(&there, section, out, 1),
            None => {
                column.ask(&there, section);
                Ok(())
            }
        }
    }

    fn strings(&self, table: &Table, column: usize, rows: &Rows) -> Result<Vec<Vec<String>>> {
        self.column(column)?.strings(&self.rows_there(table, rows)?)
    }

    fn rows_together(&self, _table: &Table, column: usize) -> u64 {
        let together = self.column(column).and_then(|column| column.rows_together());
        if self.rows.is_some() { 1 } else { together.unwrap_or(1) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What casacore does with divisions.
    fn halves_of_casacore(number: i32) -> (i32, i32) {
        let (mut re, mut im) = (number / 65536, number - number / 65536 * 65536);
        if im < -32768 {
            (re, im) = (re - 1, im + 65536);
        } else if im >= 32768 {
            (re, im) = (re + 1, im - 65536);
        }
        (re, im)
    }

    #[test]
    fn two_numbers_in_one() {
        for re in [-32767, -32766, -1, 0, 1, 300, 32767] {
            for im in [-32767, -300, -1, 0, 1, 32766, 32767] {
                let number = re * 65536 + im;
                assert_eq!(halves(number), (re, im));
                assert_eq!(halves_of_casacore(number), (re, im));
            }
        }
        for number in [i32::MIN + 1, i32::MAX, i32::MAX - 40_000] {
            assert_eq!(halves(number), halves_of_casacore(number));
        }
        let value = |bytes: [u8; 8]| f32::from_ne_bytes(*bytes.first_chunk().unwrap());
        assert!(value(compressed(-32768 * 65536, 1.0, 0.0)).is_nan());
        assert_eq!(value(compressed(-32767 * 65536 - 5, 1.0, 0.0)), -32767.0);
    }
}
