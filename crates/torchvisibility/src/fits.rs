//! Headers and tables of FITS as UVFITS needs them. [`torchfits`] reads them.

use bolide_base::{Array, DType, Result};
use torchfits::tables::layout::Element;
use torchfits::tables::{Choice, Values};
use torchfits::{Fits, Hdu};

use crate::error::damaged;

/// The value of a keyword as text, unless there is none or it is empty.
pub fn text(hdu: &Hdu, name: &str) -> Option<String> {
    let text = hdu.string(name.as_bytes())?;
    let text = text
        .trim_ascii()
        .iter()
        .map(|&letter| letter as char)
        .collect::<String>();
    (!text.is_empty()).then_some(text)
}

/// The value of a keyword as a number. One that is there and is no number may not count as missing, because then
/// something else would take its place without a word.
pub fn number(hdu: &Hdu, name: &str) -> Result<Option<f64>> {
    let value = match hdu.value(name.as_bytes()) {
        Some(value) if value.is_empty() => return Ok(None),
        None if hdu.header.find(name.as_bytes(), 0).is_none() => return Ok(None),
        value => value.unwrap_or_default(),
    };
    let number = hdu.real(name.as_bytes()).filter(|number| number.is_finite());
    let shown = String::from_utf8_lossy(&value);
    number
        .map(Some)
        .ok_or_else(|| damaged!("{name} should be a number, but it is {shown:?}"))
}

/// A whole number that is not negative.
pub fn count(hdu: &Hdu, name: &str) -> Result<usize> {
    match number(hdu, name)? {
        Some(number) if number >= 0.0 && number.fract() == 0.0 && number < 1e15 => Ok(number as usize),
        Some(number) => Err(damaged!("{name} should be a count, but it is {number}")),
        None => Err(damaged!("{name} is missing")),
    }
}

/// Some columns of a table with all of their rows, which are few in UVFITS.
#[derive(Hash)]
pub struct Table {
    pub rows: usize,
    columns: Vec<Column>,
}

#[derive(Hash)]
struct Column {
    name: &'static str,
    is_text: bool,
    values: Array,
}

impl Table {
    /// Those of these columns that are there. Writers do not agree on small and large letters.
    pub fn read(fits: &Fits, number: i64, names: &[&'static str]) -> Result<Table> {
        let table = fits.table(number)?;
        let place = |name: &str| {
            let mut columns = table.columns.iter();
            columns.position(|column| column.name.eq_ignore_ascii_case(name) && !column.is_ragged())
        };
        let there: Vec<_> = names.iter().filter_map(|name| Some((*name, place(name)?))).collect();
        let places: Vec<_> = there.iter().map(|&(_, place)| place).collect();
        let values = fits.reader(&table, 1).read(Choice::Span(0, table.rows), &places)?;
        let columns = there
            .iter()
            .zip(values)
            .filter_map(|(&(name, place), values)| match values {
                Values::Same(values) => Some(Column {
                    name,
                    is_text: table.columns[place].element == Element::Character,
                    values,
                }),
                Values::Ragged { .. } => None,
            });
        Ok(Table {
            rows: table.rows,
            columns: columns.collect(),
        })
    }

    fn column(&self, name: &str) -> Option<&Column> {
        self.columns.iter().find(|column| column.name == name)
    }

    /// All numbers of a column, and how many of them a row has. None if there is no such column.
    pub fn numbers(&self, name: &str) -> Result<Option<(Vec<f64>, usize)>> {
        let Some(Column { is_text, values, .. }) = self.column(name) else {
            return Ok(None);
        };
        macro_rules! numbers {
            ($($dtype:ident: $number:ty),*) => {
                match values.dtype() {
                    $(DType::$dtype if !is_text => values.numbers::<$number>().iter().map(|&x| x as f64).collect(),)*
                    _ => return Err(damaged!("the column {name} should hold numbers")),
                }
            };
        }
        let numbers = numbers!(
            UInt8: u8, Int8: i8, UInt16: u16, Int16: i16, UInt32: u32, Int32: i32, UInt64: u64, Int64: i64,
            Float32: f32, Float64: f64
        );
        Ok(Some((numbers, values.shape().get(1).copied().unwrap_or(1))))
    }

    /// The numbers of a column that has to be there, with so many in each row.
    pub fn expect(&self, name: &str, count: usize) -> Result<Vec<f64>> {
        match self.numbers(name)? {
            Some((numbers, found)) if found == count => Ok(numbers),
            Some((_, found)) => Err(damaged!(
                "the column {name} should have {count} numbers in a row, not {found}"
            )),
            None => Err(damaged!("there is no column {name}")),
        }
    }

    /// Text without what fills its column: spaces, or anything after a zero.
    pub fn texts(&self, name: &str) -> Result<Vec<String>> {
        let column = self.column(name).filter(|column| column.is_text);
        let values = &column
            .ok_or_else(|| damaged!("there is no text in a column {name}"))?
            .values;
        let width = values.shape()[1];
        let text = |row| {
            let bytes = &values.bytes()[row * width..][..width];
            let end = bytes.iter().position(|&byte| byte == 0).unwrap_or(width);
            String::from_utf8_lossy(&bytes[..end]).trim().to_owned()
        };
        Ok((0..self.rows).map(text).collect())
    }
}
