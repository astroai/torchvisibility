//! Headers and tables of FITS, as far as new files of UVFITS need them.

use bolide_base::Result;

use crate::error::argument;
use crate::uvfits::{BLOCK, CARD};

/// The cards of a header.
#[derive(Default)]
pub struct Header(String);

impl Header {
    pub fn card(&mut self, name: &str, value: &str) {
        self.0.push_str(&format!("{:CARD$}", format!("{name:8}= {value:>20}")));
    }

    pub fn is(&mut self, name: &str, value: bool) {
        self.card(name, if value { "T" } else { "F" });
    }

    pub fn count(&mut self, name: &str, value: usize) {
        self.card(name, &value.to_string());
    }

    /// With all digits that it takes to get the same number back.
    pub fn number(&mut self, name: &str, value: f64) {
        let mut text = format!("{value:?}").to_uppercase();
        if !text.contains('.') {
            // Without a point, this would be a whole number.
            text = text.replace('E', ".0E");
        }
        self.card(name, &text);
    }

    pub fn text(&mut self, name: &str, value: &str) -> Result<()> {
        let quoted = format!("'{:8}'", value.replace('\'', "''"));
        // A card has 80 letters, and its value begins behind the first ten.
        if quoted.len() > CARD - 10 || !is_plain(value) {
            return Err(argument!(
                "the header of a FITS file has no room for the text {value:?}"
            ));
        }
        self.card(name, &format!("{quoted:20}"));
        Ok(())
    }

    /// All blocks of the header.
    pub fn end(mut self) -> Vec<u8> {
        self.0.push_str(&format!("{:CARD$}", "END"));
        fill(self.0.into_bytes(), b' ')
    }
}

/// FITS has no other letters.
fn is_plain(text: &str) -> bool {
    text.bytes().all(|letter| (b' '..=b'~').contains(&letter))
}

/// Bytes until the next block begins.
fn fill(mut bytes: Vec<u8>, with: u8) -> Vec<u8> {
    bytes.resize(bytes.len().next_multiple_of(BLOCK as usize), with);
    bytes
}

/// A table in binary form, with all of its rows in memory.
pub struct Table {
    header: Header,
    rows: usize,
    columns: Vec<Column>,
}

struct Column {
    name: &'static str,
    form: String,
    unit: &'static str,
    /// Of all rows.
    bytes: Vec<u8>,
}

impl Table {
    /// `header` is what it has besides everything about its columns.
    pub fn new(header: Header, rows: usize) -> Table {
        let columns = Vec::new();
        Table { header, rows, columns }
    }

    fn add<const N: usize>(&mut self, name: &'static str, letter: char, unit: &'static str, numbers: Vec<[u8; N]>) {
        let count = numbers.len() / self.rows.max(1);
        self.columns.push(Column {
            name,
            form: format!("{count}{letter}"),
            unit,
            bytes: numbers.concat(),
        });
    }

    pub fn doubles(&mut self, name: &'static str, unit: &'static str, numbers: impl IntoIterator<Item = f64>) {
        let numbers = numbers.into_iter().map(f64::to_be_bytes);
        self.add(name, 'D', unit, numbers.collect());
    }

    pub fn singles(&mut self, name: &'static str, unit: &'static str, numbers: impl IntoIterator<Item = f64>) {
        let numbers = numbers.into_iter().map(|number| (number as f32).to_be_bytes());
        self.add(name, 'E', unit, numbers.collect());
    }

    pub fn whole(&mut self, name: &'static str, numbers: impl IntoIterator<Item = i32>) {
        let numbers = numbers.into_iter().map(i32::to_be_bytes);
        self.add(name, 'J', "", numbers.collect());
    }

    /// Texts with at least so many letters.
    pub fn texts(&mut self, name: &'static str, least: usize, texts: &[impl AsRef<str>]) -> Result<()> {
        let texts: Vec<_> = texts.iter().map(AsRef::as_ref).collect();
        if let Some(text) = texts.iter().find(|text| !is_plain(text)) {
            return Err(argument!("a FITS file cannot have the text {text:?}"));
        }
        let width = texts.iter().map(|text| text.len()).max().unwrap_or(0).max(least);
        let bytes = texts.iter().map(|text| format!("{text:width$}")).collect::<String>();
        self.columns.push(Column {
            name,
            form: format!("{width}A"),
            unit: "",
            bytes: bytes.into_bytes(),
        });
        Ok(())
    }

    /// A column without anything in it, which has to be there.
    pub fn nothing(&mut self, name: &'static str, letter: char) {
        self.columns.push(Column {
            name,
            form: format!("0{letter}"),
            unit: "",
            bytes: Vec::new(),
        });
    }

    /// All blocks of the table, with its header.
    pub fn end(self) -> Result<Vec<u8>> {
        let widths = self.columns.iter().map(|column| column.bytes.len() / self.rows.max(1));
        let widths: Vec<_> = widths.collect();
        let mut header = Header::default();
        header.text("XTENSION", "BINTABLE")?;
        header.count("BITPIX", 8);
        header.count("NAXIS", 2);
        header.count("NAXIS1", widths.iter().sum());
        header.count("NAXIS2", self.rows);
        header.count("PCOUNT", 0);
        header.count("GCOUNT", 1);
        header.count("TFIELDS", self.columns.len());
        for (column, i) in self.columns.iter().zip(1..) {
            header.text(&format!("TTYPE{i}"), column.name)?;
            header.text(&format!("TFORM{i}"), &column.form)?;
            if !column.unit.is_empty() {
                header.text(&format!("TUNIT{i}"), column.unit)?;
            }
        }
        header.0.push_str(&self.header.0);
        let mut rows = Vec::new();
        for row in 0..self.rows {
            for (column, &width) in self.columns.iter().zip(&widths) {
                rows.extend_from_slice(&column.bytes[row * width..][..width]);
            }
        }
        let mut all = header.end();
        all.extend(fill(rows, 0));
        Ok(all)
    }
}
