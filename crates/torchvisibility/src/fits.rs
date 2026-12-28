//! Headers and tables of FITS, as much of them as UVFITS needs.

use std::collections::HashMap;
use std::ops::Range;

use bolide_base::{Result, Source};

use crate::error::damaged;

const BLOCK: usize = 2880;
const CARD: usize = 80;
/// The search for END gives up after so many blocks. A damaged file can have none, and any size.
const MOST_BLOCKS: usize = 1 << 15;
/// The highest number that a keyword such as NAXIS or TFIELDS can have.
const MOST: usize = 999;

/// A header, and where its data are.
pub struct Hdu {
    /// The first card of each name counts.
    cards: HashMap<String, String>,
    pub data: Range<u64>,
}

impl Hdu {
    /// All headers of a file.
    pub fn all(file: &dyn Source) -> Result<Vec<Hdu>> {
        let (mut all, mut at): (Vec<Hdu>, u64) = (Vec::new(), 0);
        // What follows the last header can be anything.
        while at < file.size() && (at == 0 || starts_with(file, at, b"XTENSION")?) {
            let hdu = Hdu::read(file, at)?;
            // The last one may lack the zeros that fill its block.
            at = hdu.data.end.next_multiple_of(BLOCK as u64);
            all.push(hdu);
        }
        Ok(all)
    }

    fn read(file: &dyn Source, start: u64) -> Result<Hdu> {
        let (mut cards, mut at, mut block) = (HashMap::new(), start, [0; BLOCK]);
        for _ in 0..MOST_BLOCKS {
            file.read_at(&mut block, at)?;
            at += BLOCK as u64;
            for card in block.as_chunks::<CARD>().0 {
                if card.starts_with(b"END     ") {
                    let mut hdu = Hdu { cards, data: at..at };
                    let end = hdu.size()?.checked_add(at).filter(|&end| end <= file.size());
                    hdu.data.end = end.ok_or_else(|| damaged!("the data after byte {at} are cut off"))?;
                    return Ok(hdu);
                }
                if let Some((name, value)) = parse(card) {
                    cards.entry(name).or_insert(value);
                }
            }
        }
        Err(damaged!("the header at byte {start} has no END"))
    }

    pub fn text(&self, name: &str) -> Option<&str> {
        self.cards.get(name).map(String::as_str).filter(|text| !text.is_empty())
    }

    pub fn number(&self, name: &str) -> Result<Option<f64>> {
        let Some(text) = self.text(name) else { return Ok(None) };
        let number = text.replacen(['D', 'd'], "E", 1).parse().ok();
        let number = number.filter(|number: &f64| number.is_finite());
        number
            .map(Some)
            .ok_or_else(|| damaged!("{name} should be a number, but it is {text:?}"))
    }

    /// A whole number that is not negative. Some writers put a decimal point behind it.
    pub fn count(&self, name: &str, default: Option<usize>) -> Result<usize> {
        match self.number(name)? {
            Some(number) if number >= 0.0 && number.fract() == 0.0 && number < 1e15 => Ok(number as usize),
            Some(number) => Err(damaged!("{name} should be a count, but it is {number}")),
            None => default.ok_or_else(|| damaged!("{name} is missing")),
        }
    }

    /// The lengths of the axes, with the fastest one first.
    pub fn axes(&self) -> Result<Vec<usize>> {
        let axes = 1..=self.count("NAXIS", None)?.min(MOST);
        axes.map(|axis| self.count(&format!("NAXIS{axis}"), None)).collect()
    }

    /// Whether the data are random groups, which say so with a first axis of 0.
    pub fn is_groups(&self) -> Result<bool> {
        Ok(self.text("GROUPS") == Some("T") && self.axes()?.first() == Some(&0))
    }

    /// Bytes of the data.
    fn size(&self) -> Result<u64> {
        let axes = self.axes()?;
        let axes = &axes[usize::from(self.is_groups()?)..];
        let values = axes
            .iter()
            .try_fold(usize::from(!axes.is_empty()), |n, &axis| n.checked_mul(axis));
        let (parameters, groups) = (self.count("PCOUNT", Some(0))?, self.count("GCOUNT", Some(1))?);
        let bytes = (self.number("BITPIX")?.unwrap_or(8.0).abs() / 8.0) as usize;
        let size = values.and_then(|n| n.checked_add(parameters)?.checked_mul(groups)?.checked_mul(bytes));
        size.map(|size| size as u64)
            .ok_or_else(|| damaged!("a header claims more data than any file has"))
    }
}

fn starts_with(file: &dyn Source, at: u64, text: &[u8; 8]) -> Result<bool> {
    let mut found = [0; 8];
    Ok(at + 8 <= file.size() && {
        file.read_at(&mut found, at)?;
        found == *text
    })
}

/// The name and the value of a card, without quotes and comment.
fn parse(card: &[u8; CARD]) -> Option<(String, String)> {
    let (name, rest) = card.split_first_chunk::<8>()?;
    let field = rest.strip_prefix(b"= ")?.trim_ascii_start();
    let name = std::str::from_utf8(name).ok()?.trim_end().to_owned();
    let mut value = String::new();
    if let Some(text) = field.strip_prefix(b"'") {
        // Two quotes stand for one that belongs to the text.
        let mut letters = text.iter().peekable();
        while let Some(&letter) = letters.next() {
            if letter == b'\'' && letters.next_if(|&&next| next == b'\'').is_none() {
                break;
            }
            value.push(letter as char);
        }
    } else {
        let end = field.iter().position(|&letter| letter == b'/').unwrap_or(field.len());
        value.extend(field[..end].iter().map(|&letter| letter as char));
    }
    Some((name, value.trim().to_owned()))
}

/// The rows of a binary table, which are small in UVFITS.
pub struct Table {
    pub header: Hdu,
    rows: usize,
    row_size: usize,
    bytes: Vec<u8>,
    columns: HashMap<String, Column>,
}

#[derive(Clone, Copy)]
struct Column {
    /// The first byte in a row.
    start: usize,
    count: usize,
    kind: u8,
    /// Its numbers are `zero + scale * x`.
    scale: f64,
    zero: f64,
}

impl Table {
    pub fn read(file: &dyn Source, header: Hdu) -> Result<Table> {
        let axes = header.axes()?;
        let &[row_size, rows] = &*axes else {
            return Err(damaged!("a table should have 2 axes, and has {}", axes.len()));
        };
        let end = header.data.start + (row_size * rows) as u64;
        let bytes = file.read_range(header.data.start..end)?;
        let (mut columns, mut start) = (HashMap::new(), 0_usize);
        for i in 1..=header.count("TFIELDS", None)?.min(MOST) {
            let form = header.text(&format!("TFORM{i}")).unwrap_or_default();
            let (count, kind) = form.split_at(form.find(|c: char| !c.is_ascii_digit()).unwrap_or(form.len()));
            let count: Option<usize> = if count.is_empty() { Some(1) } else { count.parse().ok() };
            let kind = *kind.as_bytes().first().unwrap_or(&b' ');
            let size = match (kind, count) {
                (b'X', Some(count)) => Some(count.div_ceil(8)),
                (_, Some(count)) => width(kind).and_then(|width| width.checked_mul(count)),
                _ => None,
            };
            let end = size
                .and_then(|size| start.checked_add(size))
                .filter(|&end| end <= row_size);
            let end = end.ok_or_else(|| damaged!("TFORM{i} = {form:?} is no type, or too long for a row"))?;
            if let (Some(name), Some(count)) = (header.text(&format!("TTYPE{i}")), count) {
                let column = Column {
                    start,
                    count,
                    kind,
                    scale: header.number(&format!("TSCAL{i}"))?.unwrap_or(1.0),
                    zero: header.number(&format!("TZERO{i}"))?.unwrap_or(0.0),
                };
                columns.insert(name.to_uppercase(), column);
            }
            start = end;
        }
        Ok(Table {
            header,
            rows,
            row_size,
            bytes,
            columns,
        })
    }

    /// All numbers of a column, and how many of them a row has. None if there is no such column.
    pub fn numbers(&self, name: &str) -> Result<Option<(Vec<f64>, usize)>> {
        let Some(&column) = self.columns.get(name) else {
            return Ok(None);
        };
        let size = width(column.kind).unwrap_or(1);
        let number = |bytes: &[u8]| {
            let number = match column.kind {
                b'B' => f64::from(bytes[0]),
                b'I' => f64::from(i16::from_be_bytes(bytes.try_into().ok()?)),
                b'J' => f64::from(i32::from_be_bytes(bytes.try_into().ok()?)),
                b'K' => i64::from_be_bytes(bytes.try_into().ok()?) as f64,
                b'E' => f64::from(f32::from_be_bytes(bytes.try_into().ok()?)),
                b'D' => f64::from_be_bytes(bytes.try_into().ok()?),
                _ => return None,
            };
            Some(column.zero + column.scale * number)
        };
        let cells = (0..self.rows).flat_map(|row| self.cell(row, column, size).chunks_exact(size));
        let numbers: Option<Vec<_>> = cells.map(number).collect();
        let numbers = numbers.ok_or_else(|| damaged!("the column {name} should hold numbers"))?;
        Ok(Some((numbers, column.count)))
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
        let column = self.columns.get(name).filter(|column| column.kind == b'A');
        let &column = column.ok_or_else(|| damaged!("there is no text in a column {name}"))?;
        let text = |row| {
            let bytes = self.cell(row, column, 1);
            let end = bytes.iter().position(|&byte| byte == 0).unwrap_or(bytes.len());
            String::from_utf8_lossy(&bytes[..end]).trim().to_owned()
        };
        Ok((0..self.rows).map(text).collect())
    }

    /// All rows as they are in the file.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    fn cell(&self, row: usize, column: Column, size: usize) -> &[u8] {
        &self.bytes[row * self.row_size + column.start..][..column.count * size]
    }
}

/// Bytes of one value of a type.
fn width(kind: u8) -> Option<usize> {
    Some(match kind {
        b'L' | b'B' | b'A' => 1,
        b'I' => 2,
        b'J' | b'E' => 4,
        b'K' | b'D' | b'C' | b'P' => 8,
        b'M' | b'Q' => 16,
        _ => return None,
    })
}
