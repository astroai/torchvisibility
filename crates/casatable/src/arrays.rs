//! The file with the cells that do not fit into the buckets of a storage manager: arrays of any shape, each with its
//! shape in front. The storage manager knows the byte where each of them starts.

use std::sync::Arc;

use bolide_base::file::check;
use bolide_base::{Result, Source};

use crate::cells::{Section, volume};
use crate::description::shape;
use crate::error::damaged;
use crate::gather::{Encoding, Gather, swap};
use crate::manager::{Context, encoding, other_shape};
use crate::record::DataType;

pub(crate) struct ArrayFile {
    source: Arc<dyn Source>,
    is_big: bool,
    /// Whether a number in front of the shape says how many rows share the array.
    is_counted: bool,
}

impl ArrayFile {
    pub fn open(context: &Context, suffix: &str) -> Result<ArrayFile> {
        let source = context.folder.open(&context.file(suffix))?;
        let version = source.read_range(0..4)?;
        Ok(ArrayFile {
            is_counted: version != [0; 4],
            is_big: context.is_big,
            source,
        })
    }

    fn number(&self, bytes: &[u8], place: usize) -> u32 {
        let word = bytes[place * 4..][..4].try_into().expect("it has four bytes");
        if self.is_big {
            u32::from_be_bytes(word)
        } else {
            u32::from_le_bytes(word)
        }
    }

    /// The shape of an array, and the byte where its values start.
    pub fn shape(&self, start: u64) -> Result<(Vec<usize>, u64)> {
        // Hardly any array has more than four axes.
        let first = if self.is_counted { 1 } else { 0 };
        let left = self.source.size().saturating_sub(start);
        let mut head = self
            .source
            .read_range(start..start.saturating_add(left.clamp(4 * (first as u64 + 1), 24)))?;
        let ndim = self.number(&head, first) as usize;
        let length = 4 * (first + 1 + ndim);
        if head.len() < length {
            head = self.source.read_range(start..start + length as u64)?;
        }
        let axes: Vec<i64> = (0..ndim)
            .map(|axis| i64::from(self.number(&head, first + 1 + axis) as i32))
            .collect();
        Ok((shape(&axes)?, start + length as u64))
    }

    /// Read a section of each of these arrays. In front of each of them has to be the shape that the section is about.
    pub fn read(
        &self,
        rows: impl Fn(usize) -> u64,
        starts: &[u64],
        encoding: Encoding,
        section: &Section,
        out: &mut [u8],
    ) -> Result<()> {
        let words = if self.is_counted { 1 } else { 0 } + 1 + section.shape.len();
        let mut heads = vec![0; starts.len() * words * 4];
        let mut gather = Gather::new(&*self.source, Encoding::Plain { size: 4, swapped: None }, &mut heads);
        for (i, &start) in starts.iter().enumerate() {
            // The shape is checked before anything else is read. A file can end behind a shorter one.
            let left = self.source.size().saturating_sub(start) / 4;
            if left < 2 {
                check(&(start..start.saturating_add(8)), self.source.size())?;
            }
            gather.add(crate::gather::Block::run(start, 0, i * words, words.min(left as usize)))?;
        }
        gather.finish()?;
        let size = section.len();
        let mut gather = Gather::new(&*self.source, encoding, out);
        for (i, &start) in starts.iter().enumerate() {
            let head = &heads[i * words * 4..][..words * 4];
            let first = words - section.shape.len();
            let is_same = self.number(head, first - 1) as usize == section.shape.len()
                && section
                    .shape
                    .iter()
                    .rev()
                    .enumerate()
                    .all(|(i, &n)| self.number(head, first + i) as usize == n);
            if !is_same {
                return Err(other_shape(rows(i), &self.shape(start)?.0, &section.shape));
            }
            gather.add(section.block(start + words as u64 * 4, 0, i * size, 1))?;
        }
        gather.finish()
    }

    pub fn strings(&self, start: u64) -> Result<Vec<String>> {
        let (shape, start) = self.shape(start)?;
        let n = volume(&shape)?;
        let length = n
            .checked_mul(4)
            .ok_or_else(|| damaged!("there are {n} strings in one cell"))?;
        let mut places = self.source.read_range(start..start + length as u64)?;
        if let Encoding::Plain { swapped, .. } = encoding(DataType::UInt, self.is_big)? {
            swap(&mut places, swapped);
        }
        let place = |bytes: &[u8]| u64::from(u32::from_ne_bytes(bytes.try_into().expect("it has four bytes")));
        let string = |bytes: &[u8]| match place(bytes) {
            0 => Ok(String::new()),
            start => {
                let length = self.number(&self.source.read_range(start..start + 4)?, 0);
                let bytes = self.source.read_range(start + 4..start + 4 + u64::from(length))?;
                Ok(String::from_utf8_lossy(&bytes).into_owned())
            }
        };
        places.chunks_exact(4).map(string).collect()
    }
}
