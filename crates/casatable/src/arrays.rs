//! The file with the cells that do not fit into the buckets of a storage manager: arrays of any shape, each with its
//! shape in front. The storage manager knows the byte where each of them starts.

use std::sync::Arc;

use bolide_base::Result;
use bolide_base::file::check;
use bolide_gather::{Block, Encoding, Gather, Goal, Origin, swap};

use crate::cells::{Section, volume};
use crate::description::shape;
use crate::error::{argument, damaged, unsupported};
use crate::manager::{Context, encoding, other_shape};
use crate::record::DataType;

pub(crate) struct ArrayFile {
    source: Arc<dyn Origin>,
    is_big: bool,
    /// Whether a number in front of the shape says how many rows share the array.
    is_counted: bool,
}

impl ArrayFile {
    pub fn open(context: &Context, suffix: &str) -> Result<ArrayFile> {
        let source = context.open(suffix)?;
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

    /// The shape of an array with numbers of this type, or with strings.
    pub fn shape(&self, start: u64, dtype: DataType) -> Result<Vec<usize>> {
        let (shape, start) = self.head(start)?;
        // casacore writes the last byte of an array as soon as there is a shape, so a shape without one is damaged. New
        // rows get the shape of the last one, and must not fill the disk with something that nobody has asked for.
        let n = volume(&shape)?;
        let bytes = match dtype {
            DataType::Bool => n.div_ceil(8),
            DataType::String => n * 4,
            _ => n * encoding(dtype, self.is_big)?.size(),
        };
        check(&(start..start.saturating_add(bytes as u64)), self.source.size())?;
        Ok(shape)
    }

    /// The shape of an array, and the byte where its values start.
    fn head(&self, start: u64) -> Result<(Vec<usize>, u64)> {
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

    /// Where a section of each of these arrays is. In front of each of them has to be the shape that the section is
    /// about. An array that starts at 0 is one that nobody has written.
    pub fn each_block(
        &self,
        rows: impl Fn(usize) -> u64,
        starts: &[u64],
        section: &Section,
        mut add: impl FnMut(Block, u32) -> Result<()>,
    ) -> Result<()> {
        if let Some(i) = starts.iter().position(|&start| start == 0) {
            return Err(damaged!("row {} has no value", rows(i)));
        }
        let words = if self.is_counted { 1 } else { 0 } + 1 + section.shape.len();
        let mut heads = vec![0; starts.len() * words * 4];
        let mut gather = Gather::new(
            &self.source,
            Encoding::Plain { size: 4, swapped: None },
            Goal::Read(&mut heads),
        );
        for (i, &start) in starts.iter().enumerate() {
            // The shape is checked before anything else is read. A file can end behind a shorter one.
            let left = self.source.size().saturating_sub(start) / 4;
            if left < 2 {
                check(&(start..start.saturating_add(8)), self.source.size())?;
            }
            gather.add(Block::run(start, 0, i * words, words.min(left as usize)))?;
        }
        gather.finish()?;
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
                return Err(other_shape(rows(i), &self.head(start)?.0, &section.shape));
            }
            let sharers = if self.is_counted { self.number(head, 0) } else { 1 };
            add(
                section.block(start + words as u64 * 4, 0, i * section.len(), 1),
                sharers,
            )?;
        }
        Ok(())
    }

    /// Read a section of each of these arrays.
    pub fn read(
        &self,
        rows: impl Fn(usize) -> u64,
        starts: &[u64],
        encoding: Encoding,
        section: &Section,
        out: &mut [u8],
    ) -> Result<()> {
        let mut gather = Gather::new(&self.source, encoding, Goal::Read(out));
        self.each_block(rows, starts, section, |block, _| gather.add(block))?;
        gather.finish()
    }

    /// Where a section of each of these arrays is, for somebody who writes it.
    pub fn blocks(&self, rows: impl Fn(usize) -> u64, starts: &[u64], section: &Section) -> Result<Vec<Block>> {
        let mut blocks = Vec::with_capacity(starts.len());
        self.each_block(rows, starts, section, |block, sharers| {
            if sharers > 1 {
                return Err(unsupported!(
                    "some of its arrays belong to several rows, and stay as they are"
                ));
            }
            blocks.push(block);
            Ok(())
        })?;
        Ok(blocks)
    }

    /// Write new arrays of one shape behind all others, and say where they start. The bytes are as the table has them.
    pub fn append(&self, context: &Context, suffix: &str, shape: &[usize], arrays: &[&[u8]]) -> Result<Vec<u64>> {
        let word = |number: u32| {
            if self.is_big {
                number.to_be_bytes()
            } else {
                number.to_le_bytes()
            }
        };
        let long = |number: u64| {
            if self.is_big {
                number.to_be_bytes()
            } else {
                number.to_le_bytes()
            }
        };
        let mut head = Vec::new();
        if self.is_counted {
            head.extend(word(1));
        }
        head.extend(word(shape.len() as u32));
        for &n in shape.iter().rev() {
            let n = i32::try_from(n).map_err(|_| argument!("an axis with {n} places is too long"))?;
            head.extend(word(n as u32));
        }
        // The file says itself how long it is.
        let end = self.source.read_range(4..12)?.try_into().expect("it has eight bytes");
        let end = if self.is_big {
            u64::from_be_bytes(end)
        } else {
            u64::from_le_bytes(end)
        };
        if end < 12 || end > self.source.size() {
            return Err(damaged!(
                "the file with arrays says that it has {end} bytes, and has {}",
                self.source.size()
            ));
        }
        let (mut new, mut starts) = (Vec::new(), Vec::new());
        for array in arrays {
            starts.push(end + new.len() as u64);
            new.extend_from_slice(&head);
            new.extend_from_slice(array);
        }
        context.write(suffix, &[(end, &new), (4, &long(end + new.len() as u64))])?;
        Ok(starts)
    }

    pub fn strings(&self, start: u64) -> Result<Vec<String>> {
        let (shape, start) = self.head(start)?;
        let n = volume(&shape)?;
        let length = n
            .checked_mul(4)
            .ok_or_else(|| damaged!("there are {n} strings in one cell"))?;
        let mut places = self.source.read_range(start..start + length as u64)?;
        if let Encoding::Plain { swapped, .. } = encoding(DataType::UInt, self.is_big)? {
            swap(&mut places, swapped);
        }
        let string = |&place: &[u8; 4]| match u64::from(u32::from_ne_bytes(place)) {
            0 => Ok(String::new()),
            start => {
                let length = self.number(&self.source.read_range(start..start + 4)?, 0);
                let bytes = self.source.read_range(start + 4..start + 4 + u64::from(length))?;
                Ok(String::from_utf8_lossy(&bytes).into_owned())
            }
        };
        places.as_chunks::<4>().0.iter().map(string).collect()
    }
}
