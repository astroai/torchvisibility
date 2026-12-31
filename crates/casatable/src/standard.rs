//! StandardStMan: rows in buckets of equal size, and in a bucket one column after the other. Long strings and arrays of
//! strings are in buckets of their own, and other arrays in another file.

use std::collections::HashMap;
use std::sync::Arc;

use bolide_base::Result;
use bolide_base::lock::Lock;
use bolide_gather::{Block, Encoding, Gather, Goal, Origin};

use crate::aips::AipsIo;
use crate::arrays::ArrayFile;
use crate::cells::{Rows, Section, volume};
use crate::description::{ColumnDescription, Manager};
use crate::error::damaged;
use crate::manager::{Context, Lazy, StorageManager, encoding, other_shape};
use crate::record::DataType;
use crate::table::Table;

/// Buckets start behind the header.
const HEADER: u64 = 512;
/// What is in front of the strings in a bucket: four numbers, of which the last one is the bucket where they go on.
const STRING_HEADER: usize = 16;
/// Strings of up to this length are where the row is.
const SHORT: usize = 8;

/// Columns that were added together, and the buckets that they have.
struct Set {
    /// The last row in each bucket.
    last_rows: Vec<u64>,
    buckets: Vec<u64>,
}

struct Column {
    description: Arc<ColumnDescription>,
    set: usize,
    /// Where the column starts in a bucket.
    offset: u64,
}

pub(crate) struct Standard {
    context: Context,
    source: Arc<dyn Origin>,
    bucket_bytes: u64,
    buckets: u64,
    sets: Vec<Set>,
    columns: Vec<Column>,
    arrays: Lazy<ArrayFile>,
    /// Buckets with strings that were read lately.
    strings: Lock<HashMap<usize, Vec<u8>>>,
}

impl Standard {
    pub fn open(context: Context, manager: &Manager, columns: &[Arc<ColumnDescription>]) -> Result<Standard> {
        let mut notes = AipsIo::new(&manager.notes, true);
        let object = notes.start("SSM")?;
        notes.string()?; // the name of this manager
        let offsets = notes.block(4, AipsIo::u32)?;
        let sets = notes.block(4, AipsIo::u32)?;
        notes.end(object)?;

        let source = context.open("")?;
        let header = source.read_range(0..HEADER.min(source.size()))?;
        let mut io = AipsIo::new(&header, context.is_big);
        let object = io.start("StandardStMan")?;
        if object.version > 2 && io.bool()? != context.is_big {
            return Err(damaged!("StandardStMan has another order of bytes than the table"));
        }
        let bucket_bytes = u64::from(io.u32()?);
        let buckets = u64::from(io.u32()?);
        io.u32()?; // the size of the cache
        io.u32()?; // unused buckets, and the first of them
        io.i32()?;
        let index_buckets = io.u32()?;
        let mut bucket = io.i32()?;
        let index_offset = if object.version > 1 { io.u32()? } else { 0 };
        io.i32()?; // the last bucket with strings
        let index_bytes = u64::from(io.u32()?);
        let n = io.u32()? as usize;
        io.end(object)?;

        if index_bytes > source.size() {
            return Err(damaged!(
                "the index has {index_bytes} bytes, and its file has {}",
                source.size()
            ));
        }
        // The index can be longer than a bucket. Every part begins with the number of the next bucket, twice.
        let mut index = Vec::new();
        for _ in 0..index_buckets {
            let start = u64::try_from(bucket).ok().filter(|&bucket| bucket < buckets);
            let start =
                HEADER + start.ok_or_else(|| damaged!("there is no bucket {bucket} for the index"))? * bucket_bytes;
            let left = index_bytes.saturating_sub(index.len() as u64);
            let (from, length) = match index_offset {
                0 => (start + 8, left.min(bucket_bytes.saturating_sub(8))),
                offset => (start + u64::from(offset), left),
            };
            if length == 0 {
                break;
            }
            let next = source.read_range(start..start + 8)?;
            bucket = i32::from_be_bytes(next[4..].try_into().expect("it has four bytes"));
            index.extend(source.read_range(from..from + length)?);
        }
        let mut io = AipsIo::new(&index, context.is_big);
        let all = (0..n)
            .map(|_| Set::read(&mut io, buckets))
            .collect::<Result<Vec<_>>>()?;

        let place = |(i, description): (usize, &Arc<ColumnDescription>)| {
            let set = sets.get(i).map(|&set| set as usize).filter(|&set| set < all.len());
            let (Some(set), Some(&offset)) = (set, offsets.get(i)) else {
                return Err(damaged!(
                    "StandardStMan has no buckets for the column {}",
                    description.name
                ));
            };
            Ok(Column {
                description: description.clone(),
                set,
                offset: offset.into(),
            })
        };
        let described = columns.iter().enumerate().map(place).collect::<Result<_>>()?;
        let arrays = Lazy::default();
        Ok(Standard {
            context,
            source,
            bucket_bytes,
            buckets,
            sets: all,
            columns: described,
            arrays,
            strings: Lock::default(),
        })
    }

    /// Call `add` for a section of the cell in each of these rows.
    fn each_block(
        &self,
        column: &Column,
        rows: &Rows,
        section: &Section,
        mut add: impl FnMut(Block) -> Result<()>,
    ) -> Result<()> {
        let (size, mut to) = (section.len(), 0);
        let cell = volume(&section.shape)?;
        for (mut row, mut n) in rows.runs() {
            while n > 0 {
                let (start, first, last) = self.find(column, row)?;
                let count = n.min(usize::try_from(last - row).unwrap_or(usize::MAX).saturating_add(1));
                let from = (row - first)
                    .checked_mul(cell as u64)
                    .ok_or_else(|| damaged!("row {row} is too far"))?;
                add(section.block(start, from, to * size, count))?;
                (row, n, to) = (row + count as u64, n - count, to + count);
            }
        }
        Ok(())
    }

    fn gather(&self, column: &Column, rows: &Rows, encoding: Encoding, section: &Section, goal: Goal) -> Result<()> {
        let mut gather = Gather::new(&self.source, encoding, goal);
        self.each_block(column, rows, section, |block| gather.add(block))?;
        gather.finish()
    }

    /// Write values, or the places of arrays and strings, to where the rows are.
    fn put(
        &self,
        column: &Column,
        rows: &Rows,
        encoding: Encoding,
        section: &Section,
        values: &[u8],
        threads: usize,
    ) -> Result<()> {
        let mut blocks = Vec::new();
        self.each_block(column, rows, section, |block| {
            blocks.push(block);
            Ok(())
        })?;
        self.context.put("", encoding, blocks, values, threads)
    }

    /// Where the column starts in the bucket of a row, and the first and last row there.
    fn find(&self, column: &Column, row: u64) -> Result<(u64, u64, u64)> {
        let set = &self.sets[column.set];
        let i = set.last_rows.partition_point(|&last| last < row);
        let bucket = set.buckets.get(i).ok_or_else(|| damaged!("no bucket has row {row}"))?;
        let first = if i == 0 { 0 } else { set.last_rows[i - 1] + 1 };
        Ok((
            HEADER + bucket * self.bucket_bytes + column.offset,
            first,
            set.last_rows[i],
        ))
    }

    /// Whether a section is about the shape of all cells of a column.
    fn check_direct(&self, column: &Column, rows: &Rows, section: &Section) -> Result<()> {
        let fixed = column.description.shape.as_deref().unwrap_or_default();
        if column.description.is_array && *fixed != section.shape {
            return Err(other_shape(rows.get(0), fixed, &section.shape));
        }
        Ok(())
    }

    fn arrays(&self) -> Result<Arc<ArrayFile>> {
        self.arrays.get(|| ArrayFile::open(&self.context, "i"))
    }

    /// Where the arrays of these rows start in the other file.
    fn starts(&self, column: &Column, rows: &Rows) -> Result<Vec<u64>> {
        let mut bytes = vec![0; rows.len() * 8];
        self.gather(
            column,
            rows,
            encoding(DataType::Int64, self.context.is_big)?,
            &Section::all(&[]),
            Goal::Read(&mut bytes),
        )?;
        Ok(bytes
            .as_chunks()
            .0
            .iter()
            .map(|&start| u64::from_ne_bytes(start))
            .collect())
    }

    /// Whether the file can have so many bytes for each row. A damaged table can have any number of rows.
    fn check_room(&self, rows: &Rows, size: usize) -> Result<()> {
        match rows {
            Rows::Range(_) if rows.len() as u64 > self.source.size() / size as u64 => {
                Err(damaged!("the file is too short for {} rows", rows.len()))
            }
            _ => Ok(()),
        }
    }

    /// The bucket, offset and length of the string in every row, which can be the string itself.
    fn string_places(&self, column: &Column, rows: &Rows) -> Result<Vec<[u8; 12]>> {
        self.check_room(rows, 12)?;
        let mut places = vec![[0; 12]; rows.len()];
        let encoding = Encoding::Plain {
            size: 12,
            swapped: None,
        };
        self.gather(
            column,
            rows,
            encoding,
            &Section::all(&[]),
            Goal::Read(places.as_flattened_mut()),
        )?;
        Ok(places)
    }

    /// The bucket, the offset or the length in the place of a string.
    fn number(&self, place: &[u8; 12], i: usize) -> Result<usize> {
        let word = place.as_chunks().0[i];
        let number = if self.context.is_big {
            i32::from_be_bytes(word)
        } else {
            i32::from_le_bytes(word)
        };
        usize::try_from(number).map_err(|_| damaged!("{number} is no place for a string"))
    }

    /// Bytes from buckets with strings. They go on in the next bucket when one is full.
    fn heap(&self, place: &[u8; 12]) -> Result<Vec<u8>> {
        let mut buckets = self.strings.lock();
        let mut bucket = self.number(place, 0)?;
        let mut offset = self.number(place, 1)?;
        let mut left = self.number(place, 2)?;
        if left as u64 > self.source.size() {
            return Err(damaged!("a string of {left} bytes is longer than its file"));
        }
        let mut string = Vec::with_capacity(left);
        loop {
            if !buckets.contains_key(&bucket) {
                if bucket as u64 >= self.buckets {
                    return Err(damaged!("there is no bucket {bucket} for strings"));
                }
                let start = HEADER + bucket as u64 * self.bucket_bytes;
                let bytes = self.source.read_range(start..start + self.bucket_bytes)?;
                if buckets.len() == 64 {
                    buckets.clear();
                }
                buckets.insert(bucket, bytes);
            }
            let bytes = &buckets[&bucket];
            let strings = bytes.get(STRING_HEADER..).and_then(|bytes| bytes.get(offset..));
            let strings = strings.ok_or_else(|| damaged!("a string starts behind its bucket"))?;
            let n = left.min(strings.len());
            string.extend_from_slice(&strings[..n]);
            left -= n;
            if left == 0 {
                return Ok(string);
            }
            // A bucket without room for strings would go round in circles.
            if n == 0 && offset == 0 {
                return Err(damaged!("a bucket has no room for strings"));
            }
            (bucket, offset) = (heap_number(bytes, 12)?, 0);
        }
    }

    fn array_of_strings(&self, column: &Column, row: u64, place: &[u8; 12]) -> Result<Vec<String>> {
        let description = &column.description;
        let fixed = description.shape.as_deref().filter(|_| description.is_direct);
        if self.number(place, 2)? == 0 {
            return nothing(fixed.ok_or_else(|| damaged!("row {row} has no value"))?);
        }
        let bytes = self.heap(place)?;
        // With a fixed shape there are only the strings, each with its length in front.
        let (n, mut at) = match fixed {
            Some(shape) => (volume(shape)?, 0),
            None => {
                let (shape, at) = heap_shape(&bytes)?;
                // Somebody can say which shape an array has, and never write it.
                if heap_number(&bytes, at)? == 0 {
                    return nothing(&shape);
                }
                (volume(&shape)?, at + 4)
            }
        };
        if n > bytes.len() / 4 {
            return Err(damaged!("{n} strings cannot be in {} bytes", bytes.len()));
        }
        (0..n)
            .map(|_| {
                let length = heap_number(&bytes, at)?;
                let string = bytes.get(at + 4..).and_then(|rest| rest.get(..length));
                at += 4 + length;
                Ok(text(string.ok_or_else(|| damaged!("a string is cut off"))?))
            })
            .collect()
    }
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// An array of strings that nobody has written.
fn nothing(shape: &[usize]) -> Result<Vec<String>> {
    match volume(shape)? {
        n @ 0..=0xffff => Ok(vec![String::new(); n]),
        n => Err(damaged!("no cell has {n} strings")),
    }
}

/// Whatever the order of bytes in the table is, buckets with strings have the highest byte first.
fn heap_number(bytes: &[u8], at: usize) -> Result<usize> {
    let word = bytes.get(at..).and_then(|rest| rest.first_chunk());
    let number = word.and_then(|word| usize::try_from(i32::from_be_bytes(*word)).ok());
    number.ok_or_else(|| damaged!("a string has no length"))
}

/// The shape of an array of strings, which is in front of them, and how many bytes it takes.
fn heap_shape(bytes: &[u8]) -> Result<(Vec<usize>, usize)> {
    let ndim = heap_number(bytes, 0)?;
    if ndim > bytes.len() / 4 {
        return Err(damaged!("a shape is cut off"));
    }
    let shape = (1..=ndim)
        .rev()
        .map(|axis| heap_number(bytes, axis * 4))
        .collect::<Result<_>>()?;
    Ok((shape, (ndim + 1) * 4))
}

impl Set {
    fn read(io: &mut AipsIo, buckets: u64) -> Result<Set> {
        let object = io.start("SSMIndex")?;
        let used = io.u32()? as usize;
        io.u32()?; // rows that fit into a bucket
        io.i32()?; // columns
        let map = io.start("SimpleOrderedMap")?; // room that columns left
        io.i32()?;
        let n = io.u32()? as usize;
        io.u32()?;
        io.list(n, 8, |io| Ok((io.i32()?, io.i32()?)))?;
        io.end(map)?;
        let mut last_rows = match object.version {
            1 => io.block(4, |io| Ok(io.u32()?.into()))?,
            _ => io.block(8, AipsIo::u64)?,
        };
        let mut numbers = io.block(4, |io| Ok(io.u32()?.into()))?;
        io.end(object)?;
        if last_rows.len() < used || numbers.len() < used {
            return Err(damaged!("the index has {used} buckets, and names {}", numbers.len()));
        }
        last_rows.truncate(used);
        numbers.truncate(used);
        if !last_rows.windows(2).all(|pair| pair[0] < pair[1]) || numbers.iter().any(|&bucket| bucket >= buckets) {
            return Err(damaged!("the index contradicts itself"));
        }
        Ok(Set {
            last_rows,
            buckets: numbers,
        })
    }
}

impl StorageManager for Standard {
    fn rows(&self) -> Option<u64> {
        let ends = self.sets.iter().filter_map(|set| set.last_rows.last());
        Some(ends.max().map_or(0, |&last| last.saturating_add(1)))
    }

    fn shape(&self, _table: &Table, column: usize, row: u64) -> Result<Option<Vec<usize>>> {
        let column = &self.columns[column];
        if column.description.is_direct {
            return Ok(column.description.shape.clone());
        }
        if column.description.dtype == DataType::String {
            let place = self.string_places(column, &Rows::Range(row..row + 1))?[0];
            if self.number(&place, 2)? == 0 {
                return Ok(None);
            }
            return Ok(Some(heap_shape(&self.heap(&place)?)?.0));
        }
        match self.starts(column, &Rows::Range(row..row + 1))?[0] {
            0 => Ok(None),
            start => Ok(Some(self.arrays()?.shape(start)?.0)),
        }
    }

    fn read(&self, _table: &Table, column: usize, rows: &Rows, section: &Section, goal: Goal) -> Result<()> {
        let column = &self.columns[column];
        let encoding = encoding(column.description.dtype, self.context.is_big)?;
        if !column.description.is_array || column.description.is_direct {
            self.check_direct(column, rows, section)?;
            return self.gather(column, rows, encoding, section, goal);
        }
        let Some(out) = goal.memory() else { return Ok(()) };
        let starts = self.starts(column, rows)?;
        self.arrays()?.read(|i| rows.get(i), &starts, encoding, section, out)
    }

    fn write(
        &self,
        _table: &Table,
        column: usize,
        rows: &Rows,
        section: &Section,
        values: &[u8],
        threads: usize,
    ) -> Result<()> {
        let column = &self.columns[column];
        let encoding = encoding(column.description.dtype, self.context.is_big)?;
        if !column.description.is_array || column.description.is_direct {
            self.check_direct(column, rows, section)?;
            return self.put(column, rows, encoding, section, values, threads);
        }
        let starts = self.starts(column, rows)?;
        let blocks = self.arrays()?.blocks(|i| rows.get(i), &starts, section)?;
        self.context.put("i", encoding, blocks, values, threads)
    }

    fn strings(&self, _table: &Table, column: usize, rows: &Rows) -> Result<Vec<Vec<String>>> {
        let column = &self.columns[column];
        let description = &column.description;
        if !description.is_array && description.max_length > 0 {
            let size = description.max_length;
            if size as u64 > self.bucket_bytes.min(self.source.size()) {
                return Err(damaged!("no bucket has room for a string of {size} bytes"));
            }
            self.check_room(rows, size)?;
            let mut bytes = vec![0; size * rows.len()];
            let encoding = Encoding::Plain { size, swapped: None };
            self.gather(column, rows, encoding, &Section::all(&[]), Goal::Read(&mut bytes))?;
            let before_zero = |bytes: &[u8]| text(bytes.split(|&byte| byte == 0).next().unwrap_or_default());
            return Ok(bytes.chunks(size).map(|bytes| vec![before_zero(bytes)]).collect());
        }
        let places = self.string_places(column, rows)?;
        let strings = |(i, place): (usize, &[u8; 12])| {
            if description.is_array {
                return self.array_of_strings(column, rows.get(i), place);
            }
            Ok(vec![match self.number(place, 2)? {
                length @ 0..=SHORT => text(&place[..length]),
                _ => text(&self.heap(place)?),
            }])
        };
        places.iter().enumerate().map(strings).collect()
    }

    fn rows_together(&self, _table: &Table, column: usize) -> u64 {
        self.sets[self.columns[column].set]
            .last_rows
            .first()
            .map_or(1, |&last| last.saturating_add(1))
    }
}
