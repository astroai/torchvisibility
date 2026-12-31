//! StandardStMan: rows in buckets of equal size, and in a bucket one column after the other. Long strings and arrays of
//! strings are in buckets of their own, and other arrays in another file.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use bolide_base::Result;
use bolide_base::lock::Lock;
use bolide_gather::{Block, Encoding, Gather, Goal, Origin};

use crate::aips::{AipsIo, Writer};
use crate::arrays::ArrayFile;
use crate::cells::{Rows, Section, volume};
use crate::description::{ColumnDescription, Manager};
use crate::error::{argument, damaged};
use crate::manager::{Context, Edit, Lazy, StorageManager, encoding, other_shape};
use crate::record::DataType;
use crate::table::Table;

/// Buckets start behind the header.
const HEADER: u64 = 512;
/// What is in front of the strings in a bucket: four numbers, of which the last one is the bucket where they go on.
const STRING_HEADER: usize = 16;
/// Strings of up to this length are where the row is.
const SHORT: usize = 8;
/// About so many bytes of new arrays are written at once.
const ARRAYS_AT_ONCE: usize = 1 << 24;

/// What is in front of a part of the index: the number of the next bucket, twice. The first one also counts for buckets
/// that nobody uses, and the second one for the index.
const LINKS: u64 = 8;

/// What the file begins with.
#[derive(Clone)]
pub(crate) struct Header {
    pub bucket_bytes: u32,
    pub buckets: u32,
    pub cache: u32,
    /// How many buckets nobody uses, and the first of them.
    pub unused: u32,
    pub first_unused: i32,
    pub index_buckets: u32,
    pub first_index: i32,
    /// Where the index is in its bucket if it only needs a part of it, or 0.
    pub index_offset: u32,
    pub last_strings: i32,
    pub index_bytes: u32,
    pub sets: u32,
}

/// Columns that were added together, and the buckets that they have.
#[derive(Clone)]
struct Set {
    /// The last row in each bucket.
    last_rows: Vec<u64>,
    buckets: Vec<u64>,
    rows_in_bucket: u64,
    /// The number of its columns, and room that others have left. Both are as in the file.
    about: Vec<u8>,
}

#[derive(Clone)]
struct Column {
    description: Arc<ColumnDescription>,
    set: usize,
    /// Where the column starts in a bucket.
    offset: u64,
}

pub(crate) struct Standard {
    context: Context,
    source: Arc<dyn Origin>,
    header: Header,
    /// The buckets with the index.
    index: Vec<u64>,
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
        let header = Header::read(&header, context.is_big)?;
        let (bucket_bytes, index_bytes) = (u64::from(header.bucket_bytes), u64::from(header.index_bytes));
        if index_bytes > source.size() {
            return Err(damaged!(
                "the index has {index_bytes} bytes, and its file has {}",
                source.size()
            ));
        }
        // The index can be longer than a bucket.
        let (mut index, mut in_buckets, mut bucket) = (Vec::new(), Vec::new(), header.first_index);
        for _ in 0..header.index_buckets {
            let start = header.start(bucket)?;
            let left = index_bytes.saturating_sub(index.len() as u64);
            let (from, length) = match header.index_offset {
                0 => (start + LINKS, left.min(bucket_bytes.saturating_sub(LINKS))),
                offset => (start + u64::from(offset), left),
            };
            if length == 0 {
                break;
            }
            in_buckets.push(bucket as u64);
            let next = source.read_range(start..start + LINKS)?;
            bucket = i32::from_be_bytes(next[4..].try_into().expect("it has four bytes"));
            index.extend(source.read_range(from..from + length)?);
        }
        let mut io = AipsIo::new(&index, context.is_big);
        let all = (0..header.sets)
            .map(|_| Set::read(&mut io, &index, header.buckets.into()))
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
            header,
            index: in_buckets,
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
        self.check_bucket(column)?;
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
            HEADER + bucket * u64::from(self.header.bucket_bytes) + column.offset,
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

    /// Whether a bucket has room for the cells of a column in all of its rows. What does not fit would be written over the
    /// next column.
    fn check_bucket(&self, column: &Column) -> Result<()> {
        let about = &column.description;
        let bits = match about.dtype {
            DataType::String if !about.is_array && about.max_length > 0 => Some(about.max_length as u64 * 8),
            DataType::String => Some(12 * 8),
            _ if about.is_array && !about.is_direct => Some(8 * 8),
            dtype => {
                let shape = about.shape.as_deref().filter(|_| about.is_array).unwrap_or_default();
                let bits = match encoding(dtype, self.context.is_big)? {
                    Encoding::Bits => 1,
                    Encoding::Plain { size, .. } => size as u64 * 8,
                };
                (volume(shape)? as u64).checked_mul(bits)
            }
        };
        let end = bits
            .and_then(|bits| bits.checked_mul(self.sets[column.set].rows_in_bucket))
            .and_then(|bits| column.offset.checked_add(bits.div_ceil(8)));
        if end.is_none_or(|end| end > self.header.bucket_bytes.into()) {
            return Err(damaged!(
                "the cells of the column {} do not fit into a bucket",
                about.name
            ));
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
                let start = self.header.start(bucket as i32)?;
                let end = start + u64::from(self.header.bucket_bytes);
                let bytes = self.source.read_range(start..end)?;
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

impl Header {
    fn read(bytes: &[u8], is_big: bool) -> Result<Header> {
        let mut io = AipsIo::new(bytes, is_big);
        let object = io.start("StandardStMan")?;
        if object.version > 2 && io.bool()? != is_big {
            return Err(damaged!("StandardStMan has another order of bytes than the table"));
        }
        let header = Header {
            bucket_bytes: io.u32()?,
            buckets: io.u32()?,
            cache: io.u32()?,
            unused: io.u32()?,
            first_unused: io.i32()?,
            index_buckets: io.u32()?,
            first_index: io.i32()?,
            index_offset: if object.version > 1 { io.u32()? } else { 0 },
            last_strings: io.i32()?,
            index_bytes: io.u32()?,
            sets: io.u32()?,
        };
        io.end(object)?;
        Ok(header)
    }

    pub fn write(&self, is_big: bool) -> Vec<u8> {
        let mut io = Writer::new(is_big);
        // Older programs know the second version, which can only be this one.
        if is_big {
            io.start("StandardStMan", 2);
        } else {
            io.start("StandardStMan", 3).u8(0);
        }
        io.u32(self.bucket_bytes)
            .u32(self.buckets)
            .u32(self.cache)
            .u32(self.unused)
            .i32(self.first_unused)
            .u32(self.index_buckets)
            .i32(self.first_index)
            .u32(self.index_offset)
            .i32(self.last_strings)
            .u32(self.index_bytes)
            .u32(self.sets)
            .end();
        io.finish()
    }

    /// Where a bucket starts.
    fn start(&self, bucket: i32) -> Result<u64> {
        let number = u32::try_from(bucket).ok().filter(|&number| number < self.buckets);
        let number = number.ok_or_else(|| damaged!("there is no bucket {bucket}"))?;
        Ok(HEADER + u64::from(number) * u64::from(self.bucket_bytes))
    }
}

impl Set {
    /// `index` has all that `io` reads from.
    fn read(io: &mut AipsIo, index: &[u8], buckets: u64) -> Result<Set> {
        let object = io.start("SSMIndex")?;
        let used = io.u32()? as usize;
        let rows_in_bucket = io.u32()?.into();
        let start = io.at();
        io.i32()?;
        let map = io.start("SimpleOrderedMap")?;
        io.i32()?;
        let n = io.u32()? as usize;
        io.u32()?;
        io.list(n, 8, |io| Ok((io.i32()?, io.i32()?)))?;
        io.end(map)?;
        let about = index[start..io.at()].to_vec();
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
            rows_in_bucket,
            about,
        })
    }

    fn write(&self, io: &mut Writer) {
        io.start("SSMIndex", 1)
            .count(self.buckets.len())
            .count(self.rows_in_bucket as usize)
            .put(&self.about)
            .block(self.last_rows.iter().map(|&row| row as u32))
            .block(self.buckets.iter().map(|&bucket| bucket as u32))
            .end();
    }

    fn rows(&self) -> u64 {
        self.last_rows.last().map_or(0, |&last| last.saturating_add(1))
    }

    /// Take new rows in, and new buckets behind all others, if the last one is full. This says up to which row the last one
    /// goes that was there before.
    fn extend(&mut self, rows: &Range<u64>, buckets: &mut u32) -> Result<u64> {
        if self.rows() < rows.start || self.rows_in_bucket == 0 {
            return Err(damaged!(
                "it has {} rows, {} in a bucket, and the table has {}",
                self.rows(),
                self.rows_in_bucket,
                rows.start
            ));
        }
        // Buckets of an earlier try that was interrupted stay unused.
        let used = match rows.start.checked_sub(1) {
            Some(last) => self.last_rows.partition_point(|&other| other < last) + 1,
            None => 0,
        };
        self.last_rows.truncate(used);
        self.buckets.truncate(used);
        let mut end = rows.start;
        if used > 0 {
            let first = used.checked_sub(2).map_or(0, |i| self.last_rows[i] + 1);
            end = (first + self.rows_in_bucket).clamp(rows.start, rows.end);
            self.last_rows[used - 1] = end - 1;
        }
        let end_of_old = end;
        while end < rows.end {
            end = (end + self.rows_in_bucket).min(rows.end);
            self.last_rows.push(end - 1);
            self.buckets.push((*buckets).into());
            *buckets = buckets
                .checked_add(1)
                .filter(|&buckets| buckets < i32::MAX as u32)
                .ok_or_else(|| argument!("so many rows do not fit into this kind of column"))?;
        }
        Ok(end_of_old)
    }
}

/// What it takes to have more rows.
impl Standard {
    /// Write the index to where nobody looks, and say in the header where that is. The old one stays until the header is
    /// written, and its buckets are free then.
    fn put_index(&self, header: &mut Header, sets: &[Set]) -> Result<Vec<(u64, Vec<u8>)>> {
        let mut io = Writer::new(self.context.is_big);
        sets.iter().for_each(|set| set.write(&mut io));
        let index = io.finish();
        let room = u64::from(header.bucket_bytes).saturating_sub(LINKS) as usize;
        if room < LINKS as usize {
            return Err(damaged!("its buckets have {} bytes", header.bucket_bytes));
        }
        let was_short = header.index_offset > 0 && header.index_bytes as usize <= room / 2;
        let is_short = index.len() <= room / 2;
        header.index_bytes = index.len() as u32;
        if is_short && was_short {
            // One half of the bucket has the old one, and the other half is for the new one.
            let half = LINKS as u32 + room as u32 / 2;
            header.index_offset = if header.index_offset == LINKS as u32 {
                half
            } else {
                LINKS as u32
            };
            let at = header.start(header.first_index)? + u64::from(header.index_offset);
            return Ok(vec![(at, index)]);
        }
        let mut pieces = Vec::new();
        let n = index.len().div_ceil(room);
        let mut buckets = Vec::new();
        // The way from one unused bucket to the next stays as it is, so that the old header is still right.
        while buckets.len() < n && header.unused > 0 {
            let start = header.start(header.first_unused)?;
            buckets.push((header.first_unused, true));
            let next = self.source.read_range(start..start + 4)?;
            header.first_unused = i32::from_be_bytes(next.try_into().expect("it has four bytes"));
            header.unused -= 1;
        }
        while buckets.len() < n {
            buckets.push((header.buckets as i32, false));
            header.buckets += 1;
        }
        for (i, (part, &(bucket, was_unused))) in index.chunks(room).zip(&buckets).enumerate() {
            let next = buckets.get(i + 1).map_or(-1, |next| next.0).to_be_bytes();
            let at = header.start(bucket)?;
            if !was_unused {
                pieces.push((at, next.to_vec()));
            }
            pieces.push((at + 4, [&next, part].concat()));
        }
        // The buckets of the old index are the first ones that nobody uses. Only its other numbers lead through it.
        for (i, &bucket) in self.index.iter().enumerate() {
            let next = self.index.get(i + 1).map_or(header.first_unused, |&next| next as i32);
            pieces.push((header.start(bucket as i32)?, next.to_be_bytes().to_vec()));
        }
        if let Some(&first) = self.index.first() {
            header.first_unused = first as i32;
            header.unused += self.index.len() as u32;
        }
        header.first_index = buckets[0].0;
        header.index_buckets = n as u32;
        header.index_offset = if is_short { LINKS as u32 } else { 0 };
        Ok(pieces)
    }

    /// Arrays without anything but zeros for these rows, all of the same shape, and where they start.
    fn new_arrays(&self, column: &Column, rows: &Range<u64>, shape: &[usize]) -> Result<Vec<u8>> {
        let n = volume(shape)?;
        let bytes = match encoding(column.description.dtype, self.context.is_big)? {
            Encoding::Bits => n.div_ceil(8),
            Encoding::Plain { size, .. } => n.saturating_mul(size),
        };
        let (array, mut starts) = (vec![0; bytes], Vec::new());
        // Not all of them at once, because they can be many.
        let many = (ARRAYS_AT_ONCE / (bytes + 64)).max(1) as u64;
        let mut left = rows.end - rows.start;
        while left > 0 {
            let now = left.min(many);
            let arrays = ArrayFile::open(&self.context, "i")?;
            starts.extend(arrays.append(&self.context, "i", shape, &vec![&array[..]; now as usize])?);
            left -= now;
        }
        Ok(starts.into_iter().flat_map(u64::to_ne_bytes).collect())
    }
}

impl StorageManager for Standard {
    fn rows(&self) -> Option<u64> {
        Some(self.sets.iter().map(Set::rows).max().unwrap_or(0))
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
            start => Ok(Some(self.arrays()?.shape(start, column.description.dtype)?)),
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

    fn extend(&self, _table: &Table, rows: Range<u64>, shapes: &[Option<Vec<usize>>]) -> Result<Option<Edit>> {
        for column in &self.columns {
            self.check_bucket(column)?;
        }
        let mut new = Standard {
            context: self.context.clone(),
            source: self.source.clone(),
            header: self.header.clone(),
            index: Vec::new(),
            sets: self.sets.clone(),
            columns: self.columns.clone(),
            arrays: Lazy::default(),
            strings: Lock::default(),
        };
        let ends = new
            .sets
            .iter_mut()
            .map(|set| set.extend(&rows, &mut new.header.buckets));
        let ends = ends.collect::<Result<Vec<_>>>()?;
        let pieces = self.put_index(&mut new.header, &new.sets)?;
        let end = |header: &Header| HEADER + u64::from(header.buckets) * u64::from(header.bucket_bytes);
        self.context.grow("", end(&self.header), end(&new.header))?;
        let pieces: Vec<_> = pieces.iter().map(|(at, bytes)| (*at, &bytes[..])).collect();
        self.context.write("", &pieces)?;
        for (column, shape) in new.columns.iter().zip(shapes) {
            // Rows that somebody has removed can have left something in the last bucket.
            let there = Rows::Range(rows.start..ends[column.set]);
            let about = &column.description;
            let nothing = |size, section: Section| {
                let encoding = Encoding::Plain { size, swapped: None };
                new.put(column, &there, encoding, &section, &vec![0; size * there.len()], 1)
            };
            match (about.dtype, about.is_array) {
                (DataType::String, false) if about.max_length > 0 => nothing(about.max_length, Section::all(&[]))?,
                (DataType::String, _) => nothing(12, Section::all(&[]))?,
                (dtype, _) if !about.is_array || about.is_direct => {
                    let section = Section::all(about.shape.as_deref().filter(|_| about.is_array).unwrap_or_default());
                    let encoding = encoding(dtype, self.context.is_big)?;
                    let zeros = vec![0; there.len() * section.len() * encoding.size()];
                    new.put(column, &there, encoding, &section, &zeros, 1)?;
                }
                _ => {
                    nothing(8, Section::all(&[]))?;
                    if let Some(shape) = shape {
                        let starts = new.new_arrays(column, &rows, shape)?;
                        let encoding = encoding(DataType::Int64, self.context.is_big)?;
                        let rows = Rows::Range(rows.clone());
                        new.put(column, &rows, encoding, &Section::all(&[]), &starts, 1)?;
                    }
                }
            }
        }
        Ok(Some((0, new.header.write(self.context.is_big))))
    }

    fn strings(&self, _table: &Table, column: usize, rows: &Rows) -> Result<Vec<Vec<String>>> {
        let column = &self.columns[column];
        let description = &column.description;
        if !description.is_array && description.max_length > 0 {
            let size = description.max_length;
            if size as u64 > u64::from(self.header.bucket_bytes).min(self.source.size()) {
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
