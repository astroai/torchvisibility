//! IncrementalStMan: a value is only written where it differs from the one in the row before. Each bucket has the values
//! of all columns for some rows, and behind them, for every column, in which rows a new value starts.

use std::ops::Range;
use std::sync::Arc;

use bolide_base::Result;
use bolide_base::slow::is_slow;
use bolide_gather::{Block, Encoding, Goal, Origin, scatter};

use crate::aips::{AipsIo, Writer};
use crate::arrays::ArrayFile;
use crate::cells::{Rows, Section, volume};
use crate::description::{ColumnDescription, Manager};
use crate::error::{damaged, unsupported};
use crate::manager::{Context, Edit, Lazy, StorageManager, encoding, other_shape};
use crate::put::collect;
use crate::record::DataType;
use crate::table::Table;

const HEADER: u64 = 512;

pub(crate) struct Incremental {
    context: Context,
    source: Arc<dyn Origin>,
    columns: Vec<Arc<ColumnDescription>>,
    bucket_bytes: u64,
    /// The first row in each bucket, and the first one behind the last bucket.
    first_rows: Vec<u64>,
    buckets: Vec<u64>,
    /// Where the last of these rows is in the file, and in how many bytes.
    end: (u64, usize),
    /// Whether all columns share the file with arrays.
    is_shared: bool,
    arrays: Lazy<ArrayFile>,
}

/// The values of one column in one bucket.
struct Bucket {
    bytes: Vec<u8>,
    first_row: u64,
    /// The rows in which a new value starts, counted from the first row, and where it is.
    starts: Vec<(u64, usize)>,
}

impl Incremental {
    pub fn open(context: Context, manager: &Manager, columns: &[Arc<ColumnDescription>]) -> Result<Incremental> {
        let mut notes = AipsIo::new(&manager.notes, true);
        let object = notes.start("ISM")?;
        let notes_version = object.version;
        notes.string()?;
        notes.end(object)?;

        let source = context.open("")?;
        let header = source.read_range(0..HEADER.min(source.size()))?;
        let mut io = AipsIo::new(&header, context.is_big);
        let object = io.start("IncrementalStMan")?;
        let version = object.version;
        if version > 4 && io.bool()? != context.is_big {
            return Err(damaged!("IncrementalStMan has another order of bytes than the table"));
        }
        let bucket_bytes = u64::from(io.u32()?);
        let n = u64::from(io.u32()?);
        io.u32()?; // the size of the cache
        io.u32()?; // a number for the next column
        if version > 1 {
            io.u32()?; // unused buckets, and the first of them
            io.i32()?;
        }
        io.end(object)?;

        let index_start = (HEADER + n * bucket_bytes).min(source.size());
        let index = source.read_range(index_start..source.size())?;
        let mut io = AipsIo::new(&index, context.is_big);
        let object = io.start("ISMIndex")?;
        let used = io.u32()? as usize;
        let mut first_rows = match object.version {
            1 => io.block(4, |io| Ok(io.u32()?.into()))?,
            _ => io.block(8, AipsIo::u64)?,
        };
        let (behind, row_bytes) = (io.at(), if object.version == 1 { 4 } else { 8 });
        let mut buckets = io.block(4, |io| Ok(io.u32()?.into()))?;
        io.end(object)?;
        if first_rows.len() <= used || buckets.len() < used {
            return Err(damaged!(
                "the index of IncrementalStMan has {used} buckets, and names {}",
                buckets.len()
            ));
        }
        let end = index_start + (behind - (first_rows.len() - used) * row_bytes) as u64;
        first_rows.truncate(used + 1);
        buckets.truncate(used);
        if !first_rows.is_sorted() || buckets.iter().any(|&bucket| bucket >= n) {
            return Err(damaged!("the index of IncrementalStMan contradicts itself"));
        }
        // For a while, casacore wrote the version to the wrong place.
        let is_shared = notes_version >= 3 || version == 3;
        let (columns, arrays) = (columns.to_vec(), Lazy::default());
        Ok(Incremental {
            context,
            source,
            columns,
            bucket_bytes,
            first_rows,
            buckets,
            end: (end, row_bytes),
            is_shared,
            arrays,
        })
    }

    /// Whether the bucket has where an array is, and not the array.
    fn is_indirect(&self, column: usize) -> bool {
        self.columns[column].is_array && !self.columns[column].is_direct
    }

    fn arrays(&self) -> Result<Arc<ArrayFile>> {
        if !self.is_shared {
            return Err(unsupported!(
                "IncrementalStMan has a file for each column, as before 2000"
            ));
        }
        self.arrays.get(|| ArrayFile::open(&self.context, "i"))
    }

    fn bucket(&self, column: usize, row: u64) -> Result<Bucket> {
        let i = self.first_rows.partition_point(|&first| first <= row);
        let number = i.checked_sub(1).and_then(|i| self.buckets.get(i));
        let number = *number.ok_or_else(|| damaged!("no bucket has row {row}"))?;
        let start = HEADER + number * self.bucket_bytes;
        // The index has checked that the file has this bucket.
        let mut bytes = vec![0; self.bucket_bytes as usize];
        self.source.read_at(&mut bytes, start)?;
        let mut io = AipsIo::new(&bytes, self.context.is_big);
        let place = io.u32()?;
        let is_long = place >> 28 != 0;
        io.take(((place & 0x0fff_ffff) as usize).saturating_sub(4))?;
        for before in 0..=column {
            let n = io.u32()? as usize;
            let row_bytes = if is_long { 8 } else { 4 };
            if before < column {
                io.take(n.saturating_mul(row_bytes + 4))?;
                continue;
            }
            let rows = io.list(n, row_bytes, |io| if is_long { io.u64() } else { Ok(io.u32()?.into()) })?;
            let places = io.list(n, 4, |io| Ok(io.u32()? as usize + 4))?;
            if rows.first() != Some(&0) || !rows.is_sorted() {
                return Err(damaged!("a bucket of IncrementalStMan has no value for its first row"));
            }
            let starts = rows.into_iter().zip(places).collect();
            return Ok(Bucket {
                bytes,
                first_row: self.first_rows[i - 1],
                starts,
            });
        }
        unreachable!("the loop ends with the column")
    }

    /// If reading is slow, ask the system for all buckets that these rows need.
    fn ask(&self, rows: &Rows) {
        if !is_slow() {
            return;
        }
        let mut asked = 0;
        for (row, n) in rows.runs() {
            let place = |row: u64| self.first_rows.partition_point(|&first| first <= row);
            let buckets = place(row).max(asked + 1)..=place(row + n as u64 - 1).min(self.buckets.len());
            for i in buckets {
                let start = HEADER + self.buckets[i - 1] * self.bucket_bytes;
                self.source.prepare(start..start + self.bucket_bytes);
                asked = i;
            }
        }
    }

    /// Call `each` with every value that some rows share: the bucket, where the value is, and which of the rows have it.
    fn values(
        &self,
        column: usize,
        rows: &Rows,
        mut each: impl FnMut(&[u8], usize, Range<usize>) -> Result<()>,
    ) -> Result<()> {
        let mut open: Option<(Range<u64>, Bucket)> = None;
        let (mut done, mut is_asked) = (0, false);
        for (mut row, mut n) in rows.runs() {
            while n > 0 {
                if open.as_ref().is_none_or(|(rows, _)| !rows.contains(&row)) {
                    if open.is_some() && !std::mem::replace(&mut is_asked, true) {
                        self.ask(rows);
                    }
                    let bucket = self.bucket(column, row)?;
                    let i = self.first_rows.partition_point(|&first| first <= row);
                    // The last bucket can have fewer rows in its index than the table has.
                    let end = if i == self.buckets.len() {
                        u64::MAX
                    } else {
                        self.first_rows[i]
                    };
                    open = Some((bucket.first_row..end, bucket));
                }
                let (bucket_rows, bucket) = open.as_ref().expect("it was just opened");
                let i = bucket
                    .starts
                    .partition_point(|&(start, _)| bucket.first_row + start <= row)
                    - 1;
                let end = bucket
                    .starts
                    .get(i + 1)
                    .map_or(bucket_rows.end, |&(start, _)| bucket.first_row + start);
                let count = n.min(usize::try_from(end - row).unwrap_or(usize::MAX));
                each(&bucket.bytes, bucket.starts[i].1, done..done + count)?;
                (row, n, done) = (row + count as u64, n - count, done + count);
            }
        }
        Ok(())
    }

    /// Where the arrays of these rows start in the other file.
    fn starts(&self, column: usize, rows: &Rows) -> Result<Vec<u64>> {
        let mut starts = vec![0; rows.len()];
        self.values(column, rows, |bytes, place, rows| {
            let start = AipsIo::new(bytes.get(place..).unwrap_or_default(), self.context.is_big).u64()?;
            starts[rows].fill(start);
            Ok(())
        })?;
        Ok(starts)
    }
}

/// Rows in which new values of a column start, each with the bytes that the value has in a bucket.
type Runs = Vec<(u64, Vec<u8>)>;

/// To write into this format is to make all buckets anew, because a value belongs to all rows up to the next one, and
/// takes room only once.
impl Incremental {
    /// So many bytes has a value of this column in a bucket, unless it is a string.
    fn value_bytes(&self, column: usize) -> Result<usize> {
        if self.is_indirect(column) {
            return Ok(8);
        }
        let about = &self.columns[column];
        let n = volume(about.shape.as_deref().filter(|_| about.is_array).unwrap_or_default())?;
        Ok(match encoding(about.dtype, self.context.is_big)? {
            Encoding::Bits => n.div_ceil(8),
            Encoding::Plain { size, .. } => n * size,
        })
    }

    /// All values of a column as they are in the file.
    fn runs(&self, column: usize) -> Result<Runs> {
        let is_text = self.columns[column].dtype == DataType::String && !self.is_indirect(column);
        let mut runs = Runs::new();
        for (i, &first_row) in self.first_rows[..self.buckets.len()].iter().enumerate() {
            if self.first_rows[i + 1] == first_row {
                continue;
            }
            let bucket = self.bucket(column, first_row)?;
            for (row, place) in bucket.starts {
                let mut io = AipsIo::new(bucket.bytes.get(place..).unwrap_or_default(), self.context.is_big);
                let length = if is_text {
                    io.clone().u32()? as usize
                } else {
                    self.value_bytes(column)?
                };
                let value = io.take(length)?;
                if runs.last().is_none_or(|(_, last)| last != value) {
                    runs.push((first_row + row, value.to_vec()));
                }
            }
        }
        Ok(runs)
    }

    /// The runs of a column in which every row has so many bytes.
    fn runs_of(cells: &[u8], bytes: usize) -> Runs {
        let mut runs = Runs::new();
        for (row, value) in cells.chunks(bytes).enumerate() {
            if runs.last().is_none_or(|(_, last)| last != value) {
                runs.push((row as u64, value.to_vec()));
            }
        }
        runs
    }

    /// The whole file with these runs for each column.
    fn with_runs(&self, columns: &[Runs], rows: u64) -> Result<Vec<u8>> {
        let is_big = self.context.is_big;
        let u32_of = |number: u64| {
            if is_big {
                (number as u32).to_be_bytes()
            } else {
                (number as u32).to_le_bytes()
            }
        };
        if rows > i32::MAX as u64 {
            return Err(unsupported!("a table with more than 2147483647 rows"));
        }
        // Everything that starts, in the order of the rows.
        let mut events: Vec<(u64, usize, &[u8])> = Vec::new();
        for (column, runs) in columns.iter().enumerate() {
            events.extend(runs.iter().map(|(row, value)| (*row, column, value.as_slice())));
        }
        events.sort_by_key(|&(row, column, _)| (row, column));
        // What each column has in the bucket at hand, and what comes first in the next one.
        let mut now: Vec<&[u8]> = vec![&[]; columns.len()];
        let mut bucket: Vec<Vec<(u64, &[u8])>> = vec![Vec::new(); columns.len()];
        let room = self.bucket_bytes as usize;
        let cost = |value: &[u8]| value.len() + 8;
        let empty = 4 + 4 * columns.len();
        let (mut used, mut first_row) = (empty, 0);
        let (mut made, mut first_rows) = (Vec::new(), Vec::new());
        let mut close = |bucket: &mut Vec<Vec<(u64, &[u8])>>, first_row: u64| {
            let (mut data, mut index) = (Vec::new(), Vec::new());
            for runs in bucket.iter_mut() {
                index.extend(u32_of(runs.len() as u64));
                index.extend(runs.iter().flat_map(|(row, _)| u32_of(row - first_row)));
                for (_, value) in runs.drain(..) {
                    index.extend(u32_of(data.len() as u64));
                    data.extend_from_slice(value);
                }
            }
            let start = made.len();
            made.extend(u32_of(data.len() as u64 + 4));
            made.extend(data);
            made.extend(index);
            made.resize(start + room, 0);
            first_rows.push(first_row);
        };
        for same in events.chunk_by(|a, b| a.0 == b.0) {
            let row = same[0].0;
            let more: usize = same.iter().map(|(.., value)| cost(value)).sum();
            if used + more > room && row > first_row {
                close(&mut bucket, first_row);
                (used, first_row) = (empty, row);
            }
            for &(_, column, value) in same {
                now[column] = value;
            }
            if used == empty {
                // Every column has a value for the first row of a bucket.
                for (runs, value) in bucket.iter_mut().zip(&now) {
                    runs.push((row, value));
                    used += cost(value);
                }
            } else {
                for &(_, column, value) in same {
                    bucket[column].push((row, value));
                    used += cost(value);
                }
            }
            if used > room {
                return Err(unsupported!(
                    "the values of one row do not fit into a bucket of {room} bytes"
                ));
            }
        }
        if rows > 0 {
            close(&mut bucket, first_row);
        }
        let buckets = first_rows.len();
        let mut io = Writer::new(is_big);
        io.start("ISMIndex", 1).count(buckets);
        first_rows.push(rows);
        io.block(first_rows.iter().map(|&row| row as u32))
            .block(0..buckets as u32)
            .end();
        made.extend(io.finish());

        // The header stays, except for the number of buckets, and for those that nobody uses.
        let mut header = self.source.read_range(0..HEADER)?;
        let mut io = AipsIo::new(&header, is_big);
        let version = io.start("IncrementalStMan")?.version;
        let start = io.at() + if version > 4 { 1 } else { 0 };
        header[start + 4..start + 8].copy_from_slice(&u32_of(buckets as u64));
        if version > 1 {
            header[start + 16..start + 20].copy_from_slice(&u32_of(0));
            header[start + 20..start + 24].copy_from_slice(&[0xff; 4]);
        }
        Ok([header, made].concat())
    }

    /// What a cell has before somebody writes it, as it is in a bucket.
    fn zero(&self, column: usize) -> Result<Vec<u8>> {
        let about = &self.columns[column];
        if about.dtype != DataType::String || self.is_indirect(column) {
            return Ok(vec![0; self.value_bytes(column)?]);
        }
        // The length of everything, with its own four bytes. Several strings also have a length each.
        let n = match volume(about.shape.as_deref().filter(|_| about.is_array).unwrap_or_default())? {
            1 => 0,
            n => n,
        };
        let mut value = self.word(4 * (n as u64 + 1), 4);
        value.resize(4 * (n + 1), 0);
        Ok(value)
    }

    /// The lowest bytes of a number, as they are in the file.
    fn word(&self, number: u64, bytes: usize) -> Vec<u8> {
        if self.context.is_big {
            number.to_be_bytes()[8 - bytes..].to_vec()
        } else {
            number.to_le_bytes()[..bytes].to_vec()
        }
    }
}

impl StorageManager for Incremental {
    fn write(
        &self,
        table: &Table,
        column: usize,
        rows: &Rows,
        section: &Section,
        values: &[u8],
        _threads: usize,
    ) -> Result<()> {
        let about = &self.columns[column];
        let encoding = encoding(about.dtype, self.context.is_big)?;
        let (all, bytes) = (Rows::Range(0..table.rows()), self.value_bytes(column)?);
        let whole = Section::all(&section.shape);
        // The whole cells of these rows, with their new values.
        let cell = whole.len() * encoding.size();
        let mut cells = vec![0; rows.len() * cell];
        if section.len() < whole.len() {
            self.read(table, column, rows, &whole, Goal::Read(&mut cells))?;
        } else if about.is_array {
            // This finds out whether they have this shape.
            self.read(table, column, &rows.part(0..1), &whole, Goal::Read(&mut cells[..cell]))?;
        }
        let as_they_are = Encoding::Plain {
            size: encoding.size(),
            swapped: None,
        };
        let block = section.block(0, 0, 0, rows.len());
        collect(values, &block, as_they_are, 0, &mut cells);
        // The same as the file has them.
        let cell_bytes = if encoding == Encoding::Bits {
            whole.len().div_ceil(8)
        } else {
            cell
        };
        let mut encoded = vec![0; rows.len() * cell_bytes];
        for (cell, encoded) in cells.chunks(cell).zip(encoded.chunks_mut(cell_bytes)) {
            collect(cell, &Block::run(0, 0, 0, whole.len()), encoding, 0, encoded);
        }
        let mut column_cells = vec![0; table.rows() as usize * bytes];
        let runs = self.runs(column)?;
        for (i, (row, value)) in runs.iter().enumerate() {
            let end = runs.get(i + 1).map_or(table.rows(), |next| next.0.min(table.rows()));
            if *row < end {
                let these = &mut column_cells[*row as usize * bytes..end as usize * bytes];
                bolide_gather::repeat(value, bytes, (end - row) as usize, these);
            }
        }
        if self.is_indirect(column) {
            // Rows with the same array share it.
            let mut different: Vec<&[u8]> = encoded.chunks(cell_bytes).collect();
            different.dedup();
            let starts = self.arrays()?.append(&self.context, "i", &section.shape, &different)?;
            let mut i = 0;
            for (at, cell) in encoded.chunks(cell_bytes).enumerate() {
                if cell != different[i] {
                    i += 1;
                }
                let start = if self.context.is_big {
                    starts[i].to_be_bytes()
                } else {
                    starts[i].to_le_bytes()
                };
                column_cells[rows.get(at) as usize * 8..][..8].copy_from_slice(&start);
            }
        } else {
            for (at, cell) in encoded.chunks(cell_bytes).enumerate() {
                column_cells[rows.get(at) as usize * bytes..][..bytes].copy_from_slice(cell);
            }
        }
        let runs = |other| match other == column {
            true => Ok(Self::runs_of(&column_cells, bytes)),
            false => self.runs(other),
        };
        let runs = (0..self.columns.len()).map(runs).collect::<Result<Vec<_>>>()?;
        self.context.replace("", &self.with_runs(&runs, all.len() as u64)?)
    }

    /// New rows have the values of the last one, because a value belongs to all rows up to the next one. That also is what
    /// casacore does.
    fn extend(&self, table: &Table, rows: Range<u64>, shapes: &[Option<Vec<usize>>]) -> Result<Option<Edit>> {
        // Only arrays of another shape need a new value.
        let mut starts = vec![None; self.columns.len()];
        for (column, shape) in shapes.iter().enumerate() {
            let about = &self.columns[column];
            let Some(shape) = shape
                .as_ref()
                .filter(|_| about.dtype != DataType::String && self.is_indirect(column))
            else {
                continue;
            };
            if rows.start > 0 && self.shape(table, column, rows.start - 1)?.as_ref() == Some(shape) {
                continue;
            }
            let n = volume(shape)?;
            let array = vec![
                0;
                match encoding(about.dtype, self.context.is_big)? {
                    Encoding::Bits => n.div_ceil(8),
                    Encoding::Plain { size, .. } => n * size,
                }
            ];
            starts[column] = Some(self.arrays()?.append(&self.context, "i", shape, &[&array])?[0]);
        }
        if rows.start > 0 && starts.iter().all(Option::is_none) {
            let (at, bytes) = self.end;
            return Ok(Some((at, self.word(rows.end, bytes))));
        }
        let mut columns = Vec::new();
        for (column, start) in starts.into_iter().enumerate() {
            let mut runs = match rows.start {
                0 => vec![(0, self.zero(column)?)],
                _ => self.runs(column)?,
            };
            if let Some(start) = start {
                runs.retain(|run| run.0 < rows.start);
                runs.push((rows.start, self.word(start, 8)));
            }
            columns.push(runs);
        }
        Ok(Some((0, self.with_runs(&columns, rows.end)?)))
    }

    fn rows(&self) -> Option<u64> {
        Some(self.first_rows.last().copied().unwrap_or(0))
    }

    fn shape(&self, _table: &Table, column: usize, row: u64) -> Result<Option<Vec<usize>>> {
        if !self.is_indirect(column) {
            return Ok(self.columns[column].shape.clone());
        }
        match self.starts(column, &Rows::Range(row..row + 1))?[0] {
            0 => Ok(None),
            start => Ok(Some(self.arrays()?.shape(start, self.columns[column].dtype)?)),
        }
    }

    fn read(&self, _table: &Table, column: usize, rows: &Rows, section: &Section, goal: Goal) -> Result<()> {
        let Some(out) = goal.memory() else {
            self.ask(rows);
            return Ok(());
        };
        let encoding = encoding(self.columns[column].dtype, self.context.is_big)?;
        let bytes = section.len() * encoding.size();
        // Rows with the same value get copies of the first one.
        let repeat = |out: &mut [u8], rows: Range<usize>| {
            let (first, others) = out[rows.start * bytes..rows.end * bytes].split_at_mut(bytes);
            if !others.is_empty() {
                bolide_gather::repeat(first, bytes, rows.len() - 1, others);
            }
        };
        if self.is_indirect(column) {
            let starts = self.starts(column, rows)?;
            if let Some(i) = starts.iter().position(|&start| start == 0) {
                return Err(damaged!("row {} has no value", rows.get(i)));
            }
            let arrays = self.arrays()?;
            let mut first = 0;
            for same in starts.chunk_by(|a, b| a == b) {
                let part = first..first + same.len();
                let out_of_first = &mut out[first * bytes..(first + 1) * bytes];
                arrays.read(|_| rows.get(part.start), &same[..1], encoding, section, out_of_first)?;
                repeat(out, part.clone());
                first = part.end;
            }
            return Ok(());
        }
        if self.columns[column].is_array {
            let fixed = self.columns[column].shape.as_deref().unwrap_or_default();
            if *fixed != section.shape {
                return Err(other_shape(rows.get(0), fixed, &section.shape));
            }
        }
        self.values(column, rows, |bucket, place, rows| {
            let block = section.block(place as u64, 0, rows.start * section.len(), 1);
            scatter(bucket, 0, &block, encoding, out)?;
            repeat(out, rows);
            Ok(())
        })
    }

    fn strings(&self, _table: &Table, column: usize, rows: &Rows) -> Result<Vec<Vec<String>>> {
        if self.is_indirect(column) {
            let arrays = self.arrays()?;
            let strings = |(i, start)| match start {
                0 => Err(damaged!("row {} has no value", rows.get(i))),
                start => arrays.strings(start),
            };
            return self
                .starts(column, rows)?
                .into_iter()
                .enumerate()
                .map(strings)
                .collect();
        }
        let shape = self.columns[column]
            .shape
            .as_deref()
            .filter(|_| self.columns[column].is_array);
        let n = volume(shape.unwrap_or_default())?;
        let mut all = Vec::new();
        self.values(column, rows, |bytes, place, rows| {
            let mut io = AipsIo::new(bytes.get(place..).unwrap_or_default(), self.context.is_big);
            // The length of everything, with its own four bytes. Several strings have their own lengths as well.
            let length = (io.u32()? as usize)
                .checked_sub(4)
                .ok_or_else(|| damaged!("a string has no length"))?;
            let strings = match n {
                1 => vec![String::from_utf8_lossy(io.take(length)?).into_owned()],
                _ => io.list(n, 4, AipsIo::string)?,
            };
            all.extend(rows.map(|_| strings.clone()));
            Ok(())
        })?;
        Ok(all)
    }

    fn rows_together(&self, _table: &Table, _column: usize) -> u64 {
        self.first_rows.get(1).copied().unwrap_or(1).max(1)
    }
}
