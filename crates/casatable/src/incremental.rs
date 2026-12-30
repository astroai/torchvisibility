//! IncrementalStMan: a value is only written where it differs from the one in the row before. Each bucket has the values
//! of all columns for some rows, and behind them, for every column, in which rows a new value starts.

use std::ops::Range;
use std::sync::Arc;

use bolide_base::Result;
use bolide_base::slow::is_slow;
use bolide_gather::{Goal, Origin, scatter};

use crate::aips::AipsIo;
use crate::arrays::ArrayFile;
use crate::cells::{Rows, Section, volume};
use crate::description::{ColumnDescription, Manager};
use crate::error::{damaged, unsupported};
use crate::manager::{Context, Lazy, StorageManager, encoding, other_shape};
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

        let index = source.read_range((HEADER + n * bucket_bytes).min(source.size())..source.size())?;
        let mut io = AipsIo::new(&index, context.is_big);
        let object = io.start("ISMIndex")?;
        let used = io.u32()? as usize;
        let mut first_rows = match object.version {
            1 => io.block(4, |io| Ok(io.u32()?.into()))?,
            _ => io.block(8, AipsIo::u64)?,
        };
        let mut buckets = io.block(4, |io| Ok(io.u32()?.into()))?;
        io.end(object)?;
        if first_rows.len() <= used || buckets.len() < used {
            return Err(damaged!(
                "the index of IncrementalStMan has {used} buckets, and names {}",
                buckets.len()
            ));
        }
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

impl StorageManager for Incremental {
    fn rows(&self) -> Option<u64> {
        Some(self.first_rows.last().copied().unwrap_or(0))
    }

    fn shape(&self, _table: &Table, column: usize, row: u64) -> Result<Option<Vec<usize>>> {
        if !self.is_indirect(column) {
            return Ok(self.columns[column].shape.clone());
        }
        match self.starts(column, &Rows::Range(row..row + 1))?[0] {
            0 => Ok(None),
            start => Ok(Some(self.arrays()?.shape(start)?.0)),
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
