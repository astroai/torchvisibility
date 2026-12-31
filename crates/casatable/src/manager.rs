//! What a table needs from a storage manager, the part of casacore that decides how columns are written.

use std::fs::File;
use std::ops::Range;
use std::sync::Arc;

use bolide_base::changing::Changing;
use bolide_base::lock::Lock;
use bolide_base::steady::steady;
use bolide_base::system::FileExt;
use bolide_base::{Error, Result};
use bolide_gather::{Block, Encoding, Goal, Origin};

use crate::cells::{Rows, Section};
use crate::error::{argument, damaged, unsupported};
use crate::folder::Folder;
use crate::put::put;
use crate::record::DataType;
use crate::table::Table;
use crate::together;

/// Reads the columns of one storage manager. Columns are counted within it.
///
/// What it knows from its files is right for as long as nobody changes these. [`Table`](crate::Table) makes another one
/// after that. It does not keep the table, which it gets with each question, for those that also need other columns.
pub(crate) trait StorageManager: Send + Sync {
    /// So many rows have a place in its files. There can be more of them, which share what the last one has. Not every
    /// manager writes down how many there are.
    fn rows(&self) -> Option<u64>;

    /// The shape of the cell in a row, or nothing where nobody wrote one. Only columns of arrays are asked.
    fn shape(&self, table: &Table, column: usize, row: u64) -> Result<Option<Vec<usize>>>;

    /// Read a section of every cell into memory that has room for exactly that. All cells need the shape that the
    /// section is about. A scalar is a cell without axes. With another goal, it does that as far as it knows where the
    /// bytes are.
    fn read(&self, table: &Table, column: usize, rows: &Rows, section: &Section, goal: Goal) -> Result<()>;

    /// Write a section of every cell from memory, which has exactly that. All cells have to be there already, with the
    /// shape that the section is about. Somebody else has seen to it that nobody reads meanwhile.
    fn write(
        &self,
        _table: &Table,
        _column: usize,
        _rows: &Rows,
        _section: &Section,
        _values: &[u8],
        _threads: usize,
    ) -> Result<()> {
        Err(unsupported!(
            "its storage manager can only be read. A new column can take its place"
        ))
    }

    /// Get the files ready for these new rows at the end, and say which bytes make them count, and where these go in the
    /// main file. Nobody has a reason to look at anything that is written before that, so an error does no harm. New
    /// numbers are zero. `shapes` has the shape of the arrays in the new rows for each column, or nothing.
    ///
    /// If somebody was interrupted, the files can have more rows than the table. The new ones take their place.
    fn extend(&self, _table: &Table, _rows: Range<u64>, _shapes: &[Option<Vec<usize>>]) -> Result<Option<Edit>> {
        Err(unsupported!("its storage manager cannot have new rows"))
    }

    /// The same as [`read`](Self::read) for a manager whose rows depend on those before them, and which has to know about
    /// all of them at once.
    fn read_in_order(
        &self,
        _table: &Table,
        _column: usize,
        _rows: &Rows,
        _section: &Section,
        _out: &mut [u8],
        _threads: usize,
    ) -> Result<()> {
        unreachable!("only managers of this kind are asked")
    }

    /// The strings of every cell.
    fn strings(&self, table: &Table, column: usize, rows: &Rows) -> Result<Vec<Vec<String>>>;

    /// So many rows are written next to each other. Threads should not share them.
    fn rows_together(&self, table: &Table, column: usize) -> u64;
}

/// Bytes, and where they go in a file.
pub(crate) type Edit = (u64, Vec<u8>);

/// Where a storage manager has its files.
#[derive(Clone)]
pub(crate) struct Context {
    pub folder: Arc<dyn Folder>,
    pub number: u32,
    pub is_big: bool,
}

impl Context {
    pub fn file(&self, suffix: &str) -> String {
        format!("table.f{}{suffix}", self.number)
    }

    pub fn open(&self, suffix: &str) -> Result<Arc<dyn Origin>> {
        let name = self.file(suffix);
        match self.folder.open(&name) {
            // It may be in a file with all others.
            Err(Error::Missing(text)) => together::open(&*self.folder, &name)?.ok_or(Error::Missing(text)),
            file => file,
        }
    }

    /// All bytes of a file.
    pub fn read(&self, suffix: &str) -> Result<Vec<u8>> {
        steady(|| {
            let file = self.open(suffix)?;
            let bytes = file.read_range(0..file.size());
            // It may be longer by now.
            file.check()?;
            bytes
        })
    }

    /// Open a file to write into it.
    fn change(&self, name: &str) -> Result<Changing> {
        match self.folder.change(name) {
            Err(Error::Missing(_)) if self.folder.open(together::NAME).is_ok() => {
                Err(unsupported!("a table with all files in one can only be read"))
            }
            file => file,
        }
    }

    /// Write values into a file that is there.
    pub fn put(
        &self,
        suffix: &str,
        encoding: Encoding,
        blocks: Vec<Block>,
        values: &[u8],
        threads: usize,
    ) -> Result<()> {
        let name = self.file(suffix);
        let file = self.change(&name)?;
        let written = file.metadata().map_err(|error| damaged!("{error}"));
        let written = written.and_then(|about| put(&file, about.len(), encoding, blocks, values, threads));
        written.map_err(|error| error.at(name))
    }
}

impl Context {
    /// Write bytes that are ready, each from a place on.
    pub fn write(&self, suffix: &str, pieces: &[(u64, &[u8])]) -> Result<()> {
        let name = self.file(suffix);
        let file = self.change(&name)?;
        let write = |&(at, bytes): &(u64, &[u8])| file.write_all_at(bytes, at);
        pieces
            .iter()
            .try_for_each(write)
            .map_err(|error| damaged!("{name}: {error}"))
    }

    /// Let a file, which should have so many bytes, have more of them, which are zero.
    pub fn grow(&self, suffix: &str, from: u64, to: u64) -> Result<()> {
        let name = self.file(suffix);
        let file = self.change(&name)?;
        let failed = |error: std::io::Error| damaged!("{name}: {error}");
        let size = file.metadata().map_err(failed)?.len();
        if size < from {
            return Err(damaged!("{name}: it should have {from} bytes, and has {size}"));
        }
        // What somebody was interrupted with can be behind it.
        if size > from {
            file.set_len(from).map_err(failed)?;
        }
        file.set_len(to).map_err(failed)
    }

    /// A new file without anything.
    pub fn create(&self, suffix: &str) -> Result<()> {
        let path = self.folder.path().join(self.file(suffix));
        File::create(&path).map(drop).map_err(|error| Error::io(&path, &error))
    }

    /// Write a file anew that others may have open, and find it changed then.
    pub fn replace(&self, suffix: &str, bytes: &[u8]) -> Result<()> {
        let name = self.file(suffix);
        let file = self.change(&name)?;
        let written = file
            .write_all_at(bytes, 0)
            .and_then(|()| file.set_len(bytes.len() as u64));
        written.map_err(|error| damaged!("{name}: {error}"))
    }
}

/// How numbers are written in a table, whose bytes are in this order.
pub(crate) fn encoding(dtype: DataType, is_big: bool) -> Result<Encoding> {
    if dtype == DataType::Bool {
        return Ok(Encoding::Bits);
    }
    let dtype = dtype
        .dtype()
        .ok_or_else(|| unsupported!("tensors cannot have the type {dtype:?}"))?;
    let swapped = (is_big != cfg!(target_endian = "big") && dtype.unit() > 1).then_some(dtype.unit());
    Ok(Encoding::Plain {
        size: dtype.size(),
        swapped,
    })
}

pub(crate) fn other_shape(row: u64, found: &[usize], wanted: &[usize]) -> Error {
    argument!("the cell in row {row} has the shape {found:?}, and not {wanted:?}. Read rows of one shape at a time")
}

/// Something that is made when it is first needed. A failure is not kept, so that the next one who asks tries again.
pub(crate) struct Lazy<T>(Lock<Option<Arc<T>>>);

impl<T> Default for Lazy<T> {
    fn default() -> Self {
        Lazy(Lock::default())
    }
}

impl<T> Lazy<T> {
    pub fn get(&self, make: impl FnOnce() -> Result<T>) -> Result<Arc<T>> {
        let mut value = self.0.lock();
        if let Some(value) = &*value {
            return Ok(value.clone());
        }
        Ok(value.insert(Arc::new(make()?)).clone())
    }

    /// The next one who asks makes it again.
    pub fn forget(&self) {
        *self.0.lock() = None;
    }
}
