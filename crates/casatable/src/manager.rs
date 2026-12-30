//! What a table needs from a storage manager, the part of casacore that decides how columns are written.

use std::sync::Arc;

use bolide_base::lock::Lock;
use bolide_base::{Error, Result};
use bolide_gather::{Encoding, Goal, Origin};

use crate::cells::{Rows, Section};
use crate::error::{argument, unsupported};
use crate::folder::Folder;
use crate::record::DataType;
use crate::table::Table;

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

    /// The strings of every cell.
    fn strings(&self, table: &Table, column: usize, rows: &Rows) -> Result<Vec<Vec<String>>>;

    /// So many rows are written next to each other. Threads should not share them.
    fn rows_together(&self, table: &Table, column: usize) -> u64;
}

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
        self.folder.open(&self.file(suffix))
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
