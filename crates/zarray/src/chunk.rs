//! Where the bytes of a chunk are: in a file of their own, or in a file with many chunks, which Zarr calls a shard.
//!
//! A shard has a table with the place of each chunk, at its start or at its end.

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use bolide_base::lock::Lock;
use bolide_base::recent::Recent;
use bolide_base::{Error, Result, Source, Version};
use gather::Disk;
use serde_json::Value;

use crate::array::list;
use crate::codec::{Codec, Codecs};
use crate::error::{damaged, unsupported};

/// One read keeps at most so many shards open.
const MOST_OPEN: usize = 64;

/// How the shards of an array look.
pub struct Shards {
    /// So many chunks does a shard have along each axis.
    counts: Vec<usize>,
    /// So many shards does the array have along each axis.
    grid: Vec<usize>,
    /// What has happened to the table before it was written.
    codecs: Codecs,
    starts_with_table: bool,
    /// The tables that somebody has read, by the numbers of their shards.
    tables: Recent<usize, Arc<Table>>,
}

/// The first byte and the size of every chunk in a shard.
pub struct Table {
    chunks: Vec<[u64; 2]>,
    /// Of the file that it comes from.
    version: Version,
}

/// The shards that one read has opened.
#[derive(Default)]
pub struct Opened(Lock<HashMap<usize, Option<Arc<Shard>>>>);

pub struct Shard {
    file: Arc<Disk>,
    table: Arc<Table>,
}

/// The bytes of one chunk.
pub struct Chunk {
    file: Arc<Disk>,
    range: Range<u64>,
    /// Whether the place comes from a table.
    is_part: bool,
}

/// The bytes that a table has for each chunk.
const PLACE: usize = 16;
/// What it has for chunks that nobody wrote.
const NOBODY: [u64; 2] = [u64::MAX; 2];

impl std::fmt::Debug for Shards {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?} chunks each", self.counts)
    }
}

impl Shards {
    /// From what the array says about them. It has this shape, and shards of the shape `whole` with chunks of the shape
    /// `chunk`.
    pub fn new(about: &Value, shape: &[usize], whole: &[usize], chunk: &[usize]) -> Result<Shards> {
        let is_whole = |(&whole, &chunk): (&usize, &usize)| chunk > 0 && whole > 0 && whole.is_multiple_of(chunk);
        if whole.len() != shape.len() || chunk.len() != shape.len() || !whole.iter().zip(chunk).all(is_whole) {
            return Err(damaged!("chunks of {chunk:?} do not fill shards of {whole:?}"));
        }
        let counts: Vec<_> = whole.iter().zip(chunk).map(|(whole, chunk)| whole / chunk).collect();
        let bytes = counts.iter().try_fold(PLACE, |all, &count| all.checked_mul(count));
        if bytes.is_none_or(|bytes| bytes > isize::MAX as usize) {
            return Err(damaged!("no shard has {counts:?} chunks"));
        }
        let codecs = Codecs::version_3(list(about.get("index_codecs")), 1)?;
        if codecs.codec != Codec::Nothing {
            return Err(unsupported!("the tables of shards are compressed"));
        }
        let starts_with_table = match about.get("index_location").and_then(Value::as_str) {
            Some("start") => true,
            Some("end") | None => false,
            Some(other) => return Err(unsupported!("the tables of shards are at the {other}")),
        };
        Ok(Shards {
            counts,
            grid: shape.iter().zip(whole).map(|(n, whole)| n.div_ceil(*whole)).collect(),
            codecs,
            starts_with_table,
            tables: Recent::default(),
        })
    }

    /// Where on each axis the shard is that has a chunk, and which of its chunks that is. `place` is that of the chunk.
    pub fn split(&self, place: &[usize]) -> (Vec<usize>, usize) {
        let inside = place.iter().zip(&self.counts).map(|(place, count)| place % count);
        let shard = place.iter().zip(&self.counts).map(|(place, count)| place / count);
        (shard.collect(), number(inside, &self.counts))
    }

    /// The number of a shard among all of them.
    pub fn number(&self, shard: &[usize]) -> usize {
        number(shard.iter().copied(), &self.grid)
    }

    /// Open the shard with this number, if there is such a file.
    pub fn open(&self, number: usize, path: &Path) -> Result<Option<Shard>> {
        let Some(file) = open(path)? else { return Ok(None) };
        let explain = |error: Error| error.at(path.display());
        let known = self
            .tables
            .get(number)
            .filter(|table| table.version == file.file().opened());
        let table = match known {
            Some(table) => table,
            None => {
                let table = Arc::new(self.read(&file).map_err(explain)?);
                if file.file().is_settled() {
                    self.tables
                        .keep(number, table.clone(), size_of_val(&*table.chunks), true);
                }
                table
            }
        };
        Ok(Some(Shard { file, table }))
    }

    fn read(&self, file: &Disk) -> Result<Table> {
        let count: usize = self.counts.iter().product();
        let size = self.codecs.stored(PLACE * count) as u64;
        // The table has to fit before there is any memory for it.
        let Some(start) = file.size().checked_sub(size) else {
            return Err(damaged!("a file with {count} chunks has only {} bytes", file.size()));
        };
        let start = if self.starts_with_table { 0 } else { start };
        let bytes = file.read_range(start..start + size)?;
        let number = |bytes| match self.codecs.is_swapped {
            true => u64::from_ne_bytes(bytes).swap_bytes(),
            false => u64::from_ne_bytes(bytes),
        };
        let numbers = self.codecs.checked(&bytes)?.as_chunks().0.iter().copied().map(number);
        let numbers: Vec<_> = numbers.collect();
        Ok(Table {
            chunks: numbers.as_chunks().0.to_vec(),
            version: file.file().opened(),
        })
    }
}

impl Opened {
    /// The shard with this number. `open` opens it, if this has not happened yet.
    pub fn shard(&self, number: usize, open: impl FnOnce() -> Result<Option<Shard>>) -> Result<Option<Arc<Shard>>> {
        if let Some(shard) = self.0.lock().get(&number) {
            return Ok(shard.clone());
        }
        // Two threads can do this at the same time. That is better than to let all others wait.
        let shard = open()?.map(Arc::new);
        let mut shards = self.0.lock();
        if shards.len() >= MOST_OPEN {
            shards.clear();
        }
        shards.insert(number, shard.clone());
        Ok(shard)
    }

    pub fn forget(&self, number: usize) {
        self.0.lock().remove(&number);
    }
}

impl Shard {
    pub fn chunk(&self, number: usize) -> Result<Option<Chunk>> {
        let place @ [start, size] = self.table.chunks[number];
        if place == NOBODY {
            return Ok(None);
        }
        let range = start
            .checked_add(size)
            .filter(|&end| end <= self.file.size())
            .map(|end| start..end);
        let range = range.ok_or_else(|| {
            let path = self.file.file().path().display();
            damaged!("{path}: {size} bytes from byte {start} on are not in this file")
        })?;
        Ok(Some(Chunk {
            file: self.file.clone(),
            range,
            is_part: true,
        }))
    }
}

impl Chunk {
    /// The chunk that has a file of its own, if somebody wrote it.
    pub fn open(path: &Path) -> Result<Option<Chunk>> {
        let chunk = |file: Arc<Disk>| Chunk {
            range: 0..file.size(),
            file,
            is_part: false,
        };
        Ok(open(path)?.map(chunk))
    }

    pub fn disk(&self) -> &Arc<Disk> {
        &self.file
    }

    pub fn size(&self) -> u64 {
        self.range.end - self.range.start
    }

    /// The place of these bytes in the file.
    pub fn place(&self, range: &Range<u64>) -> Range<u64> {
        self.range.start + range.start..self.range.start + range.end
    }

    pub fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        self.file.read_at(out, self.range.start + at)
    }

    pub fn prepare(&self, range: Range<u64>) {
        self.file.prepare(self.place(&range));
    }

    /// Whether what was read of it belongs together. What is read at once always does.
    pub fn is_same(&self, is_whole: bool) -> bool {
        is_whole && !self.is_part || self.file.file().is_unchanged()
    }
}

/// The number of a place in a grid with so many places along each axis.
fn number(place: impl Iterator<Item = usize>, counts: &[usize]) -> usize {
    place
        .zip(counts)
        .fold(0, |number, (place, count)| number * count + place)
}

fn open(path: &Path) -> Result<Option<Arc<Disk>>> {
    match Disk::open(path) {
        Ok(file) => Ok(Some(Arc::new(file))),
        Err(Error::Missing(_)) => Ok(None),
        Err(error) => Err(error),
    }
}
