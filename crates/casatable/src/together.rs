//! MultiFile: the files of all storage managers of a table in one, `table.mf`, cut into blocks of the same size. The
//! blocks of one file can be anywhere, so that all of them can grow.

use std::sync::Arc;

use bolide_base::{Error, Result, Source};
use bolide_gather::Origin;

use crate::aips::AipsIo;
use crate::error::{damaged, unsupported};
use crate::folder::Folder;

/// The name of the one file.
pub(crate) const NAME: &str = "table.mf";
/// The header ends here, or goes on with what depends on the version.
const FIRST: u64 = 24;
const SECOND: u64 = 64;

/// One of the files in it.
struct Inside {
    all: Arc<dyn Origin>,
    size: u64,
    /// How long a block is, and which ones the file has.
    block: u64,
    blocks: Vec<u64>,
}

impl Source for Inside {
    fn size(&self) -> u64 {
        self.size
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        if self.size.checked_sub(at).is_none_or(|left| left < out.len() as u64) {
            return Err(damaged!("a file ends at byte {}, before what is needed", self.size));
        }
        let (mut at, mut left) = (at, out);
        while !left.is_empty() {
            let inside = at % self.block;
            let n = usize::try_from(self.block - inside)
                .unwrap_or(usize::MAX)
                .min(left.len());
            let (part, rest) = left.split_at_mut(n);
            // Nobody has a file in which this would be too large for 64 bits.
            let start = self.blocks[(at / self.block) as usize].saturating_mul(self.block);
            self.all.read_at(part, start.saturating_add(inside))?;
            (at, left) = (at + n as u64, rest);
        }
        Ok(())
    }

    fn is_far(&self) -> bool {
        self.all.is_far()
    }
}

impl Origin for Inside {
    fn check(&self) -> Result<()> {
        self.all.check()
    }
}

/// Open the file with this name in the one file of a folder, if both are there.
pub(crate) fn open(folder: &dyn Folder, name: &str) -> Result<Option<Arc<dyn Origin>>> {
    match folder.open(NAME) {
        Err(Error::Missing(_)) => Ok(None),
        all => find(folder, all?, name).map_err(|error| error.at(NAME)),
    }
}

fn find(folder: &dyn Folder, all: Arc<dyn Origin>, name: &str) -> Result<Option<Arc<dyn Origin>>> {
    let long =
        |bytes: &[u8], at: usize| u64::from_be_bytes(bytes[at..][..8].try_into().expect("these are eight bytes"));
    let mut header = all.read_range(0..FIRST)?;
    let is_first_version = long(&header, 0) != 0;
    let (length, block);
    if is_first_version {
        (length, block) = (long(&header, 0), long(&header, 8));
    } else {
        header = all.read_range(0..SECOND)?;
        let version = u32::from_be_bytes(header[24..28].try_into().expect("these are four bytes"));
        if version != 2 {
            return Err(unsupported!("it has the version {version}"));
        }
        (length, block) = (long(&header, 32), long(&header, 40));
    }
    let start = if is_first_version { FIRST } else { SECOND };
    if block <= SECOND || length < start {
        return Err(damaged!("it has blocks of {block} bytes and a header of {length}"));
    }
    // What does not fit into the first block is elsewhere.
    let mut next = long(&header, 8);
    let mut header = all.read_range(start..length.min(block))?;
    if length > block && is_first_version {
        let more = folder.open(&format!("{NAME}_hdrext"))?;
        header.extend(more.read_range(0..length - block)?);
    }
    let mut left = if is_first_version {
        0
    } else {
        length.saturating_sub(block)
    };
    while left > 0 {
        let at = next.saturating_mul(block);
        let n = left.min(block - 8);
        let bytes = all.read_range(at..at.saturating_add(8 + n))?;
        next = long(&bytes, 0);
        header.extend(&bytes[8..]);
        left -= n;
    }

    let mut io = AipsIo::new(&header, true);
    let object = io.start("MultiFile")?;
    let mut files = Vec::new();
    if is_first_version {
        io.i64()?; // the number of blocks
    }
    let infos = io.start("Block")?;
    for _ in 0..io.u32()? {
        let name = io.string()?;
        let blocks = if is_first_version {
            io.block(8, AipsIo::i64)?
        } else {
            Vec::new()
        };
        let size = io.i64()?;
        if !is_first_version && io.bool()? {
            return Err(unsupported!("{name} has files in it again"));
        }
        files.push((name, size, blocks));
    }
    io.end(infos)?;
    if !is_first_version {
        io.end(object)?;
        for (_, _, blocks) in &mut files {
            let n = usize::try_from(io.i64()?).map_err(|_| damaged!("a file has no number of blocks"))?;
            *blocks = io.list(n, 8, AipsIo::i64)?;
        }
    }
    let Some((_, size, packed)) = files.into_iter().find(|file| file.0 == name) else {
        return Ok(None);
    };
    let size = u64::try_from(size).ok().filter(|&size| size <= all.size());
    let size = size.ok_or_else(|| damaged!("{name} cannot be that long"))?;
    let n = size.div_ceil(block) as usize;
    let mut blocks: Vec<u64> = Vec::with_capacity(n);
    for number in packed {
        match (u64::try_from(number), blocks.last()) {
            (Ok(number), _) => blocks.push(number),
            // So many blocks follow the last one.
            (Err(_), Some(&last)) => {
                let more = number.unsigned_abs().min((n - n.min(blocks.len())) as u64);
                blocks.extend((1..=more).map(|i| last.saturating_add(i)));
            }
            (Err(_), None) => return Err(damaged!("{name} has no first block")),
        }
    }
    if blocks.len() < n {
        return Err(damaged!("{name} has {} blocks, but needs {n}", blocks.len()));
    }
    Ok(Some(Arc::new(Inside {
        all,
        size,
        block,
        blocks,
    })))
}
