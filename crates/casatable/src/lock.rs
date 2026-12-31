//! `table.lock`, by which the programs that have a table open keep out of each other's way, and hear what has changed.
//!
//! casacore has a lock on the first byte of this file: a shared one while it reads, and one of its own while it writes.
//! Whoever has written adds to the counters in the file, one for each storage manager. Others look at them when they
//! take the lock the next time, and forget what they knew about files that have changed.

use std::fs::File;
use std::path::Path;
use std::thread::sleep;
use std::time::{Duration, Instant};

use bolide_base::system::FileExt;
use bolide_base::{Error, Result};

use crate::aips::{AipsIo, Writer};
use crate::error::{damaged, unsupported};

/// What comes first is a list of processes that wait.
const INFO: usize = 260;
/// How long somebody waits for others.
pub(crate) const PATIENCE: Duration = Duration::from_secs(10);

/// What somebody who has written tells the others.
struct Counts {
    version: u32,
    rows: u64,
    columns: u32,
    /// How often somebody has written, and how often somebody has changed the columns or keywords.
    changes: u32,
    table_changes: u32,
    /// How often somebody has changed the files of each storage manager.
    managers: Vec<u32>,
}

impl Counts {
    fn read(lock: &[u8]) -> Result<Option<Counts>> {
        // Before anybody has written, there is nothing else.
        if lock.is_empty() || lock.len() == INFO {
            return Ok(None);
        }
        let cut = || damaged!("table.lock is cut off, which says how many rows there are");
        let (length, info) = lock.get(INFO..).and_then(<[u8]>::split_first_chunk).ok_or_else(cut)?;
        let info = info.get(..u32::from_be_bytes(*length) as usize).ok_or_else(cut)?;
        if info.is_empty() {
            return Ok(None);
        }
        let mut io = AipsIo::new(info, true);
        let version = io.start("sync")?.version;
        let rows = match version {
            1 => io.u32()?.into(),
            2 => io.u64()?,
            version => return Err(unsupported!("table.lock has the version {version}")),
        };
        Ok(Some(Counts {
            version,
            rows,
            columns: io.u32()?,
            changes: io.u32()?,
            table_changes: io.u32()?,
            managers: io.block(4, AipsIo::u32)?,
        }))
    }

    /// The file from the list of processes on.
    fn write(&self) -> Vec<u8> {
        let mut io = Writer::new(true);
        io.start("sync", self.version);
        match self.version {
            1 => io.u32(self.rows as u32),
            _ => io.number(self.rows.to_le_bytes()),
        };
        io.u32(self.columns).u32(self.changes).u32(self.table_changes);
        io.block(self.managers.iter().copied()).end();
        let info = io.finish();
        [&(info.len() as u32).to_be_bytes()[..], &info].concat()
    }
}

/// The number of rows when somebody last wrote, if `table.lock` tells it. `table.dat` can be older, and even say that
/// there are none, if that program did not close the table.
pub(crate) fn rows_in_lock(lock: &[u8]) -> Result<Option<u64>> {
    Ok(Counts::read(lock)?.map(|counts| counts.rows).filter(|&rows| rows > 0))
}

/// `table.lock` of a new table.
pub(crate) fn new_lock(rows: u32, columns: usize, managers: usize) -> Vec<u8> {
    let counts = Counts {
        version: 1,
        rows: rows.into(),
        columns: columns as u32,
        changes: 1,
        table_changes: 1,
        managers: vec![1; managers],
    };
    [vec![0; INFO], counts.write()].concat()
}

/// A table that nobody else reads or writes as long as this lives, if they ask for the lock.
pub(crate) struct Locked {
    /// None if casacore has never opened the table with a lock.
    file: Option<File>,
}

impl Locked {
    /// Wait until nobody reads or writes the table in this folder.
    pub fn new(folder: &Path) -> Result<Locked> {
        let path = folder.join("table.lock");
        let file = match File::options().read(true).write(true).open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Locked { file: None }),
            Err(error) => return Err(Error::io(&path, &error)),
        };
        let (start, mut pause) = (Instant::now(), Duration::from_millis(1));
        while !lock(&file) {
            if start.elapsed() > PATIENCE {
                return Err(Error::File(format!(
                    "{}: another program has locked this table, or casacore has it open in this one. Close it there first",
                    folder.display()
                )));
            }
            sleep(pause);
            pause = (2 * pause).min(Duration::from_millis(100));
        }
        Ok(Locked { file: Some(file) })
    }

    fn sync(&self) -> Result<Option<Counts>> {
        let Some(file) = &self.file else { return Ok(None) };
        let failed = |error: std::io::Error| Error::File(format!("table.lock: {error}"));
        let mut bytes = vec![0; file.metadata().map_err(failed)?.len() as usize];
        file.read_exact_at(&mut bytes, 0).map_err(failed)?;
        Counts::read(&bytes)
    }

    fn tell(&self, change: impl FnOnce(&mut Counts)) -> Result<()> {
        let (Some(file), Some(mut counts)) = (&self.file, self.sync()?) else {
            return Ok(());
        };
        counts.changes = counts.changes.wrapping_add(1);
        change(&mut counts);
        let written = file.write_all_at(&counts.write(), INFO as u64);
        written.map_err(|error| Error::File(format!("table.lock: {error}")))
    }

    /// Say that the files of the storage manager with this place in `table.dat` have changed.
    pub fn values_changed(&self, manager: usize) -> Result<()> {
        self.tell(|counts| {
            if let Some(count) = counts.managers.get_mut(manager) {
                *count = count.wrapping_add(1);
            }
        })
    }

    /// Say that there are so many rows now, for which all files have changed.
    pub fn rows_added(&self, rows: u64) -> Result<()> {
        self.tell(|counts| {
            counts.rows = rows;
            for count in &mut counts.managers {
                *count = count.wrapping_add(1);
            }
        })
    }

    /// Say that there is a new column with a storage manager of its own, in the place of one that has gone, if any.
    pub fn column_added(&self, gone: Option<usize>) -> Result<()> {
        self.tell(|counts| {
            counts.table_changes = counts.table_changes.wrapping_add(1);
            match gone.filter(|&gone| gone < counts.managers.len()) {
                Some(gone) => _ = counts.managers.remove(gone),
                None => counts.columns += 1,
            }
            counts.managers.push(1);
        })
    }
}

/// Take the lock on the first byte, unless somebody else has it. It is gone when the file is closed. Where there are no
/// locks, everybody goes on without them, as casacore does.
#[cfg(unix)]
fn lock(file: &File) -> bool {
    use nix::errno::Errno;
    use nix::fcntl::{FcntlArg, fcntl};
    use nix::libc;

    let first = libc::flock {
        l_type: libc::F_WRLCK as _,
        l_whence: libc::SEEK_SET as _,
        l_start: 0,
        l_len: 1,
        l_pid: 0,
    };
    // One that belongs to the file and not to the process also keeps casacore in this process away.
    #[cfg(target_os = "linux")]
    let ask = FcntlArg::F_OFD_SETLK(&first);
    #[cfg(not(target_os = "linux"))]
    let ask = FcntlArg::F_SETLK(&first);
    !matches!(fcntl(file, ask), Err(Errno::EAGAIN | Errno::EACCES | Errno::EINTR))
}

/// casacore does not run here.
#[cfg(not(unix))]
fn lock(_: &File) -> bool {
    true
}
