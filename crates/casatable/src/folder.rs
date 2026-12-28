//! The files of a table.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::time::SystemTime;

use bolide_base::lock::Once;
use bolide_base::steady::steady;
use bolide_base::{Error, Result, Version};
use bolide_gather::{Disk, Origin};

/// The files of one table, and the way to other tables.
pub trait Folder: Send + Sync {
    /// What messages call it.
    fn path(&self) -> &Path;

    /// Open a file. Many small pieces of it may be needed.
    fn open(&self, name: &str) -> Result<Arc<dyn Origin>>;

    /// The folder of another table, by the name that this table gives it.
    fn other(&self, name: &str) -> Result<Arc<dyn Folder>>;

    /// How many files were opened so soon after a write that the next one could leave no trace. What somebody knows about
    /// these is right for a single request.
    fn fresh(&self) -> u64 {
        0
    }

    fn read(&self, name: &str) -> Result<Vec<u8>> {
        steady(|| {
            let file = self.open(name)?;
            let bytes = file.read_range(0..file.size());
            // It may be longer by now.
            file.check()?;
            bytes
        })
    }
}

/// A folder on a disk.
pub struct Directory {
    path: PathBuf,
    /// Which folder it was when the first file was opened.
    first: Once<Identity>,
    fresh: AtomicU64,
}

/// The numbers of a folder, which its path leads to, and when somebody made it. Not every system knows that.
type Identity = (u64, u64, Option<SystemTime>);

fn identity(path: &Path) -> Option<Identity> {
    let about = std::fs::metadata(path).ok()?;
    #[cfg(unix)]
    let version = Version::of(&about);
    // Here, these numbers cost another question.
    #[cfg(not(unix))]
    let version = Version::at(path).ok()?;
    Some((version.device, version.inode, about.created().ok()))
}

impl Directory {
    pub fn new(path: impl Into<PathBuf>) -> Directory {
        Directory {
            path: path.into(),
            first: Once::new(),
            fresh: AtomicU64::new(0),
        }
    }

    /// Files are opened when somebody needs them. If there is another table in this place by then, its numbers have
    /// nothing to do with what is known about this one.
    fn check(&self) -> Result<()> {
        // Without a folder, there is no file either, and that error says more.
        let Some(now) = identity(&self.path) else {
            return Ok(());
        };
        if *self.first.get_or_init(|| now) == now {
            return Ok(());
        }
        Err(Error::File(format!(
            "{}: another table has taken the place of this one since it was opened. Open it again",
            self.path.display()
        )))
    }
}

impl Folder for Directory {
    fn path(&self) -> &Path {
        &self.path
    }

    fn open(&self, name: &str) -> Result<Arc<dyn Origin>> {
        self.check()?;
        let file = Disk::open(self.path.join(name))?.with_bytes()?;
        if file.file().is_fresh() {
            self.fresh.fetch_add(1, SeqCst);
        }
        Ok(Arc::new(file))
    }

    fn other(&self, name: &str) -> Result<Arc<dyn Folder>> {
        Ok(Arc::new(Directory::new(relative(name, &self.path))))
    }

    fn fresh(&self) -> u64 {
        self.fresh.load(SeqCst)
    }
}

/// `./` in front of a name means the folder that `table` lies in, and `././` means `table` itself.
fn relative(name: &str, table: &Path) -> PathBuf {
    let (mut rest, mut removed) = (name, 0);
    while let Some(shorter) = rest.strip_prefix("./") {
        (rest, removed) = (shorter, removed + 1);
    }
    match removed {
        0 => PathBuf::from(rest),
        1 => table.parent().unwrap_or(Path::new("")).join(rest),
        _ => table.join(rest),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_of_other_tables() {
        let table = Path::new("/data/a.ms");
        assert_eq!(relative("././ANTENNA", table), Path::new("/data/a.ms/ANTENNA"));
        assert_eq!(relative("./b.ms", table), Path::new("/data/b.ms"));
        assert_eq!(relative("/other/b.ms", table), Path::new("/other/b.ms"));
        assert_eq!(relative("./b.ms", Path::new("a.ms")), Path::new("b.ms"));
    }
}
