//! The files of a table.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::time::SystemTime;

use bolide_base::changing::{self, Changing};
use bolide_base::lock::Once;
use bolide_base::slow::{self, Timed};
use bolide_base::steady::steady;
use bolide_base::{Error, File, Result, Source, Version};
use bolide_gather::{Disk, Origin};

use crate::error::unsupported;
use crate::lock::PATIENCE;

/// Before anything is read, no more bytes than this are asked for from a file.
const SMALL: u64 = 1 << 20;

/// The files of one table, and the way to other tables.
pub trait Folder: Send + Sync {
    /// What messages call it.
    fn path(&self) -> &Path;

    /// Open a file. Many small pieces of it may be needed.
    fn open(&self, name: &str) -> Result<Arc<dyn Origin>>;

    /// The folder of another table, by the name that this table gives it.
    fn other(&self, name: &str) -> Result<Arc<dyn Folder>>;

    /// The names of all folders in it, for tables that no keyword names.
    fn folders(&self) -> Result<Vec<String>> {
        Err(unsupported!("{}: nobody lists its files", self.path().display()))
    }

    /// Somebody will open these tables in it soon, and needs all of their files but the tiles. An empty name is this one.
    fn prepare(&self, _tables: &[&str]) {}

    /// Whether every question takes a while, so that it is worth to ask for many things at once.
    fn is_far(&self) -> bool {
        false
    }

    /// How many files were opened so soon after a write that the next one could leave no trace. What somebody knows about
    /// these is right for a single request.
    fn fresh(&self) -> u64 {
        0
    }

    /// Open a file to write into it. Those who open it with this library wait until that is done.
    fn change(&self, _name: &str) -> Result<Changing> {
        Err(unsupported!(
            "{}: only tables on a disk of this machine can be changed",
            self.path().display()
        ))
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

    fn change(&self, name: &str) -> Result<Changing> {
        self.check()?;
        let path = self.path.join(name);
        changing::open(&path, PATIENCE).map_err(|error| Error::io(&path, &error))
    }

    fn other(&self, name: &str) -> Result<Arc<dyn Folder>> {
        Ok(Arc::new(Directory::new(relative(name, &self.path))))
    }

    fn folders(&self) -> Result<Vec<String>> {
        let entries = std::fs::read_dir(&self.path).map_err(|error| Error::io(&self.path, &error))?;
        let names = entries.flatten().map(|entry| entry.file_name().into_string());
        Ok(names.filter_map(|name| name.ok()).collect())
    }

    /// If files may be far away, ask the system for all small ones.
    fn prepare(&self, tables: &[&str]) {
        if !slow::may_be_very_slow() {
            return;
        }
        let mut files = Vec::new();
        for table in tables {
            let entries = std::fs::read_dir(self.path.join(table)).into_iter().flatten().flatten();
            // Tiles have the data, and all other files say where they are.
            let is_small = |name: &str| name.starts_with("table.") && !name.contains("_TSM");
            let entries = entries.filter(|entry| entry.file_name().to_str().is_some_and(is_small));
            files.extend(entries.map(|entry| entry.path()));
        }
        let ask = |i: usize| {
            if let Ok(file) = File::open(&files[i]).map(Timed) {
                let size = file.size();
                file.prepare(0..size.min(SMALL));
                // Behind the numbers of a large file, its last part says where they are.
                if size > SMALL {
                    file.prepare((size - SMALL / 8).max(SMALL)..size);
                }
            }
            Ok(())
        };
        // What fails here fails again when somebody opens the file.
        drop(slow::wait_for_all(files.len(), ask));
    }

    fn fresh(&self) -> u64 {
        self.fresh.load(SeqCst)
    }
}

/// `./` in front of a name means the folder that `table` lies in, and `././` means `table` itself. `/.` at the end means the
/// table that has this one in a place with this name, such as a Measurement Set for its own rows in another order.
fn relative(name: &str, table: &Path) -> PathBuf {
    // `.` and `..` do not say where they are.
    let known = table.file_name().is_none().then(|| table.canonicalize().ok()).flatten();
    let table = known.as_deref().unwrap_or(table);
    if let Some(inside) = name.strip_suffix("/.") {
        let whole = std::path::absolute(table).unwrap_or_default();
        if let Some(table) = [table, &whole].into_iter().find(|table| table.ends_with(inside)) {
            let around = table.ancestors().nth(Path::new(inside).components().count());
            return around.unwrap_or(Path::new("")).to_owned();
        }
    }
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
        assert_eq!(
            relative("SORTED/.", Path::new("/data/a.ms/SORTED")),
            Path::new("/data/a.ms")
        );
        assert_eq!(relative("a/SORTED/.", Path::new("b.ms/a/SORTED")), Path::new("b.ms"));
        assert_eq!(relative("SORTED/.", Path::new("SORTED")), Path::new(""));
    }
}
