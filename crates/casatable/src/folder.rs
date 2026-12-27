//! The files of a table.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use bolide_base::Result;
use bolide_base::steady::steady;
use gather::{Disk, Origin};

/// The files of one table, and the way to other tables.
pub trait Folder: Send + Sync {
    /// What messages call it.
    fn path(&self) -> &Path;

    fn open(&self, name: &str) -> Result<Arc<dyn Origin>>;

    /// The folder of another table, by the name that this table gives it.
    fn other(&self, name: &str) -> Result<Arc<dyn Folder>>;

    fn read(&self, name: &str) -> Result<Vec<u8>> {
        steady(|| {
            let file = self.open(name)?;
            let bytes = file.read_range(0..file.size());
            // It may be longer by now.
            file.disk().map_or(Ok(()), |disk| disk.file().check())?;
            bytes
        })
    }
}

/// A folder on a disk.
pub struct Directory(PathBuf);

impl Directory {
    pub fn new(path: impl Into<PathBuf>) -> Directory {
        Directory(path.into())
    }
}

impl Folder for Directory {
    fn path(&self) -> &Path {
        &self.0
    }

    fn open(&self, name: &str) -> Result<Arc<dyn Origin>> {
        Ok(Arc::new(Disk::open(self.0.join(name))?))
    }

    fn other(&self, name: &str) -> Result<Arc<dyn Folder>> {
        Ok(Arc::new(Directory(relative(name, &self.0))))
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
