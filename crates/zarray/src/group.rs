//! Groups: folders of arrays and other groups, with attributes.

use std::collections::BTreeMap;
use std::fs::DirEntry;
use std::path::{Component, Path, PathBuf};

use bolide_base::slow::{Timed, is_slow};
use bolide_base::{Error, File, Result, Source};
use gather::Disk;
use serde_json::Value;
use serde_json::value::RawValue;

use crate::error::{damaged, unsupported};
use crate::{Array, Map};

/// The largest file with a description. Real ones have some kilobytes.
const LONGEST: u64 = 1 << 26;

/// A folder of arrays and other groups.
#[derive(Clone, Debug)]
pub struct Group {
    path: PathBuf,
    attributes: Map,
}

impl Group {
    pub fn open(path: impl Into<PathBuf>) -> Result<Group> {
        let path = path.into();
        Group::find(&path)?.ok_or_else(|| Error::Missing(format!("{}: this is no group of Zarr", path.display())))
    }

    /// The group in a folder, if there is one.
    fn find(path: &Path) -> Result<Option<Group>> {
        let attributes = match read(&path.join("zarr.json"))? {
            Some(bytes) => {
                // The description can hold those of everything in the group once more. They are not even looked at.
                let explain = |error| damaged!("{}: {error}", path.display());
                let fields: BTreeMap<String, &RawValue> = serde_json::from_slice(&bytes).map_err(explain)?;
                let field = |name| fields.get(name).map(|text| serde_json::from_str::<Value>(text.get()));
                check_version(path, field("zarr_format").transpose().map_err(explain)?.as_ref())?;
                if field("node_type").transpose().map_err(explain)? != Some("group".into()) {
                    return Ok(None);
                }
                field("attributes").transpose().map_err(explain)?
            }
            None if path.join(".zgroup").is_file() => json(&path.join(".zattrs"))?,
            None => return Ok(None),
        };
        Ok(Some(Group {
            path: path.to_owned(),
            attributes: map(attributes),
        }))
    }

    /// Whether there is a group in this folder.
    pub fn is_at(path: &Path) -> bool {
        path.join(".zgroup").is_file() || path.join("zarr.json").is_file()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn attributes(&self) -> &Map {
        &self.attributes
    }

    pub fn has(&self, name: &str) -> bool {
        self.inside(name).is_ok_and(|path| path.is_dir())
    }

    pub fn has_group(&self, name: &str) -> bool {
        self.find_group(name).is_ok_and(|group| group.is_some())
    }

    /// A group in this one, or nothing if there is something else by this name.
    pub fn find_group(&self, name: &str) -> Result<Option<Group>> {
        Group::find(&self.inside(name)?)
    }

    pub fn group(&self, name: &str) -> Result<Group> {
        Group::open(self.inside(name)?)
    }

    pub fn array(&self, name: &str) -> Result<Array> {
        let path = self.inside(name)?;
        let open = || match json(&path.join("zarr.json"))? {
            Some(about) => {
                check_version(&path, about.get("zarr_format"))?;
                Array::version_3(&path, &about)
            }
            None => {
                let about = json(&path.join(".zarray"))?;
                let about = about.ok_or_else(|| Error::Missing("this is no array of Zarr".into()))?;
                Array::version_2(&path, &about, map(json(&path.join(".zattrs"))?))
            }
        };
        open().map_err(|error| error.at(path.display()))
    }

    /// If reads are slow at the moment, ask the system for the description of something in this group.
    pub fn ask(&self, name: &str) {
        let (true, Ok(path)) = (is_slow(), self.inside(name)) else {
            return;
        };
        for names in [&["zarr.json"][..], &[".zarray", ".zattrs", ".zgroup"]] {
            let files = names
                .iter()
                .filter_map(|name| File::open(path.join(name)).map(Timed).ok());
            if files.map(|file| file.prepare(0..file.size().min(LONGEST))).count() > 0 {
                return;
            }
        }
    }

    /// The names of all folders in this one, in the order of the alphabet.
    pub fn names(&self) -> Result<Vec<String>> {
        let entries = std::fs::read_dir(&self.path).map_err(|error| Error::io(&self.path, &error))?;
        // Another question about each entry is only needed for links.
        let is_folder = |entry: &DirEntry| match entry.file_type() {
            Ok(kind) if !kind.is_symlink() => kind.is_dir(),
            _ => entry.path().is_dir(),
        };
        let folders = entries.flatten().filter(is_folder);
        let mut names: Vec<_> = folders
            .filter_map(|entry| entry.file_name().into_string().ok())
            .collect();
        names.sort();
        Ok(names)
    }

    /// The path of something in this group. A name in a file could lead out of it.
    fn inside(&self, name: &str) -> Result<PathBuf> {
        let is_inside = Path::new(name)
            .components()
            .all(|part| matches!(part, Component::Normal(_)));
        if name.is_empty() || !is_inside {
            return Err(damaged!("{}: {name:?} is not in this group", self.path.display()));
        }
        Ok(self.path.join(name))
    }
}

fn check_version(path: &Path, version: Option<&Value>) -> Result<()> {
    match version.and_then(Value::as_u64) {
        Some(3) => Ok(()),
        version => Err(unsupported!("{}: the version of Zarr is {version:?}", path.display())),
    }
}

/// A description, if there is such a file.
fn json(path: &Path) -> Result<Option<Value>> {
    let value = read(path)?.map(|bytes| serde_json::from_slice(&bytes));
    value
        .transpose()
        .map_err(|error| damaged!("{}: {error}", path.display()))
}

fn read(path: &Path) -> Result<Option<Vec<u8>>> {
    let file = match Disk::open(path) {
        Ok(file) => file,
        Err(Error::Missing(_)) => return Ok(None),
        Err(error) => return Err(error),
    };
    if file.size() > LONGEST {
        return Err(damaged!("{}: this file is too long", path.display()));
    }
    file.read_range(0..file.size()).map(Some)
}

fn map(value: Option<Value>) -> Map {
    match value {
        Some(Value::Object(map)) => map,
        _ => Map::new(),
    }
}
