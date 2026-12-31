//! Tables that are not on a disk of this machine.
//!
//! Every question to a server takes a while, but many of them can be on their way at the same time. So [`Far`] gets the
//! small files of many tables together, and the beginning and the end of long ones, before anybody opens them.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bolide_base::file::Bytes;
use bolide_base::lock::Lock;
use bolide_base::slow::{self, Timed};
use bolide_base::{Error, Result, Source};
use bolide_far::{FarFile, Part, Store, Wanted};
use bolide_gather::Origin;

use crate::description::TableFile;
use crate::error::unsupported;
use crate::folder::Folder;

/// Files up to this size come as a whole. Hardly any other than those with tiles are longer.
const SMALL: u64 = 1 << 20;
/// The lists behind the numbers of a longer file are mostly within so many bytes of its end.
const LAST: u64 = 1 << 17;

/// A table in a [`Store`], which has all of its files, and maybe other tables.
pub struct Far {
    files: Arc<Files>,
    /// What messages call it, and its path in the store.
    path: PathBuf,
    inside: String,
}

/// What is known of the files in a store. They stay the same for as long as it is open.
struct Files {
    store: Arc<dyn Store>,
    known: Lock<HashMap<String, Option<Arc<dyn Origin>>>>,
}

impl Far {
    /// The table that is the store itself. `name` says where that is.
    pub fn new(store: Arc<dyn Store>, name: impl Into<PathBuf>) -> Far {
        let files = Files {
            store,
            known: Lock::default(),
        };
        Far {
            files: Arc::new(files),
            path: name.into(),
            inside: String::new(),
        }
    }

    /// Whether there is a table.
    pub fn is_there(&self) -> Result<bool> {
        let name = join(&self.inside, "table.dat");
        self.files.bring_whole(vec![name.clone()])?;
        Ok(matches!(self.files.known.lock().get(&name), Some(Some(_))))
    }
}

fn join(folder: &str, name: &str) -> String {
    match folder {
        "" => name.to_owned(),
        _ => format!("{folder}/{name}"),
    }
}

impl Files {
    fn missing(&self, names: Vec<String>) -> Vec<String> {
        let known = self.known.lock();
        names.into_iter().filter(|name| !known.contains_key(name)).collect()
    }

    /// Get files that are most likely small, before anybody knows how long they are.
    fn bring_whole(&self, names: Vec<String>) -> Result<()> {
        let names = self.missing(names);
        let wanted = |path: &String| Wanted {
            path: path.clone(),
            part: Part::Whole(SMALL),
        };
        let answers = self.store.ask(&names.iter().map(wanted).collect::<Vec<_>>())?;
        for (name, answer) in names.into_iter().zip(answers) {
            // It may only be too long, and whoever opens it finds that out.
            if let Ok(bytes) = answer.wait() {
                self.keep(name, bytes.map(|bytes| Arc::new(Bytes(bytes)) as Arc<dyn Origin>));
            }
        }
        Ok(())
    }

    fn keep(&self, name: String, file: Option<Arc<dyn Origin>>) {
        self.known.lock().entry(name).or_insert(file);
    }

    /// Get the small ones of these files, and the parts of the others that somebody needs first.
    fn bring(&self, names: Vec<String>) -> Result<()> {
        let names = self.missing(names);
        if names.is_empty() {
            return Ok(());
        }
        let sizes = match self.store.sizes(&names) {
            // Some servers say that nobody may read what is not there, and nobody may need that file.
            Err(_) if names.len() > 1 => {
                let one = |i: usize| {
                    drop(self.bring(vec![names[i].clone()]));
                    Ok(())
                };
                return slow::wait_for_all(names.len(), one).map(drop);
            }
            sizes => sizes?,
        };
        let (mut small, mut wanted) = (Vec::new(), Vec::new());
        for (name, size) in names.iter().zip(sizes) {
            match size {
                None => self.keep(name.clone(), None),
                Some(size) if size <= SMALL => {
                    small.push((name, size));
                    wanted.push(Wanted {
                        path: name.clone(),
                        part: Part::Between(0, size),
                    });
                }
                Some(size) => {
                    let file = FarFile::new(bolide_far::Far::new(self.store.clone()), name, size);
                    // Nobody reads tiles before they know which ones.
                    if !name.contains("_TSM") {
                        file.begin(&[0..SMALL, size.saturating_sub(LAST).max(SMALL)..size]);
                    }
                    self.keep(name.clone(), Some(Arc::new(Timed(file))));
                }
            }
        }
        // There are no bytes to ask for in an empty file.
        let is_empty = |wanted: &Wanted| wanted.part == Part::Between(0, 0);
        let asked: Vec<_> = wanted.iter().filter(|wanted| !is_empty(wanted)).cloned().collect();
        let mut answers = self.store.ask(&asked)?.into_iter();
        for ((name, size), wanted) in small.into_iter().zip(&wanted) {
            let bytes = match is_empty(wanted) {
                true => Some(Arc::new(Vec::new()) as _),
                false => answers.next().map(|answer| answer.wait()).transpose()?.flatten(),
            };
            let file = bytes.map(|bytes| Arc::new(Bytes(bytes)) as Arc<dyn Origin>);
            if let Some(file) = &file
                && file.size() != size
            {
                let found = file.size();
                return Err(Error::File(format!(
                    "{name} has {size} bytes, and {found} of them have come"
                )));
            }
            self.keep(name.clone(), file);
        }
        Ok(())
    }

    /// The files that the managers of a table have, as far as its description tells.
    fn of_managers(&self, folder: &str) -> Vec<String> {
        let name = join(folder, "table.dat");
        let Some(Some(file)) = self.known.lock().get(&name).cloned() else {
            return Vec::new();
        };
        let bytes = file.read_range(0..file.size());
        let Ok(TableFile::Plain(plain)) = bytes.and_then(|bytes| TableFile::read(&bytes)) else {
            return Vec::new();
        };
        let mut names = Vec::new();
        for manager in &plain.managers {
            // Only arrays can be in the other file of these two.
            let has_arrays = manager.columns.iter().any(|&column| plain.columns[column].is_array);
            let endings: &[&str] = match manager.kind.as_str() {
                "StandardStMan" | "IncrementalStMan" if has_arrays => &["", "i"],
                "TiledColumnStMan" => &["", "_TSM0"],
                "TiledShapeStMan" | "TiledCellStMan" => &["", "_TSM0", "_TSM1"],
                _ => &[""],
            };
            let name = |ending: &&str| join(folder, &format!("table.f{}{ending}", manager.number));
            names.extend(endings.iter().map(name));
        }
        names
    }
}

impl Folder for Far {
    fn path(&self) -> &Path {
        &self.path
    }

    fn open(&self, name: &str) -> Result<Arc<dyn Origin>> {
        let name = join(&self.inside, name);
        self.files.bring(vec![name.clone()])?;
        let known = self.files.known.lock().get(&name).cloned();
        known.flatten().ok_or_else(|| {
            let folder = self.path.display();
            Error::Missing(format!("{folder}: there is no file {name}"))
        })
    }

    fn other(&self, name: &str) -> Result<Arc<dyn Folder>> {
        let outside = || {
            let path = self.path.display();
            unsupported!("{path}: it needs the table {name}, which lies outside of what was opened")
        };
        // The same rules as on a disk: `./` is the folder that this table is in, and `././` the table itself.
        if let Some(place) = name.strip_suffix("/.")
            && let Some(around) = self.inside.strip_suffix(place)
            && (around.is_empty() || around.ends_with('/'))
        {
            let depth = place.split('/').count();
            return Ok(Arc::new(Far {
                files: self.files.clone(),
                path: self.path.ancestors().nth(depth).unwrap_or(&self.path).to_owned(),
                inside: around.trim_end_matches('/').to_owned(),
            }));
        }
        let rest = name.strip_prefix("./").ok_or_else(outside)?;
        let (inside, path) = match rest.strip_prefix("./") {
            Some(rest) => {
                let rest = rest.trim_start_matches("./");
                (join(&self.inside, rest), self.path.join(rest))
            }
            None if self.inside.is_empty() => return Err(outside()),
            None => {
                let folder = self.inside.rsplit_once('/').map_or("", |(folder, _)| folder);
                (join(folder, rest), self.path.with_file_name(rest))
            }
        };
        Ok(Arc::new(Far {
            files: self.files.clone(),
            path,
            inside,
        }))
    }

    fn folders(&self) -> Result<Vec<String>> {
        // Many servers do not list their files.
        let found = self.files.store.folders(&self.inside);
        found.map_err(|error| unsupported!("{}: {error}", self.path.display()))
    }

    fn prepare(&self, tables: &[&str]) {
        let folders: Vec<_> = tables
            .iter()
            .map(|table| match *table {
                "" => self.inside.clone(),
                table => join(&self.inside, table),
            })
            .collect();
        let files = folders
            .iter()
            .flat_map(|folder| ["table.dat", "table.lock"].map(|name| join(folder, name)));
        // What fails here fails again when somebody opens the file.
        if self.files.bring_whole(files.collect()).is_ok() {
            let names = folders.iter().flat_map(|folder| self.files.of_managers(folder));
            drop(self.files.bring(names.collect()));
        }
    }

    fn is_far(&self) -> bool {
        true
    }
}
