//! Files that are not on a disk of this machine, such as the objects of a server.
//!
//! Each question costs a round trip, but many of them can be on their way at the same time. So a read says early what it
//! will need, and waits for it late. What is on its way is there for everybody who wants the same.
//!
//! Such files have no version that would tell whether somebody has changed them. They have to stay as they are for as
//! long as somebody has them open.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use bolide_base::array::Shared;
use bolide_base::lock::{Lock, process};
use bolide_base::{Error, Result};
use serde_json::value::RawValue;

use crate::error::damaged;
use crate::group::LONGEST;

/// Parts of a file that lie closer together than this come as one, because that costs less than another question.
const GAP: u64 = 1 << 16;
/// No question that is made of several is about more bytes.
const LONG: u64 = 1 << 24;

/// The files with descriptions that a folder can have.
const DESCRIPTIONS: [&str; 4] = ["zarr.json", ".zarray", ".zgroup", ".zattrs"];

/// Somebody who can get the files of a store. They are named by their paths in it, with `/` between the parts. A store
/// can also be a single file, whose path is empty.
pub trait Store: Send + Sync {
    /// Ask for all of these at the same time, and do not wait for any.
    fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Box<dyn Answer>>>;

    /// Bytes of the store, if it is a single file.
    fn size(&self) -> Result<u64>;

    /// The names of all folders in a folder. It is only needed if the store does not say itself what is in it.
    fn folders(&self, path: &str) -> Result<Vec<String>>;
}

/// Bytes that are on their way.
pub trait Answer: Send {
    /// Wait for them. There are none if there is no such file.
    fn wait(self: Box<Self>) -> Result<Option<Shared>>;
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Wanted {
    pub path: String,
    pub part: Part,
}

/// Which bytes of a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Part {
    /// All of them. There may not be more than so many.
    Whole(u64),
    Last(u64),
    Between(u64, u64),
}

/// A store, and what is known about it.
pub struct Far {
    store: Arc<dyn Store>,
    /// What to call it when something is wrong. It is in front of the paths of all groups and arrays.
    name: PathBuf,
    /// The descriptions of everything, by the paths of their files, if the store has them in one place.
    all: Option<HashMap<String, Box<RawValue>>>,
    /// Those that somebody has asked for, if it has not.
    found: Lock<HashMap<String, Option<Vec<u8>>>>,
    /// What somebody has asked for, and may still have.
    coming: Lock<HashMap<Wanted, Known>>,
}

struct Known {
    coming: Weak<Coming>,
    range: Option<Range<u64>>,
}

struct Coming {
    answer: Mutex<Option<Box<dyn Answer>>>,
    bytes: OnceLock<Result<Option<Shared>>>,
    /// In a child process, nobody brings the answers to questions of its parent.
    process: u32,
}

/// What somebody has asked for. It is let go of with the last one who has it.
#[derive(Clone)]
pub struct Asked {
    coming: Arc<Coming>,
    /// Where the bytes are, if they have come with others.
    range: Option<Range<u64>>,
    part: Part,
}

impl std::fmt::Debug for Far {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name.display())
    }
}

impl Far {
    /// A store of which nothing is known, such as a single file.
    pub fn new(store: Arc<dyn Store>, name: impl Into<PathBuf>) -> Far {
        Far {
            store,
            name: name.into(),
            all: None,
            found: Lock::default(),
            coming: Lock::default(),
        }
    }

    /// A store of groups and arrays.
    pub fn open(store: Arc<dyn Store>, name: impl Into<PathBuf>) -> Result<Arc<Far>> {
        let mut far = Far::new(store, name);
        let explain = |error| damaged!("{}: {error}", far.name.display());
        // Which version it is shows in the answers. All of them together cost one round trip.
        let summary = far.ask(&[file(".zmetadata")])?;
        let _others = far.ask_about("")?;
        if let Some(bytes) = far.description(&far.name.join("zarr.json"))? {
            let fields: BTreeMap<String, &RawValue> = serde_json::from_slice(&bytes).map_err(explain)?;
            let about = fields.get("consolidated_metadata").map(|text| text.get());
            if let Some(about) = about.filter(|text| *text != "null") {
                let about: Summary = serde_json::from_str(about).map_err(explain)?;
                let files = about.metadata.into_iter();
                let mut all: HashMap<_, _> = files.map(|(name, text)| (join(&name, "zarr.json"), text)).collect();
                all.insert("zarr.json".into(), serde_json::from_slice(&bytes).map_err(explain)?);
                far.all = Some(all);
            }
        } else if let Ok(Some(bytes)) = summary[0].wait() {
            let about: Summary = serde_json::from_slice(bytes.get()).map_err(explain)?;
            far.all = Some(about.metadata);
        }
        Ok(Arc::new(far))
    }

    pub fn name(&self) -> &Path {
        &self.name
    }

    /// The path of something in the store, from its name with that of the store in front of it. On Windows, paths have
    /// other signs between their parts.
    fn inside(&self, path: &Path) -> String {
        let path = path.strip_prefix(&self.name).unwrap_or(path);
        let parts: Vec<_> = path.iter().map(|part| part.to_string_lossy()).collect();
        parts.join("/")
    }

    /// Ask for all files at a path that can have a description, unless they are known.
    fn ask_about(&self, folder: &str) -> Result<Vec<Asked>> {
        if self.all.is_some() || self.found.lock().contains_key(&join(folder, DESCRIPTIONS[0])) {
            return Ok(Vec::new());
        }
        self.ask(&DESCRIPTIONS.map(|name| file(&join(folder, name))))
    }

    /// Ask for the description of a group or an array. If that fails, so will reading.
    pub fn ask_about_all(&self, path: &Path) -> Vec<Asked> {
        self.ask_about(&self.inside(path)).unwrap_or_default()
    }

    /// Whether there is a group or an array at a path.
    pub fn has(&self, path: &Path) -> bool {
        let is_there = |name: &&str| self.description(&path.join(name)).is_ok_and(|text| text.is_some());
        DESCRIPTIONS[..3].iter().any(is_there)
    }

    /// A file with a description, if there is one.
    pub fn description(&self, path: &Path) -> Result<Option<Vec<u8>>> {
        let path = self.inside(path);
        if let Some(all) = &self.all {
            return Ok(all.get(&path).map(|text| text.get().as_bytes().to_vec()));
        }
        if let Some(found) = self.found.lock().get(&path) {
            return Ok(found.clone());
        }
        let folder = path.rsplit_once('/').map_or("", |(folder, _)| folder);
        let answers: Vec<_> = self.ask_about(folder)?.iter().map(Asked::wait).collect();
        // Some servers do not say that there is no such file, but that nobody may read it. That does not matter if there
        // is another description.
        if !answers.iter().any(|answer| matches!(answer, Ok(Some(_)))) {
            answers.iter().try_for_each(|answer| answer.clone().map(drop))?;
        }
        let answers = answers
            .into_iter()
            .map(|answer| answer.ok().flatten().map(|bytes| bytes.get().to_vec()));
        let mut found = self.found.lock();
        found.extend(DESCRIPTIONS.iter().map(|name| join(folder, name)).zip(answers));
        Ok(found.get(&path).cloned().flatten())
    }

    /// The store, if it has no groups.
    pub fn store(&self) -> &dyn Store {
        &*self.store
    }

    /// The names of all folders at a path.
    pub fn folders(&self, path: &Path) -> Result<Vec<String>> {
        let path = self.inside(path);
        let Some(all) = &self.all else {
            return self.store.folders(&path);
        };
        let inside = |file: &String| {
            let rest = match path.is_empty() {
                true => file,
                false => file.strip_prefix(&path)?.strip_prefix('/')?,
            };
            rest.split_once('/').map(|(name, _)| name.to_owned())
        };
        let names: HashSet<_> = all.keys().filter_map(inside).collect();
        Ok(names.into_iter().collect())
    }

    /// What to ask for to get a part of the file with this path.
    pub fn wanted(&self, path: &Path, part: Part) -> Wanted {
        Wanted {
            path: self.inside(path),
            part,
        }
    }

    /// Ask for all of these that are not on their way yet.
    pub fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Asked>> {
        let mut asked: Vec<_> = {
            let coming = self.coming.lock();
            let known = |wanted: &Wanted| {
                let known = coming.get(wanted)?;
                let answer = known.coming.upgrade().filter(|answer| answer.process == process())?;
                Some(Asked {
                    coming: answer,
                    range: known.range.clone(),
                    part: wanted.part,
                })
            };
            wanted.iter().map(known).collect()
        };
        let missing: Vec<_> = (0..wanted.len()).filter(|&i| asked[i].is_none()).collect();
        if missing.is_empty() {
            return Ok(asked.into_iter().flatten().collect());
        }
        let questions = together(wanted, missing);
        let whole: Vec<_> = questions.iter().map(|question| question.whole.clone()).collect();
        let answers = self.store.ask(&whole)?;
        if answers.len() != questions.len() {
            let text = format!("{} questions have {} answers", questions.len(), answers.len());
            return Err(Error::Internal(text));
        }
        let mut coming = self.coming.lock();
        // Those that nobody has any more go when there are many, and then not again before there are twice as many.
        let count: usize = questions.iter().map(|question| question.parts.len()).sum();
        if coming.len() + count > coming.capacity().max(1024) {
            coming.retain(|_, known| known.coming.strong_count() > 0);
        }
        for (question, answer) in questions.into_iter().zip(answers) {
            let answer = Arc::new(Coming {
                answer: Mutex::new(Some(answer)),
                bytes: OnceLock::new(),
                process: process(),
            });
            for (i, range) in question.parts {
                let known = Known {
                    coming: Arc::downgrade(&answer),
                    range: range.clone(),
                };
                coming.insert(wanted[i].clone(), known);
                asked[i] = Some(Asked {
                    coming: answer.clone(),
                    range,
                    part: wanted[i].part,
                });
            }
        }
        Ok(asked.into_iter().flatten().collect())
    }
}

/// What a store says about everything in it.
#[derive(serde::Deserialize)]
struct Summary {
    metadata: HashMap<String, Box<RawValue>>,
}

/// One question to the store, about one file or parts of it that lie close together.
struct Question {
    whole: Wanted,
    /// Which of the wanted ones it answers, and where in the answer they are.
    parts: Vec<(usize, Option<Range<u64>>)>,
}

/// The questions for these of the wanted ones, in about the same order.
fn together(wanted: &[Wanted], missing: Vec<usize>) -> Vec<Question> {
    let mut parts = Vec::new();
    let mut questions = Vec::new();
    for i in missing {
        match wanted[i].part {
            Part::Between(start, end) => parts.push((&wanted[i].path, start, end, i)),
            _ => questions.push(Question {
                whole: wanted[i].clone(),
                parts: vec![(i, None)],
            }),
        }
    }
    parts.sort_unstable();
    let mut rest = &parts[..];
    while let [(path, start, end, _), ..] = *rest {
        let (mut last, mut count) = (end, 0);
        while let Some((next, from, to, _)) = rest.get(count)
            && *next == path
            && *from <= last.saturating_add(GAP)
            && (count == 0 || to.saturating_sub(start) <= LONG)
        {
            last = last.max(*to);
            count += 1;
        }
        let (these, others) = rest.split_at(count);
        rest = others;
        questions.push(Question {
            whole: Wanted {
                path: path.clone(),
                part: Part::Between(start, last),
            },
            parts: these
                .iter()
                .map(|&(_, from, to, i)| (i, Some(from - start..to - start)))
                .collect(),
        });
    }
    questions.sort_by_key(|question| question.parts.iter().map(|part| part.0).min());
    questions
}

/// A description, which is much shorter than this.
fn file(path: &str) -> Wanted {
    Wanted {
        path: path.to_owned(),
        part: Part::Whole(LONGEST),
    }
}

fn join(folder: &str, name: &str) -> String {
    match folder.is_empty() {
        true => name.to_owned(),
        false => format!("{folder}/{name}"),
    }
}

/// A part of what has come.
#[derive(Clone)]
pub struct Piece {
    bytes: Shared,
    range: Range<usize>,
}

impl Piece {
    pub fn get(&self) -> &[u8] {
        &(*self.bytes).as_ref()[self.range.clone()]
    }

    /// The same bytes, without others that would stay in memory with them.
    pub fn alone(self) -> Piece {
        if 2 * self.range.len() >= (*self.bytes).as_ref().len() {
            return self;
        }
        let bytes = self.get().to_vec();
        Piece {
            range: 0..bytes.len(),
            bytes: Arc::new(bytes),
        }
    }
}

impl AsRef<[u8]> for Piece {
    fn as_ref(&self) -> &[u8] {
        self.get()
    }
}

impl Asked {
    /// Wait for the bytes. There are none if there is no such file.
    pub fn wait(&self) -> Result<Option<Piece>> {
        let Some(bytes) = self.coming.wait()? else {
            return Ok(None);
        };
        let size = (*bytes).as_ref().len() as u64;
        // A server that does not know parts sends the whole file.
        let should_be = match self.part {
            Part::Whole(most) if size > most => return Err(damaged!("this file has more than {most} bytes")),
            Part::Whole(_) => size,
            Part::Last(count) => count,
            Part::Between(start, end) => end - start,
        };
        let range = self.range.clone().unwrap_or(0..size);
        if range.end - range.start != should_be || range.end > size {
            let text = format!("the server has sent {size} bytes, and not the {should_be} that somebody asked for");
            return Err(Error::File(text));
        }
        Ok(Some(Piece {
            bytes,
            range: range.start as usize..range.end as usize,
        }))
    }
}

impl Coming {
    fn wait(&self) -> Result<Option<Shared>> {
        let wait = || {
            let answer = self.answer.lock().unwrap_or_else(PoisonError::into_inner).take();
            let lost = || Err(Error::Internal("an answer got lost".into()));
            answer.map_or_else(lost, |answer| answer.wait())
        };
        self.bytes.get_or_init(wait).clone()
    }
}
