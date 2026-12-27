//! Files on a disk: what is done when another program writes to one during a read, and the way past the page cache, for
//! whoever reads much that is not in memory. [`bolide_base::direct`] knows when that is the best one.

use std::cell::RefCell;
use std::hash::Hash;
use std::iter;
use std::ops::Range;
use std::path::PathBuf;
use std::slice;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use bolide_base::array::Shared;
use bolide_base::direct::{Direct, LEAST, Loaded, Way, seems_cached};
use bolide_base::file::{Bytes, Look, check};
use bolide_base::slow::Timed;
use bolide_base::{File, Result, Source, Version, steady};

use crate::{Block, Encoding, Placed, is_close, scatter};

/// Bytes that can have a way past the page cache.
pub trait Origin: Source {
    /// The file with these bytes, if another program can change them.
    fn disk(&self) -> Option<&Disk> {
        None
    }

    /// Read bytes for the work of [`steady`], without another look whether they have changed.
    fn read_once(&self, out: &mut [u8], at: u64) -> Result<()> {
        self.read_at(out, at)
    }

    /// That way, if it can be the best one for these ranges. They are in order and do not overlap.
    fn way(&self, _ranges: &[Range<u64>]) -> Option<Way<'_>> {
        None
    }

    /// The file where the system shows it, if this range is in memory.
    fn look(&self, _range: Range<u64>) -> Option<Look<'_>> {
        None
    }

    /// Whether it is of no use for these ranges, because memory has them already, as far as a few places tell.
    fn is_ready(&self, _ranges: &[Range<u64>]) -> bool {
        true
    }
}

impl Origin for Bytes {}

/// The same as [`Disk::steady`] for bytes that may come from a file.
pub fn steady<T: Hash + ?Sized>(
    source: &dyn Origin,
    out: &mut T,
    mut work: impl FnMut(&mut T) -> Result<()>,
) -> Result<()> {
    match source.disk() {
        Some(disk) => disk.steady(out, work),
        None => work(out),
    }
}

/// An open file, whose reads are watched.
///
/// If another program cuts the file off during a read, the system can bring zeros for its last bytes, and no error. When
/// that program writes the bytes again at once, not even the size tells it. So everything that is read here is read again
/// if the file has another version afterwards. [`bolide_base::steady`] says when the result is right.
pub struct Disk {
    file: Timed<File>,
    direct: Direct,
    /// Whether it is as it was when it was opened, and cannot change without another version.
    is_steady: AtomicBool,
}

impl Disk {
    pub fn open(path: impl Into<PathBuf>) -> Result<Disk> {
        // This waits for a write that is under way.
        let file = File::open(path)?;
        Ok(Disk {
            direct: Direct::new(0..file.size()),
            is_steady: AtomicBool::new(!file.is_young()),
            file: Timed(file),
        })
    }

    pub fn file(&self) -> &File {
        &self.file.0
    }

    /// Read something into `out`, and read it again if another program writes to the file meanwhile, until it is right. The
    /// work has to use [`Origin::read_once`].
    pub fn steady<T: Hash + ?Sized>(&self, out: &mut T, mut work: impl FnMut(&mut T) -> Result<()>) -> Result<()> {
        if self.is_steady.load(Relaxed) {
            let result = work(out);
            if self.file().is_unchanged() {
                return result;
            }
            self.is_steady.store(false, Relaxed);
        }
        let out = RefCell::new(out);
        let once = || steady::watch(&[self.file().file()], || work(&mut out.borrow_mut()));
        steady::steady_by(once, |()| steady::print(&**out.borrow()))
    }
}

impl Source for Disk {
    fn size(&self) -> u64 {
        self.file.size()
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        self.steady(out, |out| self.read_once(out, at))
    }

    fn view(&self, range: Range<u64>) -> Option<&[u8]> {
        self.file.view(range)
    }

    fn prepare(&self, range: Range<u64>) {
        self.file.prepare(range);
    }

    fn begin(&self, ranges: &[Range<u64>]) {
        self.file.begin(ranges);
    }

    fn version(&self) -> Option<Version> {
        self.file.version()
    }

    fn is_far(&self) -> bool {
        self.file.is_far()
    }

    fn whole(&self) -> Option<Shared> {
        self.file.whole()
    }
}

impl Origin for Disk {
    fn disk(&self) -> Option<&Disk> {
        Some(self)
    }

    fn read_once(&self, out: &mut [u8], at: u64) -> Result<()> {
        self.file.read_at(out, at)
    }

    fn way(&self, ranges: &[Range<u64>]) -> Option<Way<'_>> {
        self.direct.way(self.file().file(), ranges)
    }

    fn look(&self, range: Range<u64>) -> Option<Look<'_>> {
        let file = self.file();
        // `Look::check` compares the file with what it was when somebody opened it.
        let is_here = !file.is_far() && file.is_unchanged() && seems_cached(file.file(), &[range]) == Some(true);
        let look = is_here.then(|| file.look()).flatten()?;
        // Once a page was gone, it is never shown again.
        look.check().is_ok().then_some(look)
    }

    fn is_ready(&self, ranges: &[Range<u64>]) -> bool {
        seems_cached(self.file().file(), ranges).unwrap_or(true)
    }
}

/// What to do with blocks of a file.
pub enum Goal<'a> {
    /// Read them into this memory.
    Read(&'a mut [u8]),
    /// The same past the processor's caches, for a part of a large result.
    Past(&'a mut [u8]),
    /// Ask the system to get them ready.
    Ask,
    /// Only note them. Their values go into some memory from this byte on.
    Plan(&'a mut Plan, usize),
}

impl<'a> Goal<'a> {
    /// The same for this part of the memory.
    pub fn part(&mut self, bytes: Range<usize>) -> Goal<'_> {
        match self {
            Goal::Read(out) => Goal::Read(&mut out[bytes]),
            Goal::Past(out) => Goal::Past(&mut out[bytes]),
            Goal::Ask => Goal::Ask,
            Goal::Plan(plan, start) => Goal::Plan(plan, *start + bytes.start),
        }
    }

    /// The memory to read into, for whoever cannot say before what they need.
    pub fn memory(self) -> Option<&'a mut [u8]> {
        match self {
            Goal::Read(out) | Goal::Past(out) => Some(out),
            Goal::Ask => None,
            Goal::Plan(plan, _) => {
                plan.is_complete = false;
                None
            }
        }
    }
}

/// Blocks that one read brings, and where their values go.
pub(crate) struct Together {
    pub range: Range<u64>,
    pub encoding: Encoding,
    /// The byte from which on the memory is that of the blocks.
    pub start: usize,
    pub blocks: Vec<Block>,
}

/// All that somebody needs from one file.
pub struct Plan {
    source: Option<Arc<dyn Origin>>,
    pub(crate) reads: Vec<Together>,
    /// Whether nothing is missing here.
    is_complete: bool,
}

impl Default for Plan {
    fn default() -> Plan {
        Plan {
            source: None,
            reads: Vec::new(),
            is_complete: true,
        }
    }
}

impl Plan {
    /// Note blocks, which are in order. `start` is where the memory begins that they are about.
    pub(crate) fn add(&mut self, source: &Arc<dyn Origin>, encoding: Encoding, start: usize, blocks: Vec<Placed>) {
        let known = self.source.get_or_insert_with(|| source.clone());
        self.is_complete &= Arc::ptr_eq(known, source);
        let mut rest = blocks.into_iter().peekable();
        while let Some((from, end, block)) = rest.next() {
            let (mut range, mut blocks) = (from..end, vec![block]);
            while let Some((_, end, block)) = rest.next_if(|(from, end, _)| is_close(&range, *from, *end)) {
                range.end = range.end.max(end);
                blocks.push(block);
            }
            self.is_complete &= check(&range, source.size()).is_ok();
            self.reads.push(Together {
                range,
                encoding,
                start,
                blocks,
            });
        }
    }
}

/// Fill `out` past the page cache, if that is the best way. Otherwise the result is false, and nothing has happened.
///
/// Each part of `out` has so many bytes, apart from the last one, and is filled by one of the threads. `plan` says what
/// the part with a number needs.
pub fn past_the_cache(
    out: &mut [u8],
    part_bytes: usize,
    threads: usize,
    plan: impl Fn(usize, Goal) -> Result<()>,
) -> Result<bool> {
    if (out.len() as u64) < LEAST {
        return Ok(false);
    }
    let plan = |i: usize| {
        let mut all = Plan::default();
        // What fails here fails again when somebody reads it in the usual way.
        plan(i, Goal::Plan(&mut all, 0)).ok()?;
        all.is_complete.then_some(all)
    };
    // The first part mostly tells whether the page cache has everything, and it takes no time to plan it. Only the
    // request for all parts asks for the way, because that counts how often somebody wants the same.
    let first = plan(0);
    let Some((first, source)) = first.and_then(|first| first.source.clone().map(|source| (first, source))) else {
        return Ok(false);
    };
    let ranges = ranges(slice::from_ref(&first));
    let is_long = ranges.last().map_or(0, |last| last.end - ranges[0].start) >= LEAST;
    if is_long && source.is_ready(&ranges) {
        return Ok(false);
    }
    let count = out.len().div_ceil(part_bytes);
    let plans: Option<Vec<_>> = iter::once(Some(first)).chain((1..count).map(plan)).collect();
    let is_same = |plan: &Plan| plan.source.as_ref().is_none_or(|other| Arc::ptr_eq(other, &source));
    let Some(plans) = plans.filter(|plans| plans.iter().all(is_same)) else {
        return Ok(false);
    };
    let Some(way) = source.way(&self::ranges(&plans)) else {
        return Ok(false);
    };
    steady(&*source, out, |out| {
        let jobs = plans.iter().zip(out.chunks_mut(part_bytes)).map(|(plan, out)| {
            let ranges = plan.reads.iter().map(|read| read.range.clone()).collect();
            ((&*plan.reads, out), ranges)
        });
        way.read_each(
            jobs.collect(),
            threads,
            |(reads, out): (&[Together], &mut [u8]), loaded| fill(reads, loaded.iter().map(Loaded::bytes), out),
        )
    })?;
    Ok(true)
}

/// Put values where they belong, from the bytes that these reads have brought.
pub(crate) fn fill<'a>(reads: &[Together], bytes: impl Iterator<Item = &'a [u8]>, out: &mut [u8]) -> Result<()> {
    for (read, bytes) in reads.iter().zip(bytes) {
        for block in &read.blocks {
            scatter(bytes, read.range.start, block, read.encoding, &mut out[read.start..])?;
        }
    }
    Ok(())
}

fn ranges(plans: &[Plan]) -> Vec<Range<u64>> {
    let all = plans.iter().flat_map(|plan| &plan.reads);
    in_order(all.map(|read| read.range.clone()).collect())
}

/// The same ranges in order, and without overlaps.
pub fn in_order(mut ranges: Vec<Range<u64>>) -> Vec<Range<u64>> {
    ranges.sort_unstable_by_key(|range| range.start);
    ranges.dedup_by(|next, range| {
        let is_one = next.start <= range.end;
        if is_one {
            range.end = range.end.max(next.end);
        }
        is_one
    });
    ranges
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::os::unix::fs::FileExt;
    use std::time::{Duration, Instant};
    use std::{fs, thread};

    use super::*;

    const BYTES: [u8; 10_000] = [7; 10_000];

    /// An open file, and the same one for another program that writes to it.
    fn file(name: &str) -> (Disk, fs::File) {
        let path = std::env::temp_dir().join(format!("gather-{name}-{}", std::process::id()));
        fs::write(&path, BYTES).unwrap();
        let disk = Disk::open(&path).unwrap();
        let other = fs::File::options().write(true).open(&path).unwrap();
        fs::remove_file(path).unwrap();
        (disk, other)
    }

    /// Read everything while something happens in each try, and count them.
    fn read(disk: &Disk, during: impl Fn(usize)) -> (Result<Vec<u8>>, usize) {
        let (mut tries, mut out) = (0, vec![0; BYTES.len()]);
        let done = disk.steady(&mut *out, |out| {
            tries += 1;
            let done = disk.read_once(out, 0);
            during(tries);
            done
        });
        (done.map(|()| out), tries)
    }

    #[test]
    fn whatever_was_read_during_a_change_is_read_again() {
        let (disk, other) = file("again");
        let cut = || other.set_len(100).unwrap();
        let restore = || other.write_all_at(&BYTES[100..], 100).unwrap();
        for _ in 0..5 {
            // The size is the same as before, and so may be the time if the last change was just now.
            let (found, tries) = read(&disk, |i| {
                if i == 1 {
                    cut();
                    restore();
                }
            });
            assert_eq!(found.unwrap(), BYTES);
            assert!((2..=4).contains(&tries), "{tries}");
        }
        // What is gone is an error, and the rest is still there.
        cut();
        assert!(read(&disk, |_| ()).0.is_err());
        let mut start = [0; 100];
        disk.read_at(&mut start, 0).unwrap();
        assert_eq!(start, BYTES[..100]);
        restore();
        assert_eq!(read(&disk, |_| ()).0.unwrap(), BYTES);
        // After a while, nobody can have missed anything.
        thread::sleep(Duration::from_millis(30));
        assert_eq!(read(&disk, |_| ()).1, 1);
    }

    #[test]
    fn a_file_that_changes_all_the_time_is_an_error_unless_the_same_stays_there() {
        let (disk, other) = file("always");
        let (found, _) = read(&disk, |i| other.write_all_at(&[i as u8], 0).unwrap());
        assert!(found.unwrap_err().to_string().contains("all the time"));
        other.write_all_at(&[7], 0).unwrap();
        // Another program makes it longer.
        let end = Cell::new(BYTES.len() as u64);
        let (found, tries) = read(&disk, |_| {
            other.write_all_at(&[8; 50], end.replace(end.get() + 50)).unwrap();
        });
        assert!(found.unwrap() == BYTES && tries >= 3);
    }

    /// The time of the file is that of its beginning, so whoever opens the file meanwhile sees no change later.
    #[test]
    fn a_long_write_is_noticed() {
        const SIZE: usize = 1 << 25;
        let path = std::env::temp_dir().join(format!("gather-long-{}", std::process::id()));
        fs::write(&path, vec![0; SIZE]).unwrap();
        // Nobody reads a new file twice.
        thread::sleep(Duration::from_millis(500));
        let other = fs::File::options().write(true).open(&path).unwrap();
        let (is_done, mut count) = (AtomicBool::new(false), 0);
        thread::scope(|scope| {
            scope.spawn(|| {
                for i in (1..=250).cycle() {
                    if is_done.load(Relaxed) {
                        break;
                    }
                    other.write_all_at(&vec![i; SIZE], 0).unwrap();
                    thread::sleep(Duration::from_millis(60));
                }
            });
            let (start, mut out) = (Instant::now(), vec![0; SIZE]);
            while start.elapsed() < Duration::from_secs(1) {
                let read = Disk::open(&path).and_then(|disk| disk.read_at(&mut out, 0));
                if read.is_ok() {
                    let wrong = out.iter().position(|&byte| byte != out[0]);
                    assert_eq!(wrong, None, "after {count}");
                    count += 1;
                }
            }
            is_done.store(true, Relaxed);
        });
        fs::remove_file(path).unwrap();
        assert!(count > 3, "{count}");
    }
}
