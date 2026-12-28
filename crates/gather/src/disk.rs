//! Files on a disk: what is done when another program writes to one during a read, and the way past the page cache, for
//! whoever reads much that is not in memory. [`bolide_base::direct`] knows when that is the best one.

use std::hash::Hash;
use std::iter;
use std::ops::Range;
use std::path::PathBuf;
use std::slice;
use std::sync::{Arc, Mutex};

use bolide_base::array::Shared;
use bolide_base::direct::{Direct, LEAST, Loaded, Way, seems_cached};
use bolide_base::file::{Bytes, Look, check};
use bolide_base::slow::Timed;
use bolide_base::{Error, File, Result, Source, Version, steady};

use crate::{Block, Encoding, Placed, is_close, scatter};

/// Bytes that can have a way past the page cache.
pub trait Origin: Source {
    /// Read bytes without a look whether they are right. Whoever does this calls [`check`](Origin::check) after the last of
    /// them.
    fn read_once(&self, out: &mut [u8], at: u64) -> Result<()> {
        self.read_at(out, at)
    }

    /// Tell [`steady`] if another program has written to the file since it was opened. Everything that comes from the file
    /// has to be read by then, and must not go anywhere before.
    fn check(&self) -> Result<()> {
        Ok(())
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

/// An open file.
///
/// Each read tells [`steady`] if another program has written to the file since it was opened. So whoever reads does that
/// within `steady`, and opens the file again for the next try, as [`Kept`] does. If a program cuts a file off during a read
/// and writes the bytes again at once, the system can bring zeros for them, and only the times of the file tell.
pub struct Disk {
    file: Timed<File>,
    direct: Direct,
    /// All of them, if the file is short.
    bytes: Option<Vec<u8>>,
}

impl Disk {
    pub fn open(path: impl Into<PathBuf>) -> Result<Disk> {
        // This waits for a write that is under way.
        Ok(Disk::from(File::open(path)?))
    }

    /// Read a short file now, because many small pieces of it are needed. That takes less time than to ask the system for
    /// each of them.
    pub fn with_bytes(mut self) -> Result<Disk> {
        const SHORT: u64 = 1 << 15;
        if self.size() <= SHORT {
            self.bytes = Some(self.read_range(0..self.size())?);
        }
        Ok(self)
    }

    pub fn file(&self) -> &File {
        &self.file.0
    }
}

impl From<File> for Disk {
    fn from(file: File) -> Disk {
        Disk {
            direct: Direct::new(0..file.size()),
            file: Timed(file),
            bytes: None,
        }
    }
}

impl Source for Disk {
    fn size(&self) -> u64 {
        self.file.size()
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        let read = self.read_once(out, at);
        // An error can come from a change too.
        self.check()?;
        read
    }

    fn view(&self, range: Range<u64>) -> Option<&[u8]> {
        self.file.view(range)
    }

    fn prepare(&self, range: Range<u64>) {
        if self.bytes.is_none() {
            self.file.prepare(range);
        }
    }

    fn begin(&self, ranges: &[Range<u64>]) {
        if self.bytes.is_none() {
            self.file.begin(ranges);
        }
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
    fn read_once(&self, out: &mut [u8], at: u64) -> Result<()> {
        let Some(bytes) = &self.bytes else {
            return self.file.read_at(out, at);
        };
        let range = at..at.saturating_add(out.len() as u64);
        check(&range, self.size())?;
        out.copy_from_slice(&bytes[range.start as usize..range.end as usize]);
        Ok(())
    }

    fn check(&self) -> Result<()> {
        self.file().check()
    }

    fn way(&self, ranges: &[Range<u64>]) -> Option<Way<'_>> {
        self.direct.way(self.file().file(), ranges)
    }

    fn look(&self, range: Range<u64>) -> Option<Look<'_>> {
        let file = self.file();
        let is_here = !file.is_far() && file.is_unchanged() && seems_cached(file.file(), &[range]) == Some(true);
        let look = is_here.then(|| file.look()).flatten()?;
        // Once a page was gone, it is never shown again.
        look.check().is_ok().then_some(look)
    }

    fn is_ready(&self, ranges: &[Range<u64>]) -> bool {
        seems_cached(self.file().file(), ranges).unwrap_or(true)
    }
}

/// A file that stays open for many reads, and is opened again when another program has changed it.
pub struct Kept(Mutex<Arc<Disk>>);

impl Kept {
    pub fn new(disk: Disk) -> Kept {
        Kept(Mutex::new(Arc::new(disk)))
    }

    /// Make something of the file, and make it again if another program writes to the file meanwhile.
    /// [`steady`](steady::steady) says when it is right. The last thing that `work` does with the file is to
    /// [`check`](Origin::check) it.
    pub fn steady<T: Hash>(&self, mut work: impl FnMut(&Disk) -> Result<T>) -> Result<T> {
        let mut last: Option<Arc<Disk>> = None;
        steady::steady(|| {
            let mut disk = self.0.lock().unwrap().clone();
            // Another thread may have opened it already.
            if last.as_ref().is_some_and(|last| Arc::ptr_eq(last, &disk)) {
                disk = Arc::new(match Disk::open(disk.file().path()) {
                    // It is still there for whoever has it open.
                    Err(Error::Missing(_)) => Disk::from(disk.file().again()?),
                    disk => disk?,
                });
                *self.0.lock().unwrap() = disk.clone();
            }
            last = Some(disk.clone());
            work(&disk)
        })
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
    let jobs = plans.iter().zip(out.chunks_mut(part_bytes)).map(|(plan, out)| {
        let ranges = plan.reads.iter().map(|read| read.range.clone()).collect();
        ((&*plan.reads, out), ranges)
    });
    let read = way.read_each(
        jobs.collect(),
        threads,
        |(reads, out): (&[Together], &mut [u8]), loaded| fill(reads, loaded.iter().map(Loaded::bytes), out),
    );
    source.check()?;
    read.map(|()| true)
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
    use std::io::{Seek, SeekFrom, Write};
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    use std::time::{Duration, Instant};
    use std::{fs, thread};

    use bolide_base::pool;

    use super::*;

    const BYTES: [u8; 10_000] = [7; 10_000];

    /// A file, and the same one for another program that writes to it.
    fn file(name: &str) -> (Kept, fs::File) {
        let path = std::env::temp_dir().join(format!("gather-{name}-{}", std::process::id()));
        fs::write(&path, BYTES).unwrap();
        let other = fs::File::options().write(true).open(&path).unwrap();
        (Kept::new(Disk::open(path).unwrap()), other)
    }

    fn write(mut file: &fs::File, bytes: &[u8], at: u64) {
        file.seek(SeekFrom::Start(at)).unwrap();
        file.write_all(bytes).unwrap();
    }

    /// Read everything while something happens in each try, and count them.
    fn read(file: &Kept, during: impl Fn(usize)) -> (Result<Vec<u8>>, usize) {
        let mut tries = 0;
        let done = file.steady(|file| {
            tries += 1;
            let mut out = vec![0; BYTES.len()];
            let done = file.read_once(&mut out, 0);
            during(tries);
            file.check()?;
            done.map(|()| out)
        });
        (done, tries)
    }

    #[test]
    fn whatever_was_read_during_a_change_is_read_again() {
        let (file, other) = file("again");
        let cut = || other.set_len(100).unwrap();
        let restore = || write(&other, &BYTES[100..], 100);
        for _ in 0..5 {
            // The size is the same as before, and so may be the time if the last change was just now.
            let (found, tries) = read(&file, |i| {
                if i == 1 {
                    cut();
                    restore();
                }
            });
            assert_eq!(found.unwrap(), BYTES);
            assert!((2..=6).contains(&tries), "{tries}");
        }
        // What is gone is an error, and the rest is still there.
        cut();
        assert!(read(&file, |_| ()).0.is_err());
        let start = file.steady(|file| {
            let mut start = [0; 100];
            file.read_at(&mut start, 0).map(|()| start)
        });
        assert_eq!(start.unwrap(), BYTES[..100]);
        restore();
        assert_eq!(read(&file, |_| ()).0.unwrap(), BYTES);
        // After a while, nobody can have missed anything, and whoever has seen the change has opened the file again.
        thread::sleep(Duration::from_millis(30));
        read(&file, |_| ()).0.unwrap();
        assert_eq!(read(&file, |_| ()).1, 1);
        fs::remove_file(file.0.lock().unwrap().file().path()).unwrap();
    }

    #[test]
    fn a_file_that_changes_all_the_time_is_an_error_unless_the_same_stays_there() {
        let (file, other) = file("always");
        let (found, _) = read(&file, |i| write(&other, &[i as u8], 0));
        assert!(found.unwrap_err().to_string().contains("all the time"));
        write(&other, &[7], 0);
        // Another program makes it longer.
        let end = Cell::new(BYTES.len() as u64);
        let (found, tries) = read(&file, |_| {
            write(&other, &[8; 50], end.replace(end.get() + 50));
        });
        assert!(found.unwrap() == BYTES && tries >= 3);
        fs::remove_file(file.0.lock().unwrap().file().path()).unwrap();
    }

    /// Each part is right on its own, but all of them have to be from the same version.
    #[test]
    fn parts_that_several_threads_read_belong_together() {
        const SIZE: usize = 1 << 25;
        let path = std::env::temp_dir().join(format!("gather-long-{}", std::process::id()));
        fs::write(&path, vec![0; SIZE]).unwrap();
        let other = fs::File::options().write(true).open(&path).unwrap();
        let file = Kept::new(Disk::open(&path).unwrap());
        let (is_done, mut count) = (AtomicBool::new(false), 0);
        thread::scope(|scope| {
            scope.spawn(|| {
                for i in (1..=250).cycle() {
                    if is_done.load(Relaxed) {
                        break;
                    }
                    write(&other, &vec![i; SIZE], 0);
                    thread::sleep(Duration::from_millis(60));
                }
            });
            let (start, mut out) = (Instant::now(), vec![0; SIZE]);
            while start.elapsed() < Duration::from_secs(1) {
                let read = file.steady(|file| {
                    let parts = out.chunks_mut(SIZE / 64).enumerate().collect();
                    pool::run_each(parts, 4, |(i, out)| file.read_at(out, (i * SIZE / 64) as u64))?;
                    Ok(steady::filled(&out))
                });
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
