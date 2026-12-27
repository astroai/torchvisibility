//! The way past the page cache, for whoever reads much of a file that is not in memory. [`bolide_base::direct`] knows
//! when that is the best one.

use std::iter;
use std::ops::Range;
use std::path::PathBuf;
use std::slice;
use std::sync::Arc;

use bolide_base::array::Shared;
use bolide_base::direct::{Direct, LEAST, Loaded, Way, seems_cached};
use bolide_base::file::{Look, check};
use bolide_base::slow::Timed;
use bolide_base::{File, Result, Source, Version};

use crate::{Block, Encoding, Placed, is_close, scatter};

/// Bytes that can have a way past the page cache.
pub trait Origin: Source {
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

/// An open file, whose reads are watched.
pub struct Disk {
    file: Timed<File>,
    direct: Direct,
}

impl Disk {
    pub fn open(path: impl Into<PathBuf>) -> Result<Disk> {
        let file = File::open(path)?;
        Ok(Disk {
            direct: Direct::new(0..file.size()),
            file: Timed(file),
        })
    }

    pub fn file(&self) -> &File {
        &self.file.0
    }
}

impl Source for Disk {
    fn size(&self) -> u64 {
        self.file.size()
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        self.file.read_at(out, at)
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
    fn way(&self, ranges: &[Range<u64>]) -> Option<Way<'_>> {
        self.direct.way(self.file().file(), ranges)
    }

    fn look(&self, range: Range<u64>) -> Option<Look<'_>> {
        let file = self.file();
        let is_here = !file.is_far() && seems_cached(file.file(), &[range]) == Some(true);
        is_here.then(|| file.look()).flatten()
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
    let jobs = plans.into_iter().zip(out.chunks_mut(part_bytes)).map(|(plan, out)| {
        let ranges = plan.reads.iter().map(|read| read.range.clone()).collect();
        ((plan.reads, out), ranges)
    });
    way.read_each(
        jobs.collect(),
        threads,
        |(reads, out): (Vec<Together>, &mut [u8]), loaded| fill(&reads, loaded.iter().map(Loaded::bytes), out),
    )?;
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
