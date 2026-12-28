//! Reads many small pieces of a file into one piece of memory, with as few and as short reads as make sense.
//!
//! Somebody who knows a format says where its values are: [`Block`]s of a file that repeat at fixed distances, as they
//! do in tiles and chunks. How they are read does not depend on the format, and is decided here.

mod disk;

use std::ops::Range;
use std::sync::Arc;
use std::thread;

use bolide_base::file::check;
use bolide_base::slow::{Soon, Together, WINDOW, is_slow};
use bolide_base::{Error, Result, Source, pool, stores};
pub use disk::{Disk, Goal, Kept, Origin, Plan, in_order, past_the_cache};
use smallvec::{SmallVec, smallvec};

/// The most bytes that are read at once. What happens to them next should find them in the processor's cache.
const LONGEST: u64 = 1 << 19;
/// A longer piece becomes several, so that a slow disk can be asked for one after the other.
const LONG: u64 = 1 << 23;
/// Pieces of this length are read straight to where they belong.
const DIRECT: u64 = 1 << 13;
/// Where a range of this length has gaps, it is not read. The system shows it, if it is in memory. For less, that takes
/// longer than to copy everything.
const SHOWN: u64 = 1 << 16;
/// What is between two pieces is read as well when they are closer than this, because one more read takes as long as
/// so many bytes.
const GAP: u64 = 1 << 14;
/// A slow disk is asked for pieces together that are closer than this, until they are so long.
const FAR_GAP: u64 = 1 << 18;
const QUESTION: u64 = 1 << 18;
/// So many blocks are looked at together, or more if that gives a slow disk enough to do.
const MOST_BLOCKS: usize = 1 << 12;
const MOST_SLOW_BLOCKS: usize = 1 << 15;

/// How a value is written in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// So many bytes, in the order of this machine, or in the other one, for every word of so many bytes.
    Plain { size: usize, swapped: Option<usize> },
    /// A bit, the lowest one of a byte first. In memory it takes a byte.
    Bits,
}

impl Encoding {
    pub fn size(self) -> usize {
        match self {
            Encoding::Plain { size, .. } => size,
            Encoding::Bits => 1,
        }
    }

    /// The bytes in the file that hold the values from `first` on.
    fn bytes(self, first: u64, n: u64) -> (u64, u64) {
        match self {
            Encoding::Plain { size, .. } => (first * size as u64, (first + n) * size as u64),
            Encoding::Bits => (first / 8, (first + n).div_ceil(8)),
        }
    }
}

/// Something that repeats `count` times, so many values apart in the file, and in memory.
#[derive(Clone, Copy, Debug)]
pub struct Repeat {
    pub count: usize,
    pub from: u64,
    pub to: usize,
}

/// `run` values in a row, and how they repeat, with the shortest distance first.
#[derive(Clone, Debug)]
pub struct Block {
    /// The byte of the file from which values are counted.
    pub base: u64,
    /// The first value after that.
    pub from: u64,
    /// The first value in memory.
    pub to: usize,
    pub run: usize,
    pub repeats: SmallVec<[Repeat; 3]>,
}

impl Block {
    /// A block without repeats.
    pub fn run(base: u64, from: u64, to: usize, run: usize) -> Block {
        Block {
            base,
            from,
            to,
            run,
            repeats: SmallVec::new(),
        }
    }

    /// Repeat everything so far. What follows directly, in the file and in memory, makes the run longer instead.
    pub fn repeat(&mut self, count: usize, from: u64, to: usize) {
        if count == 1 {
            return;
        }
        match self.repeats.last_mut() {
            None if from == self.run as u64 && to == self.run => self.run *= count,
            Some(last) if last.from * last.count as u64 == from && last.to * last.count == to => last.count *= count,
            _ => self.repeats.push(Repeat { count, from, to }),
        }
    }

    /// Whether the other one is the next step of the same repeat, or can be the first step of a new one.
    fn goes_on_with(&self, next: &Block) -> bool {
        self.run == next.run
            && self.base == next.base
            && next.repeats.is_empty()
            && match self.repeats[..] {
                [] => next.from >= self.from + self.run as u64 && next.to >= self.to + self.run,
                [Repeat { count, from, to }] => {
                    next.from == self.from + count as u64 * from && next.to == self.to + count * to
                }
                _ => false,
            }
    }

    fn go_on_with(&mut self, next: &Block) {
        match self.repeats.first_mut() {
            Some(repeat) => repeat.count += 1,
            None => self.repeats.push(Repeat {
                count: 2,
                from: next.from - self.from,
                to: next.to - self.to,
            }),
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.repeats.iter().fold(self.run, |all, repeat| all * repeat.count)
    }

    /// Values from the first to the last one, with everything in between.
    fn extent(&self) -> u64 {
        self.run as u64
            + self
                .repeats
                .iter()
                .map(|repeat| (repeat.count as u64 - 1) * repeat.from)
                .sum::<u64>()
    }
}

/// A block, with its first byte in the file and the one behind its last.
type Placed = (u64, u64, Block);

/// Collects blocks and reads them.
pub struct Gather<'a> {
    source: &'a Arc<dyn Origin>,
    encoding: Encoding,
    goal: Goal<'a>,
    /// Blocks that are read together soon.
    blocks: Vec<Placed>,
    scratch: Vec<u8>,
}

impl<'a> Gather<'a> {
    pub fn new(source: &'a Arc<dyn Origin>, encoding: Encoding, goal: Goal<'a>) -> Self {
        Gather {
            source,
            encoding,
            goal,
            blocks: Vec::new(),
            scratch: Vec::new(),
        }
    }

    pub fn add(&mut self, mut block: Block) -> Result<()> {
        if block.run == 0 || block.repeats.iter().any(|repeat| repeat.count == 0) {
            return Ok(());
        }
        if let Some((start, end, last)) = self.blocks.last_mut() {
            // The next tile often goes on where the last one ended.
            let is_next = last.repeats.is_empty() && block.repeats.is_empty() && last.to + last.run == block.to;
            if let Encoding::Plain { size, .. } = self.encoding
                && is_next
                && *end - *start < LONG
                && *end == block.base + block.from * size as u64
            {
                last.run += block.run;
                *end += (block.run * size) as u64;
                return Ok(());
            }
            // Rows of a table often alternate with others in the same way for a long time.
            if last.goes_on_with(&block) {
                let next = block.base + self.encoding.bytes(block.from, block.run as u64).1;
                if next <= end.saturating_add(GAP) && next - *start <= LONGEST {
                    last.go_on_with(&block);
                    *end = next;
                    return Ok(());
                }
            }
        }
        let extent = block.extent();
        let (start, end) = self.encoding.bytes(block.from, extent);
        if let Some(widest) = block.repeats.last().copied() {
            // Between two steps can be much that nobody wants. Then every step is a read of its own.
            let inner = extent - (widest.count as u64 - 1) * widest.from;
            let is_sparse = self.encoding.bytes(0, widest.from.saturating_sub(inner)).1 > GAP;
            let steps = if is_sparse {
                1
            } else {
                (LONGEST / self.encoding.bytes(0, widest.from).1.max(1)).max(1)
            };
            if is_sparse || end - start > LONGEST && steps < widest.count as u64 {
                block.repeats.pop();
                for first in (0..widest.count).step_by(steps as usize) {
                    let mut part = block.clone();
                    part.from += first as u64 * widest.from;
                    part.to += first * widest.to;
                    part.repeat((steps as usize).min(widest.count - first), widest.from, widest.to);
                    self.add(part)?;
                }
                return Ok(());
            }
        }
        let most = match self.encoding {
            Encoding::Plain { size, .. } => (LONG as usize / size.max(1)).max(1),
            // Without the last byte, because the first and the last one can be shared with other runs.
            Encoding::Bits => (LONGEST as usize - 1) * 8,
        };
        if block.repeats.is_empty() && block.run > most {
            for first in (0..block.run).step_by(most) {
                let run = most.min(block.run - first);
                self.add(Block::run(block.base, block.from + first as u64, block.to + first, run))?;
            }
            return Ok(());
        }
        self.blocks.push((block.base + start, block.base + end, block));
        let n = self.blocks.len();
        if n.is_multiple_of(MOST_BLOCKS) && (n >= MOST_SLOW_BLOCKS || !is_slow()) {
            return self.flush();
        }
        Ok(())
    }

    /// Read what is left. Nothing is complete before that.
    pub fn finish(mut self) -> Result<()> {
        self.flush()
    }

    fn flush(&mut self) -> Result<()> {
        let mut blocks = std::mem::take(&mut self.blocks);
        if !blocks.is_sorted_by_key(|block| block.0) {
            blocks.sort_by_key(|block| block.0);
        }
        let (out, is_past) = match &mut self.goal {
            Goal::Read(out) => (&mut **out, false),
            Goal::Past(out) => (&mut **out, true),
            Goal::Ask => {
                self.ask(&blocks);
                return Ok(());
            }
            Goal::Plan(plan, start) => {
                plan.add(self.source, self.encoding, *start, blocks);
                return Ok(());
            }
        };
        let (source, encoding, scratch) = (self.source, self.encoding, &mut self.scratch);
        let read = read(&**source, encoding, &blocks, out, is_past, scratch);
        source.check()?;
        read?;
        blocks.clear();
        self.blocks = blocks;
        Ok(())
    }

    fn ask(&self, blocks: &[Placed]) {
        let mut together = Together::new(|range| self.source.prepare(range));
        let mut left = WINDOW;
        for (_, range) in questions(blocks) {
            left = left.saturating_sub(range.end - range.start);
            together.add(range);
            if left == 0 {
                break;
            }
        }
        together.finish();
    }
}

/// Read blocks, which are in order, into `out`.
fn read(
    source: &dyn Origin,
    encoding: Encoding,
    blocks: &[Placed],
    out: &mut [u8],
    is_past: bool,
    scratch: &mut Vec<u8>,
) -> Result<()> {
    let questions = questions(blocks);
    let bytes = questions.iter().map(|(_, range)| range.end - range.start).sum();
    let ranges = |i: usize, each: &mut dyn FnMut(Range<u64>)| each(questions[i].1.clone());
    let span = blocks.first().zip(blocks.last()).map(|(first, last)| first.0..last.1);
    let span = span.filter(|span| span.end - span.start >= SHOWN && !is_slow());
    let look = span.and_then(|span| source.look(span));
    let soon = Soon::of_copies(source, questions.len(), bytes, &ranges);
    let (mut i, mut question) = (0, 0);
    while let Some(&(start, end, ref first)) = blocks.get(i) {
        check(&(start..end), source.size())?;
        while questions.get(question + 1).is_some_and(|next| next.0 <= i) {
            question += 1;
        }
        soon.ask(question);
        if let Encoding::Plain { size, swapped } = encoding
            && first.repeats.is_empty()
            && end - start >= DIRECT
        {
            let to = first.to * size..(first.to + first.run) * size;
            let (out, mut at) = (out.get_mut(to).ok_or_else(outside)?, start);
            if let (true, Some(look)) = (is_past, &look) {
                copy_past(&look.bytes()[start as usize..end as usize], swapped, out);
                i += 1;
                continue;
            }
            for part in out.chunks_mut(LONGEST as usize) {
                source.read_once(part, at)?;
                swap(part, swapped);
                at += part.len() as u64;
            }
            i += 1;
            continue;
        }
        let (mut n, mut range) = (1, start..end);
        for (next, next_end, _) in &blocks[i + 1..] {
            if !is_close(&range, *next, *next_end) {
                break;
            }
            range.end = range.end.max(*next_end);
            n += 1;
        }
        let length = check(&range, source.size())?;
        let bytes = match &look {
            Some(look) if length as u64 >= SHOWN => &look.bytes()[start as usize..range.end as usize],
            _ => {
                if scratch.len() < length {
                    scratch.resize(length, 0);
                }
                source.read_once(&mut scratch[..length], start)?;
                &scratch[..length]
            }
        };
        for (_, _, block) in &blocks[i..i + n] {
            scatter(bytes, start, block, encoding, out)?;
        }
        i += n;
    }
    if let Some(look) = look {
        look.check()?;
    }
    Ok(())
}

/// Whether one read should bring this range and the next block, because the gap between them is short, and both together
/// are not too long.
fn is_close(range: &Range<u64>, start: u64, end: u64) -> bool {
    start <= range.end.saturating_add(GAP) && end.max(range.end) - range.start <= LONGEST
}

/// What a slow disk is asked for, and which block is the first one of each question. Blocks can be a few bytes long, and
/// one question for each of them would be too many.
fn questions(blocks: &[Placed]) -> SmallVec<[(usize, Range<u64>); 2]> {
    let mut questions: SmallVec<[(usize, Range<u64>); 2]> = SmallVec::new();
    for (i, &(start, end, _)) in blocks.iter().enumerate() {
        let mut from = start;
        if let Some((_, last)) = questions.last_mut() {
            if last.end - last.start < QUESTION && start <= last.end.saturating_add(FAR_GAP) {
                last.end = last.end.max(end);
                continue;
            }
            // Short gaps are read as well.
            if start <= last.end.saturating_add(GAP) {
                from = start.min(last.end);
            }
        }
        questions.push((i, from..end));
    }
    questions
}

/// Calls `read` with each part, on several threads and in order. While reads are slow, `ask` gets the numbers of parts
/// that come soon, and gives the system a hint. Every part is about so many bytes of a file.
pub fn each_part<T: Send>(
    parts: Vec<T>,
    bytes: usize,
    threads: usize,
    ask: impl Fn(usize) + Sync,
    read: impl Fn(T) -> Result<()> + Sync,
) -> Result<()> {
    let soon = Soon::of_each(parts.len(), (parts.len() as u64).saturating_mul(bytes as u64), &ask);
    pool::run_each(parts.into_iter().enumerate().collect(), threads, |(i, part)| {
        soon.ask(i);
        read(part)
    })
}

/// Runs `work` while another thread asks for files that are needed soon. On some storage that takes as long as to read
/// them, even with many questions at once. Without another thread, nobody asks.
pub fn meanwhile<T>(ask: impl FnOnce() + Send, work: impl FnOnce() -> T) -> T {
    thread::scope(|scope| {
        let _ = thread::Builder::new().spawn_scoped(scope, ask);
        work()
    })
}

fn outside() -> Error {
    Error::File("a tile does not fit to the shape of its cells".into())
}

/// Copy a block from `bytes`, which start at the byte `start` of the file, to where it belongs.
pub fn scatter(bytes: &[u8], start: u64, block: &Block, encoding: Encoding, out: &mut [u8]) -> Result<()> {
    let Some((inner, outer)) = block.repeats.split_first() else {
        return scatter_run(bytes, start, block, encoding, out);
    };
    // Counts through the outer repeats like an odometer.
    let mut place: SmallVec<[usize; 4]> = smallvec![0; outer.len()];
    loop {
        let steps = || place.iter().zip(outer);
        let from = block.from + steps().map(|(&i, repeat)| i as u64 * repeat.from).sum::<u64>();
        let to = block.to + steps().map(|(&i, repeat)| i * repeat.to).sum::<usize>();
        match encoding {
            Encoding::Plain { size, swapped } => {
                let from = (block.base + from * size as u64)
                    .checked_sub(start)
                    .ok_or_else(outside)? as usize;
                let bytes = bytes.get(from..).ok_or_else(outside)?;
                let out = out.get_mut(to * size..).ok_or_else(outside)?;
                let steps = (inner.count, inner.from as usize * size, inner.to * size);
                copy(bytes, out, block.run * size, steps).ok_or_else(outside)?;
                if swapped.is_some() {
                    for i in 0..inner.count {
                        swap(&mut out[i * steps.2..][..block.run * size], swapped);
                    }
                }
            }
            Encoding::Bits => {
                let base = block.base.checked_sub(start);
                for i in 0..inner.count {
                    let bit = from + i as u64 * inner.from;
                    // The base can be in front of the bytes that were read.
                    let byte = match base {
                        Some(base) => base + bit / 8,
                        None => (bit / 8).checked_sub(start - block.base).ok_or_else(outside)?,
                    };
                    let bytes = bytes.get(byte as usize..).ok_or_else(outside)?;
                    let out = out
                        .get_mut(to + i * inner.to..)
                        .and_then(|out| out.get_mut(..block.run));
                    unpack_bits(bytes, (bit % 8) as u32, out.ok_or_else(outside)?).ok_or_else(outside)?;
                }
            }
        }
        let mut axis = 0;
        loop {
            if axis == outer.len() {
                return Ok(());
            }
            place[axis] += 1;
            if place[axis] < outer[axis].count {
                break;
            }
            place[axis] = 0;
            axis += 1;
        }
    }
}

/// The same for a block without repeats.
fn scatter_run(bytes: &[u8], start: u64, block: &Block, encoding: Encoding, out: &mut [u8]) -> Result<()> {
    let (first, end) = encoding.bytes(block.from, block.run as u64);
    let place = |byte: u64| (block.base + byte).checked_sub(start).map(|byte| byte as usize);
    let bytes = place(first)
        .zip(place(end))
        .and_then(|(first, end)| bytes.get(first..end));
    let size = encoding.size();
    let out = out.get_mut(block.to * size..(block.to + block.run) * size);
    let (bytes, out) = bytes.zip(out).ok_or_else(outside)?;
    match encoding {
        Encoding::Plain { swapped, .. } => {
            out.copy_from_slice(bytes);
            swap(out, swapped);
        }
        Encoding::Bits => unpack_bits(bytes, (block.from % 8) as u32, out).ok_or_else(outside)?,
    }
    Ok(())
}

/// Copy bytes to a part of a large result, past the processor's caches.
fn copy_past(mut bytes: &[u8], swapped: Option<usize>, out: &mut [u8]) {
    if swapped.is_none() {
        return stores::copy(bytes, out);
    }
    stores::fill(out, |out| {
        let (now, later) = bytes.split_at(out.len());
        out.copy_from_slice(now);
        swap(out, swapped);
        bytes = later;
    });
}

/// Copy `count` pieces of `length` bytes that are `from` and `to` bytes apart.
fn copy(bytes: &[u8], out: &mut [u8], length: usize, steps: (usize, usize, usize)) -> Option<()> {
    match length {
        1 => copy_short::<1>(bytes, out, steps),
        2 => copy_short::<2>(bytes, out, steps),
        4 => copy_short::<4>(bytes, out, steps),
        8 => copy_short::<8>(bytes, out, steps),
        16 => copy_short::<16>(bytes, out, steps),
        32 => copy_short::<32>(bytes, out, steps),
        _ => {
            for i in 0..steps.0 {
                out.get_mut(i * steps.2..)?
                    .get_mut(..length)?
                    .copy_from_slice(bytes.get(i * steps.1..)?.get(..length)?);
            }
            Some(())
        }
    }
}

/// The same for a length that the compiler knows, which turns every copy into one or two instructions.
fn copy_short<const N: usize>(bytes: &[u8], out: &mut [u8], (count, from, to): (usize, usize, usize)) -> Option<()> {
    for i in 0..count {
        let piece: &[u8; N] = bytes.get(i * from..)?.first_chunk()?;
        *out.get_mut(i * to..)?.first_chunk_mut()? = *piece;
    }
    Some(())
}

/// Write each piece of `size` bytes `n` times.
pub fn repeat(from: &[u8], size: usize, n: usize, out: &mut [u8]) {
    match size {
        1 => repeat_short::<1>(from, n, out),
        2 => repeat_short::<2>(from, n, out),
        4 => repeat_short::<4>(from, n, out),
        8 => repeat_short::<8>(from, n, out),
        16 => repeat_short::<16>(from, n, out),
        _ => {
            for (piece, out) in from.chunks(size).zip(out.chunks_mut(size * n)) {
                out.chunks_mut(size).for_each(|out| out.copy_from_slice(piece));
            }
        }
    }
}

/// The same for a size that the compiler knows. A few of these take less time than a call to copy them.
fn repeat_short<const N: usize>(from: &[u8], n: usize, out: &mut [u8]) {
    const FEW: usize = 256;
    let (from, out) = (from.as_chunks::<N>().0, out.as_chunks_mut::<N>().0);
    for (piece, out) in from.iter().zip(out.chunks_mut(n)) {
        let mut done = out.len().min(FEW / N);
        out[..done].fill(*piece);
        // What is there is copied as a whole, which soon is a lot at once.
        while done < out.len() {
            let more = done.min(out.len() - done);
            out.copy_within(..more, done);
            done += more;
        }
    }
}

/// Turn the bytes of every word around.
pub fn swap(bytes: &mut [u8], word: Option<usize>) {
    macro_rules! turn {
        ($type:ty) => {
            for word in bytes.as_chunks_mut().0 {
                *word = <$type>::from_ne_bytes(*word).swap_bytes().to_ne_bytes();
            }
        };
    }
    match word {
        Some(2) => turn!(u16),
        Some(4) => turn!(u32),
        Some(8) => turn!(u64),
        _ => (),
    }
}

/// What the eight bits of a byte look like as bytes.
const BYTES_OF_BITS: [[u8; 8]; 256] = {
    let mut table = [[0; 8]; 256];
    let mut i = 0;
    while i < 256 * 8 {
        table[i / 8][i % 8] = ((i / 8) >> (i % 8) & 1) as u8;
        i += 1;
    }
    table
};

/// One byte for every bit, from the bit `first` of the first byte on.
pub fn unpack_bits(bytes: &[u8], first: u32, out: &mut [u8]) -> Option<()> {
    let bytes = bytes.get(..(first as usize + out.len()).div_ceil(8))?;
    let (whole, rest) = out.as_chunks_mut::<8>();
    if first == 0 {
        for (out, &byte) in whole.iter_mut().zip(bytes) {
            *out = BYTES_OF_BITS[byte as usize];
        }
    } else {
        for (out, pair) in whole.iter_mut().zip(bytes.windows(2)) {
            *out = BYTES_OF_BITS[(u16::from_le_bytes([pair[0], pair[1]]) >> first) as usize & 255];
        }
    }
    let done = whole.len() * 8 + first as usize;
    for (i, out) in rest.iter_mut().enumerate() {
        *out = bytes[(done + i) / 8] >> ((done + i) % 8) & 1;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use bolide_base::slow::{expect_very_slow, timed};

    use super::*;

    struct Memory(Vec<u8>);

    impl Origin for Memory {}
    impl Origin for Far {}

    impl Source for Memory {
        fn size(&self) -> u64 {
            self.0.len() as u64
        }
        fn read_at(&self, out: &mut [u8], offset: u64) -> Result<()> {
            out.copy_from_slice(&self.0[offset as usize..][..out.len()]);
            Ok(())
        }
    }

    /// A small generator of numbers, so that the tests need no other crate.
    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as usize % n
        }
    }

    /// A long file that nobody reads before it was asked for the same bytes.
    #[derive(Default)]
    struct Far(Mutex<Vec<Range<u64>>>);

    impl Source for Far {
        fn size(&self) -> u64 {
            1 << 40
        }
        fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
            let (asked, end) = (self.0.lock().unwrap(), at + out.len() as u64);
            let is_known = |at: u64| asked.iter().any(|range| range.contains(&at));
            // Where one question ends, the next one goes on.
            let ends = asked
                .iter()
                .map(|range| range.end)
                .filter(|at| (at + 1..end).contains(at));
            assert!(
                is_known(at) && is_known(end - 1) && ends.into_iter().all(is_known),
                "{at}..{end}"
            );
            Ok(())
        }
        fn prepare(&self, range: Range<u64>) {
            self.0.lock().unwrap().push(range);
        }
    }

    #[test]
    fn a_slow_disk_is_asked_first_and_with_few_questions() {
        let encoding = Encoding::Plain { size: 1, swapped: None };
        // How many pieces, how long and how far apart they are, and how many questions that makes at most.
        for (count, run, step, most) in [
            (20_000, 500, 2300, 20),
            (5000, 100, 15_000, 20),
            (300, 100_000, 110_000, 20),
            (100, 700_000, 1 << 20, 100),
            (1, 50_000_000, 0, 10),
        ] {
            expect_very_slow();
            let (file, mut out) = (Arc::new(Far::default()), vec![0; count * run]);
            let source: Arc<dyn Origin> = file.clone();
            let mut gather = Gather::new(&source, encoding, Goal::Read(&mut out));
            (0..count).for_each(|i| gather.add(Block::run(0, (i * step) as u64, i * run, run)).unwrap());
            gather.finish().unwrap();
            let n = file.0.lock().unwrap().len();
            assert!(n <= most, "{n} questions for {count} pieces");
        }
    }

    /// The values that a block names, and their places in memory.
    fn named(block: &Block, encoding: Encoding, bytes: &[u8]) -> Vec<(usize, Vec<u8>)> {
        let mut places = vec![(block.from as usize, block.to)];
        for repeat in block.repeats.iter().rev() {
            let step = |&(from, to): &(usize, usize)| {
                (0..repeat.count).map(move |i| (from + i * repeat.from as usize, to + i * repeat.to))
            };
            places = places.iter().flat_map(step).collect();
        }
        let base = block.base as usize;
        let value = |from: usize| match encoding {
            Encoding::Bits => vec![bytes[base + from / 8] >> (from % 8) & 1],
            Encoding::Plain { size, swapped } => {
                let mut value = bytes[base + from * size..][..size].to_vec();
                value.chunks_mut(swapped.unwrap_or(1)).for_each(<[u8]>::reverse);
                value
            }
        };
        let values = places
            .iter()
            .flat_map(|&(from, to)| (0..block.run).map(move |i| (from + i, to + i)));
        values.map(|(from, to)| (to, value(from))).collect()
    }

    #[test]
    fn rows_that_alternate_with_others_are_one_block() {
        let source: Arc<dyn Origin> = Arc::new(Memory((0..240_000).map(|i| (i % 251) as u8).collect()));
        let encoding = Encoding::Plain { size: 1, swapped: None };
        let mut out = vec![0; 60_000];
        let mut gather = Gather::new(&source, encoding, Goal::Read(&mut out));
        for i in 0..10_000 {
            gather.add(Block::run(0, i as u64 * 24, i * 6, 6)).unwrap();
        }
        assert_eq!(gather.blocks.len(), 1);
        gather.finish().unwrap();
        assert!(
            out.iter()
                .enumerate()
                .all(|(i, value)| usize::from(*value) == (i / 6 * 24 + i % 6) % 251)
        );
    }

    #[test]
    fn repeated_pieces_are_the_same_everywhere() {
        let from: Vec<u8> = (0..240).collect();
        for size in [1, 2, 3, 4, 8, 12, 16, 20, 24] {
            for n in [1, 2, 3, 7, 16, 33, 100, 255, 256, 257, 700] {
                let mut out = vec![0; from.len() * n];
                repeat(&from, size, n, &mut out);
                let wanted = from.chunks(size).flat_map(|piece| piece.repeat(n));
                assert!(out.into_iter().eq(wanted), "{size} bytes, {n} times");
            }
        }
    }

    #[test]
    fn any_blocks_give_the_values_that_they_name() {
        let mut random = Random(1);
        let memory = Arc::new(Memory((0..3 << 20).map(|_| random.below(256) as u8).collect()));
        let (bytes, source): (_, Arc<dyn Origin>) = (&memory.0, memory.clone());
        let path = std::env::temp_dir().join(format!("gather-{}", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let disk: Arc<dyn Origin> = Arc::new(Disk::open(&path).unwrap());
        assert!(disk.look(0..disk.size()).is_some());
        let encodings = [
            Encoding::Bits,
            Encoding::Plain { size: 1, swapped: None },
            Encoding::Plain {
                size: 4,
                swapped: Some(4),
            },
            Encoding::Plain {
                size: 8,
                swapped: Some(4),
            },
            Encoding::Plain { size: 8, swapped: None },
            Encoding::Plain {
                size: 16,
                swapped: Some(8),
            },
        ];
        for round in 0..200 {
            let encoding = encodings[random.below(encodings.len())];
            // Asking for bytes changes nothing about them. Once nobody expects a slow disk any more, the system shows the
            // file, and nothing is asked.
            match round < 100 {
                true => expect_very_slow(),
                false => {
                    while is_slow() {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                        // Quick reads count.
                        timed(0, || Ok(())).unwrap();
                    }
                }
            }
            let values = bytes.len() * if encoding == Encoding::Bits { 8 } else { 1 } / encoding.size();
            let (mut wanted, mut to) = (Vec::new(), 0);
            let mut blocks = Vec::new();
            // Some blocks come again a few times, always as far away.
            let (mut same, mut last) = (0, Block::run(0, 0, 0, 0));
            for _ in 0..1 + random.below(60) {
                if same > 0 {
                    same -= 1;
                    let step = (last.extent() + last.run as u64 * 3) as usize;
                    if last.from as usize + step + (last.extent() as usize) < values - 64 {
                        last.from += step as u64;
                        last.to = to;
                        wanted.extend(named(&last, encoding, bytes));
                        to += last.len();
                        blocks.push(last.clone());
                    }
                    continue;
                }
                let long = if random.below(8) == 0 { 30_000 } else { 50 };
                let mut block = Block::run(0, 0, to, 1 + random.below(long));
                let mut size = block.run;
                for _ in 0..random.below(4) {
                    let (count, apart) = (1 + random.below(12), 1 + random.below(3));
                    block.repeat(count, block.extent() * apart as u64, size);
                    size *= count;
                }
                let extent = block.extent() as usize;
                if extent >= values - 64 {
                    continue;
                }
                block.from = random.below(values - extent - 64) as u64;
                if encoding == Encoding::Bits || random.below(2) == 0 {
                    block.base = random.below(8) as u64;
                }
                wanted.extend(named(&block, encoding, bytes));
                to += size;
                (same, last) = (random.below(3) * random.below(30), block.clone());
                blocks.push(block);
            }
            let mut out = vec![0; to * encoding.size()];
            let mut gather = Gather::new(&source, encoding, Goal::Read(&mut out));
            blocks.iter().for_each(|block| gather.add(block.clone()).unwrap());
            gather.finish().unwrap();
            assert_eq!(wanted.len(), to);
            // The same from a file that the system shows, also past the caches.
            let mut shown = [vec![0; out.len()], vec![0; out.len()]];
            let [near, past] = &mut shown;
            for goal in [Goal::Read(near), Goal::Past(past)] {
                let mut gather = Gather::new(&disk, encoding, goal);
                blocks.iter().for_each(|block| gather.add(block.clone()).unwrap());
                gather.finish().unwrap();
            }
            assert!(shown.iter().all(|shown| *shown == out), "round {round}");
            // The same when somebody first makes a plan.
            let (mut plan, mut again) = (Plan::default(), vec![0; 5 + out.len()]);
            let mut gather = Gather::new(&source, encoding, Goal::Plan(&mut plan, 5));
            blocks.into_iter().for_each(|block| gather.add(block).unwrap());
            gather.finish().unwrap();
            let loaded = plan
                .reads
                .iter()
                .map(|read| &bytes[read.range.start as usize..read.range.end as usize]);
            disk::fill(&plan.reads, loaded, &mut again).unwrap();
            assert_eq!(again[5..], out);
            for (to, value) in wanted {
                assert_eq!(
                    out[to * value.len()..][..value.len()],
                    value,
                    "round {round}, {encoding:?}, value {to}"
                );
            }
        }
        std::fs::remove_file(&path).unwrap();
    }
}
