//! Reads many small pieces of a file into one piece of memory, with as few and as short reads as make sense.
//!
//! Somebody who knows a format says where its values are: [`Block`]s of a file that repeat at fixed distances, as they
//! do in tiles and chunks. How they are read does not depend on the format, and is decided here.

mod slow;

use bolide_base::file::check;
use bolide_base::{Error, Result, Source};
use smallvec::{SmallVec, smallvec};

use slow::Ahead;
pub use slow::{WINDOW, ask_each, each_part, expect_far, is_far, is_slow, read, read_range};

/// The most bytes that are read at once. What happens to them next should find them in the processor's cache.
const LONGEST: u64 = 1 << 19;
/// Pieces of this length are read straight to where they belong.
const DIRECT: u64 = 1 << 13;
/// What is between two pieces is read as well when they are closer than this, because one more read takes as long as
/// so many bytes.
const GAP: u64 = 1 << 14;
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

/// Collects blocks and reads them.
pub struct Gather<'a> {
    source: &'a dyn Source,
    encoding: Encoding,
    out: Option<&'a mut [u8]>,
    /// Blocks that are read together soon, with their bytes in the file.
    blocks: Vec<(u64, u64, Block)>,
    scratch: Vec<u8>,
}

impl<'a> Gather<'a> {
    /// Without memory for the values, it only asks the system to get them ready.
    pub fn new(source: &'a dyn Source, encoding: Encoding, out: Option<&'a mut [u8]>) -> Self {
        Gather {
            source,
            encoding,
            out,
            blocks: Vec::new(),
            scratch: Vec::new(),
        }
    }

    pub fn add(&mut self, mut block: Block) -> Result<()> {
        if block.run == 0 || block.repeats.iter().any(|repeat| repeat.count == 0) {
            return Ok(());
        }
        if let Some((_, end, last)) = self.blocks.last_mut() {
            // The next tile often goes on where the last one ended.
            let is_next = last.repeats.is_empty() && block.repeats.is_empty() && last.to + last.run == block.to;
            if let Encoding::Plain { size, .. } = self.encoding
                && is_next
                && *end == block.base + block.from * size as u64
            {
                last.run += block.run;
                *end += (block.run * size) as u64;
                return Ok(());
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
        } else if self.encoding == Encoding::Bits && end - start > LONGEST {
            // Without the last byte, because the first and the last one can be shared with other runs.
            let most = (LONGEST as usize - 1) * 8;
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
        let mut ahead = Ahead::new(self.source, &blocks, |&(start, end, _)| start..end);
        let Some(out) = self.out.as_deref_mut() else {
            ahead.fill();
            return Ok(());
        };
        let mut i = 0;
        while let Some(&(start, mut end, ref first)) = blocks.get(i) {
            check(&(start..end), self.source.size())?;
            if let Encoding::Plain { size, swapped } = self.encoding
                && first.repeats.is_empty()
                && end - start >= DIRECT
            {
                let to = first.to * size..(first.to + first.run) * size;
                let (out, mut at) = (out.get_mut(to).ok_or_else(outside)?, start);
                for part in out.chunks_mut(LONGEST as usize) {
                    ahead.ask((i, at), part.len() as u64);
                    read(self.source, part, at)?;
                    swap(part, swapped);
                    at += part.len() as u64;
                }
                i += 1;
                continue;
            }
            let mut n = 1;
            for (next, next_end, _) in &blocks[i + 1..] {
                if *next > end.saturating_add(GAP) || next_end.max(&end) - start > LONGEST {
                    break;
                }
                end = end.max(*next_end);
                n += 1;
            }
            check(&(start..end), self.source.size())?;
            let length = (end - start) as usize;
            if self.scratch.len() < length {
                self.scratch.resize(length, 0);
            }
            let bytes = &mut self.scratch[..length];
            ahead.ask((i, start), end - start);
            read(self.source, bytes, start)?;
            for (_, _, block) in &blocks[i..i + n] {
                scatter(bytes, start, block, self.encoding, out)?;
            }
            i += n;
        }
        blocks.clear();
        self.blocks = blocks;
        Ok(())
    }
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
    use super::*;

    struct Memory(Vec<u8>);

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

    #[test]
    fn any_blocks_give_the_values_that_they_name() {
        let mut random = Random(1);
        let source = Memory((0..3 << 20).map(|_| random.below(256) as u8).collect());
        let bytes = &source.0;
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
            // Asking for bytes changes nothing about them.
            if round % 2 == 0 {
                expect_far();
            }
            let values = bytes.len() * if encoding == Encoding::Bits { 8 } else { 1 } / encoding.size();
            let (mut wanted, mut to) = (Vec::new(), 0);
            let mut blocks = Vec::new();
            for _ in 0..1 + random.below(20) {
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
                let mut places = vec![(block.from as usize, block.to)];
                for repeat in block.repeats.iter().rev() {
                    let step = |&(from, to): &(usize, usize)| {
                        (0..repeat.count).map(move |i| (from + i * repeat.from as usize, to + i * repeat.to))
                    };
                    places = places.iter().flat_map(step).collect();
                }
                wanted.extend(
                    places
                        .iter()
                        .flat_map(|&(from, to)| (0..block.run).map(move |i| (from + i, to + i)))
                        .map(|(from, to)| {
                            let base = block.base as usize;
                            let value = match encoding {
                                Encoding::Bits => vec![bytes[base + from / 8] >> (from % 8) & 1],
                                Encoding::Plain { size, swapped } => {
                                    let mut value = bytes[base + from * size..][..size].to_vec();
                                    value.chunks_mut(swapped.unwrap_or(1)).for_each(<[u8]>::reverse);
                                    value
                                }
                            };
                            (to, value)
                        }),
                );
                to += size;
                blocks.push(block);
            }
            let mut out = vec![0; to * encoding.size()];
            let mut gather = Gather::new(&source, encoding, Some(&mut out));
            blocks.into_iter().for_each(|block| gather.add(block).unwrap());
            gather.finish().unwrap();
            assert_eq!(wanted.len(), to);
            for (to, value) in wanted {
                assert_eq!(
                    out[to * value.len()..][..value.len()],
                    value,
                    "round {round}, {encoding:?}, value {to}"
                );
            }
        }
    }
}
