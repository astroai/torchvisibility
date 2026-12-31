//! The way of values into the files of a table, which is the way of [`Gather`](bolide_gather::Gather) backwards.

use std::fs::File;
use std::ops::Range;

use bolide_base::system::FileExt;
use bolide_base::{Error, Result, pool};
use bolide_gather::{Block, Encoding, Repeat, swap};

use crate::error::damaged;

/// Blocks that lie closer together than this are written together, with what is between them.
const GAP: u64 = 1 << 14;
/// But no more bytes than these, if they can be written apart.
const MOST: u64 = 1 << 22;

/// A block, and its bytes in the file.
struct Placed {
    range: Range<u64>,
    /// Whether the block has every bit of these bytes.
    is_whole: bool,
    block: Block,
}

impl Placed {
    /// A damaged file can have any numbers, so they are only right when the file has all of these bytes.
    fn new(block: Block, encoding: Encoding, size: u64) -> Result<Placed> {
        let bytes = || {
            let mut last = block.from.checked_add(block.run as u64)?;
            for repeat in &block.repeats {
                let steps = (repeat.count as u64).checked_sub(1)?;
                last = last.checked_add(repeat.from.checked_mul(steps)?)?;
            }
            let (start, end) = match encoding {
                Encoding::Plain { size, .. } => (block.from.checked_mul(size as u64)?, last.checked_mul(size as u64)?),
                Encoding::Bits => (block.from / 8, last.div_ceil(8)),
            };
            let range = block.base.checked_add(start)?..block.base.checked_add(end)?;
            (range.end <= size).then_some((range, last))
        };
        let (range, last) = bytes().ok_or_else(|| damaged!("the file ends before the cells that it should have"))?;
        let has_all_bits = encoding != Encoding::Bits || block.from.is_multiple_of(8) && last.is_multiple_of(8);
        Ok(Placed {
            range,
            is_whole: block.repeats.is_empty() && has_all_bits,
            block,
        })
    }
}

/// Bytes of the file that are written at once, whether blocks have all of them, and these blocks with their numbers.
type Part = (Range<u64>, bool, Vec<(usize, Block)>);

/// Write values from memory to where the blocks say. All other bytes stay as they are. If two blocks are about the same
/// values, the later one counts.
pub(crate) fn put(
    file: &File,
    size: u64,
    encoding: Encoding,
    blocks: Vec<Block>,
    values: &[u8],
    threads: usize,
) -> Result<()> {
    let is_empty = |block: &Block| block.run == 0 || block.repeats.iter().any(|repeat| repeat.count == 0);
    let blocks = blocks.into_iter().filter(|block| !is_empty(block)).enumerate();
    let placed = blocks.map(|(i, block)| Ok((i, Placed::new(block, encoding, size)?)));
    let mut placed = placed.collect::<Result<Vec<_>>>()?;
    placed.sort_by_key(|(_, placed)| placed.range.start);
    // No two threads write the same byte.
    let mut parts: Vec<Part> = Vec::new();
    for (i, Placed { range, is_whole, block }) in placed {
        match parts.last_mut() {
            Some((all, is_all, blocks))
                if range.start < all.end
                    || range.start - all.end < GAP && range.end.max(all.end) - all.start <= MOST
                    || range.start == all.end && !is_whole =>
            {
                *is_all &= is_whole && range.start == all.end;
                all.end = all.end.max(range.end);
                blocks.push((i, block));
            }
            _ => parts.push((range, is_whole, vec![(i, block)])),
        }
    }
    let failed = |error: std::io::Error| Error::File(error.to_string());
    pool::run_each(parts, threads, |(range, is_all, mut blocks)| {
        let mut bytes = vec![0; usize::try_from(range.end - range.start).map_err(|_| damaged!("a tile is too large"))?];
        if !is_all {
            file.read_exact_at(&mut bytes, range.start).map_err(failed)?;
        }
        blocks.sort_by_key(|(i, _)| *i);
        for (_, block) in &blocks {
            collect(values, block, encoding, range.start, &mut bytes);
        }
        file.write_all_at(&bytes, range.start).map_err(failed)
    })
}

/// Bring the values of a block to its places in `bytes`, which start at the byte `start` of the file.
pub(crate) fn collect(values: &[u8], block: &Block, encoding: Encoding, start: u64, bytes: &mut [u8]) {
    let first = (block.base as i64 - start as i64) as isize;
    match encoding {
        Encoding::Plain { size, swapped } => each_run(&block.repeats, block.from, block.to, &mut |from, to| {
            let place = (first + from as isize * size as isize) as usize;
            let there = &mut bytes[place..place + block.run * size];
            let values = &values[to * size..(to + block.run) * size];
            // The compiler knows a quick way for most numbers that stand alone.
            match (<&mut [u8; 8]>::try_from(&mut *there), <&[u8; 8]>::try_from(values)) {
                (Ok(there), Ok(values)) => *there = *values,
                _ => there.copy_from_slice(values),
            }
            swap(there, swapped);
        }),
        Encoding::Bits => each_run(&block.repeats, block.from, block.to, &mut |from, to| {
            let mut place = (first * 8 + from as isize) as usize;
            let mut values = &values[to..to + block.run];
            while !values.is_empty() {
                let (byte, bit) = (place / 8, place % 8);
                let (these, rest) = values.split_at(values.len().min(8 - bit));
                let new = these
                    .iter()
                    .rev()
                    .fold(0u8, |bits, &value| bits << 1 | u8::from(value != 0));
                let mask = (0xff >> (8 - these.len())) << bit;
                bytes[byte] = bytes[byte] & !mask | new << bit;
                (values, place) = (rest, place + these.len());
            }
        }),
    }
}

/// Call `work` with the first place of each run of a block, in the file and in memory.
fn each_run(repeats: &[Repeat], from: u64, to: usize, work: &mut impl FnMut(u64, usize)) {
    let Some((last, others)) = repeats.split_last() else {
        return work(from, to);
    };
    for i in 0..last.count {
        each_run(others, from + i as u64 * last.from, to + i * last.to, work);
    }
}

#[cfg(test)]
mod tests {
    use bolide_gather::scatter;

    use super::*;

    /// Blocks of all kinds, written into random bytes and read again.
    #[test]
    fn what_is_written_is_read() {
        let path = std::env::temp_dir().join(format!("put-{}", std::process::id()));
        let old: Vec<u8> = (0..5000u32).map(|i| (i.wrapping_mul(2654435761) >> 24) as u8).collect();
        let values: Vec<u8> = (0..4000u32).map(|i| (i * 7 % 251) as u8).collect();
        let plain = |size, swapped| Encoding::Plain { size, swapped };
        for encoding in [plain(4, None), plain(8, Some(4)), plain(1, None), Encoding::Bits] {
            let bits: Vec<u8> = values.iter().map(|&value| u8::from(value > 100)).collect();
            let values = if encoding == Encoding::Bits { &bits } else { &values };
            let mut strided = Block::run(100, 3, 7, 1);
            strided.repeat(5, 3, 2);
            strided.repeat(4, 21, 20);
            let mut runs = Block::run(1000, 5, 150, 6);
            runs.repeat(3, 13, 6);
            let blocks = vec![
                Block::run(2000, 0, 200, 16),
                runs,
                strided,
                Block::run(2000, 16, 216, 24),
            ];
            std::fs::write(&path, &old).unwrap();
            let file = File::options().read(true).write(true).open(&path).unwrap();
            put(&file, 5000, encoding, blocks.clone(), values, 3).unwrap();
            let new = std::fs::read(&path).unwrap();
            assert_eq!(new.len(), old.len());
            // What comes back is what was there, and writing the old values gives the old file.
            let (mut read, mut before) = (vec![0; 4000], vec![0; 4000]);
            for block in &blocks {
                scatter(&new, 0, block, encoding, &mut read).unwrap();
                scatter(&old, 0, block, encoding, &mut before).unwrap();
            }
            let size = encoding.size();
            let mut places = vec![false; 4000];
            for block in &blocks {
                each_run(&block.repeats, 0, block.to, &mut |_, to| {
                    places[to * size..(to + block.run) * size].fill(true)
                });
            }
            for (i, _) in places.iter().enumerate().filter(|place| *place.1) {
                assert_eq!(read[i], values[i], "{encoding:?} {i}");
            }
            assert_ne!(new, old);
            put(&file, 5000, encoding, blocks, &before, 1).unwrap();
            assert_eq!(std::fs::read(&path).unwrap(), old);
            assert!(put(&file, 5000, encoding, vec![Block::run(4999, 0, 0, 100)], values, 1).is_err());
        }
        std::fs::remove_file(path).unwrap();
    }
}
