//! Blosc, version 1. A chunk has blocks of some hundred kilobytes, and each of them can be decoded alone.
//!
//! <https://github.com/Blosc/c-blosc/blob/main/README_CHUNK_FORMAT.rst> describes the format.

use std::ops::Range;

use bolide_base::{Result, pool};

use crate::codec::{inflate, zstd};
use crate::error::{damaged, unsupported};

const HEADER: usize = 16;

#[derive(Clone, Copy)]
enum Compressor {
    Lz4,
    Zlib,
    Zstd,
}

struct Header {
    flags: u8,
    /// Bytes of one value. Shuffling puts all first bytes of the values together, then all second ones, and so on.
    value: usize,
    size: usize,
    block: usize,
}

impl Header {
    fn read(bytes: &[u8]) -> Result<Header> {
        let header = bytes
            .first_chunk::<HEADER>()
            .ok_or_else(|| damaged!("a chunk of Blosc is too short"))?;
        let number =
            |at: usize| u32::from_le_bytes([header[at], header[at + 1], header[at + 2], header[at + 3]]) as usize;
        let header = Header {
            flags: header[2],
            value: usize::from(header[3]).max(1),
            size: number(4),
            block: number(8),
        };
        if header.size > 0 && header.block == 0 {
            return Err(damaged!("a chunk of Blosc has empty blocks"));
        }
        Ok(header)
    }

    fn compressor(&self) -> Result<Compressor> {
        match self.flags >> 5 {
            1 => Ok(Compressor::Lz4),
            3 => Ok(Compressor::Zlib),
            4 => Ok(Compressor::Zstd),
            0 => Err(unsupported!(
                "chunks are compressed with blosclz, which this version does not read"
            )),
            2 => Err(unsupported!(
                "chunks are compressed with snappy, which this version does not read"
            )),
            code => Err(damaged!("Blosc has no compressor {code}")),
        }
    }
}

/// How many bytes a chunk has when it is decoded, as it says.
pub fn size(bytes: &[u8]) -> Result<usize> {
    Ok(Header::read(bytes)?.size)
}

/// Decode all blocks that somebody wants. The others stay as they are.
pub fn decode(
    bytes: &[u8],
    out: &mut [u8],
    threads: usize,
    is_wanted: &(dyn Fn(Range<usize>) -> bool + Sync),
) -> Result<()> {
    let header = Header::read(bytes)?;
    if header.size != out.len() {
        return Err(damaged!(
            "a chunk has {} bytes, and should have {}",
            header.size,
            out.len()
        ));
    }
    if header.size == 0 {
        return Ok(());
    }
    // What does not get shorter is only copied.
    if header.flags & 2 != 0 {
        let stored = bytes[HEADER..]
            .get(..out.len())
            .ok_or_else(|| damaged!("a chunk is cut off"))?;
        out.copy_from_slice(stored);
        return Ok(());
    }
    let compressor = header.compressor()?;
    let blocks = out.len().div_ceil(header.block);
    let starts = bytes[HEADER..]
        .get(..blocks * 4)
        .ok_or_else(|| damaged!("a chunk is cut off"))?;
    let starts = starts
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&start| u32::from_le_bytes(start) as usize);
    let wanted = |(i, _): &(usize, _)| is_wanted(i * header.block..(i + 1) * header.block);
    let parts: Vec<_> = starts
        .zip(out.chunks_mut(header.block))
        .enumerate()
        .filter(wanted)
        .collect();
    pool::run_each(parts, threads, |(_, (start, out))| {
        let bytes = bytes.get(start..).ok_or_else(|| damaged!("a chunk is cut off"))?;
        block(&header, compressor, bytes, out)
    })
}

fn block(header: &Header, compressor: Compressor, bytes: &[u8], out: &mut [u8]) -> Result<()> {
    let is_shuffled = header.flags & 1 != 0 && header.value > 1;
    let are_bits_shuffled = header.flags & 4 != 0 && out.len() >= header.value;
    if !is_shuffled && !are_bits_shuffled {
        return streams(header, compressor, bytes, out);
    }
    let mut shuffled = vec![0; out.len()];
    streams(header, compressor, bytes, &mut shuffled)?;
    if is_shuffled {
        unshuffle(&shuffled, out, header.value);
    } else {
        unshuffle_bits(&shuffled, out, header.value);
    }
    Ok(())
}

/// A block is one stream, or one for each byte of a value.
fn streams(header: &Header, compressor: Compressor, mut bytes: &[u8], out: &mut [u8]) -> Result<()> {
    let is_split =
        header.flags & 0x10 == 0 && header.value <= 16 && out.len() / header.value >= 128 && out.len() == header.block;
    let size = if is_split { out.len() / header.value } else { out.len() };
    // What is left over behind the last whole stream belongs to nobody.
    for out in out.chunks_exact_mut(size) {
        let (length, rest) = bytes
            .split_first_chunk()
            .ok_or_else(|| damaged!("a chunk is cut off"))?;
        let length = u32::from_le_bytes(*length) as usize;
        let (stream, rest) = rest
            .split_at_checked(length)
            .ok_or_else(|| damaged!("a chunk is cut off"))?;
        bytes = rest;
        if length == size {
            out.copy_from_slice(stream);
            continue;
        }
        match compressor {
            Compressor::Lz4 => match lz4_flex::block::decompress_into(stream, out) {
                Ok(n) if n == size => {}
                Ok(n) => return Err(damaged!("a block has {n} bytes, and should have {size}")),
                Err(error) => return Err(damaged!("a block cannot be decoded: {error}")),
            },
            Compressor::Zlib => inflate(flate2::read::ZlibDecoder::new(stream), out)?,
            Compressor::Zstd => zstd(stream, out)?,
        }
    }
    Ok(())
}

/// Bring the bytes of every value together again.
fn unshuffle(from: &[u8], out: &mut [u8], size: usize) {
    match size {
        2 => unshuffle_sized::<2>(from, out),
        4 => unshuffle_sized::<4>(from, out),
        8 => unshuffle_sized::<8>(from, out),
        16 => unshuffle_sized::<16>(from, out),
        _ => {
            let n = out.len() / size;
            for (i, value) in out.chunks_exact_mut(size).enumerate() {
                for (j, byte) in value.iter_mut().enumerate() {
                    *byte = from[j * n + i];
                }
            }
        }
    }
    // Bytes that make no whole value are at the end, as they are.
    let whole = out.len() - out.len() % size;
    out[whole..].copy_from_slice(&from[whole..]);
}

/// The size is known here, so that the compiler can take many values at a time.
fn unshuffle_sized<const N: usize>(from: &[u8], out: &mut [u8]) {
    let values = out.as_chunks_mut::<N>().0;
    let n = values.len();
    let parts: [&[u8]; N] = std::array::from_fn(|j| &from[j * n..(j + 1) * n]);
    for (i, value) in values.iter_mut().enumerate() {
        *value = std::array::from_fn(|j| parts[j][i]);
    }
}

/// The same for bits: the lowest bits of all values come first. Blosc leaves a block alone if the number of its values
/// is no multiple of 8.
fn unshuffle_bits(from: &[u8], out: &mut [u8], size: usize) {
    let n = if (out.len() / size).is_multiple_of(8) {
        out.len() / size
    } else {
        0
    };
    let whole = n * size;
    for byte in 0..size {
        let bits: [&[u8]; 8] = std::array::from_fn(|bit| &from[(byte * 8 + bit) * n / 8..][..n / 8]);
        for i in 0..n / 8 {
            let square = transpose(u64::from_le_bytes(std::array::from_fn(|bit| bits[bit][i])));
            for (j, value) in square.to_le_bytes().into_iter().enumerate() {
                out[(i * 8 + j) * size + byte] = value;
            }
        }
    }
    out[whole..].copy_from_slice(&from[whole..]);
}

/// A square of 8 times 8 bits with rows and columns exchanged.
fn transpose(mut x: u64) -> u64 {
    for (shift, mask) in [
        (7, 0x00aa_00aa_00aa_00aa),
        (14, 0x0000_cccc_0000_cccc),
        (28, 0x0000_0000_f0f0_f0f0),
    ] {
        let swap = (x ^ (x >> shift)) & mask;
        x ^= swap ^ (swap << shift);
    }
    x
}
