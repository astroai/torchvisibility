//! What has happened to the bytes of a chunk before they were written.

use std::cell::RefCell;
use std::iter;
use std::ops::Range;

use bolide_base::{Result, Source};
use gather::each_part;
use serde_json::Value;
use torchhdf5_codecs::{Buffer, Decoder};

use crate::error::{damaged, unsupported};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    Nothing,
    Blosc,
    Zstd,
    Gzip,
    Zlib,
}

/// Chunks that are longer than this are not read as a whole when only a part of them is needed.
const LONG: u64 = 1 << 20;
/// Bytes of a chunk that one thread reads at a time.
pub const PART: usize = 1 << 20;
/// What is between two parts is read as well when they are closer than this.
const GAP: usize = 1 << 16;

/// How a file holds the values of a chunk.
#[derive(Debug, PartialEq, Eq)]
pub enum Stored {
    /// They are there as they are, from this byte on.
    Plain(u64),
    /// They have to be decoded, and these are the bytes that it takes to do so.
    Packed(Vec<Range<usize>>),
}

impl Codec {
    /// Look how a chunk of `chunk_bytes` is stored, and which bytes of the file are needed for all that is wanted.
    pub fn stored(
        self,
        file: &dyn Source,
        chunk_bytes: usize,
        is_wanted: &dyn Fn(Range<usize>) -> bool,
    ) -> Result<Stored> {
        let size = file.size();
        let everything = Ok(Stored::Packed(iter::once(0..size as usize).collect()));
        match self {
            Codec::Nothing if size == chunk_bytes as u64 => return Ok(Stored::Plain(0)),
            Codec::Nothing => {
                return Err(damaged!("a chunk has {size} bytes, and should have {chunk_bytes}"));
            }
            Codec::Blosc if size > LONG => {}
            _ => return everything,
        }
        // Blosc 1 begins with four small numbers and three sizes: of the values, of a block, and of the file.
        let head = file.read_range(0..16)?;
        let sizes: &[[u8; 4]] = head[4..].as_chunks().0;
        let (all, block) = (
            u32::from_le_bytes(sizes[0]) as usize,
            u32::from_le_bytes(sizes[1]) as usize,
        );
        let (flags, blocks) = (head[2], all.div_ceil(block.max(1)));
        // Both ways to shuffle at the same time are the sign of Blosc 2. What is not right is left to the decoder.
        if flags & 5 == 5 || all != chunk_bytes || block == 0 {
            return everything;
        }
        // It keeps values as they are if they would not get shorter, which is what happens to noise.
        if flags & 2 != 0 {
            let is_complete = size >= 16 + all as u64;
            return if is_complete { Ok(Stored::Plain(16)) } else { everything };
        }
        // Then comes where each block starts. The threads that wrote them did not always do so in order.
        let first = 16 + 4 * blocks;
        if first as u64 > size {
            return everything;
        }
        let table = file.read_range(16..first as u64)?;
        let starts: Vec<usize> = table
            .as_chunks()
            .0
            .iter()
            .map(|&at| u32::from_le_bytes(at) as usize)
            .collect();
        let mut sorted = starts.clone();
        sorted.sort_unstable();
        let mut parts: Vec<_> = iter::once(0..first).collect();
        for (i, start) in starts.into_iter().enumerate() {
            if is_wanted(i * block..((i + 1) * block).min(all)) {
                let next = sorted.partition_point(|&other| other <= start);
                let end = sorted.get(next).copied().unwrap_or(usize::MAX).min(size as usize);
                parts.push(start.min(end)..end);
            }
        }
        parts.sort_unstable_by_key(|part| part.start);
        parts.dedup_by(|next, part| {
            let is_near = next.start <= part.end.saturating_add(GAP);
            if is_near {
                part.end = part.end.max(next.end);
            }
            is_near
        });
        Ok(Stored::Packed(parts))
    }

    pub fn named(name: &str) -> Result<Codec> {
        match name {
            "blosc" => Ok(Codec::Blosc),
            "zstd" => Ok(Codec::Zstd),
            "gzip" => Ok(Codec::Gzip),
            "zlib" => Ok(Codec::Zlib),
            _ => Err(unsupported!(
                "chunks are written with {name}, which this version does not read"
            )),
        }
    }

    /// The codecs of version 3. The result also says whether the bytes are swapped.
    pub fn version_3(codecs: &[Value]) -> Result<(Codec, bool)> {
        let (mut codec, mut is_big) = (Codec::Nothing, cfg!(target_endian = "big"));
        for (i, about) in codecs.iter().enumerate() {
            match about.get("name").and_then(Value::as_str) {
                Some("bytes") if i == 0 => {
                    if let Some(order) = about.pointer("/configuration/endian").and_then(Value::as_str) {
                        is_big = order == "big";
                    }
                }
                Some("vlen-utf8") if i == 0 => {}
                Some(name) if i == 1 => codec = Codec::named(name)?,
                name => {
                    let name = name.unwrap_or("something without a name");
                    return Err(unsupported!(
                        "chunks are written with {name}, which this version does not read"
                    ));
                }
            }
        }
        Ok((codec, is_big != cfg!(target_endian = "big")))
    }

    /// Decode a chunk into the front of `out`, and say how many bytes that are. Only Blosc has parts that do not need
    /// each other. `is_wanted` can tell it which of them to leave out, and it can use many threads.
    pub fn decode(
        self,
        decoder: &mut Decoder,
        bytes: &[u8],
        out: &mut [u8],
        threads: usize,
        is_wanted: &(dyn Fn(Range<usize>) -> bool + Sync),
    ) -> Result<usize> {
        match self {
            Codec::Nothing => {
                let room = out.get_mut(..bytes.len());
                room.ok_or_else(|| damaged!("a chunk is longer than it should be"))?
                    .copy_from_slice(bytes);
                Ok(bytes.len())
            }
            Codec::Blosc => decoder.blosc_parts(bytes, out, threads, is_wanted),
            Codec::Zstd => decoder.zstd(bytes, out),
            Codec::Gzip => decoder.gzip(bytes, out),
            Codec::Zlib => decoder.zlib(bytes, out),
        }
    }
}

/// Read these parts of a file, which come in order, to the same places in `out`.
pub fn fetch(file: &dyn Source, parts: &[Range<usize>], out: &mut [u8], threads: usize) -> Result<()> {
    let (mut pieces, mut rest, mut at) = (Vec::new(), out, 0);
    for part in parts {
        let (piece, after) = std::mem::take(&mut rest)[part.start - at..].split_at_mut(part.len());
        let starts = (part.start as u64..).step_by(PART);
        pieces.extend(starts.zip(piece.chunks_mut(PART)));
        (rest, at) = (after, part.end);
    }
    let places: Vec<_> = pieces.iter().map(|(at, piece)| *at..at + piece.len() as u64).collect();
    each_part(
        pieces,
        PART,
        threads,
        |i| file.prepare(places[i].clone()),
        |(at, piece)| gather::read(file, piece, at),
    )
}

/// What a thread needs again for every chunk.
#[derive(Default)]
pub struct Desk {
    pub decoder: Decoder,
    /// The bytes of a chunk as its file has them, and decoded.
    pub packed: Buffer,
    pub chunk: Buffer,
}

/// More memory than this goes back when a thread is done.
const MOST_KEPT: usize = 1 << 26;

impl Desk {
    /// Do something with the desk of this thread.
    pub fn with<T>(work: impl FnOnce(&mut Desk) -> T) -> T {
        thread_local! {
            static DESK: RefCell<Desk> = RefCell::default();
        }
        DESK.with_borrow_mut(|desk| {
            let result = work(desk);
            desk.decoder.shrink(MOST_KEPT);
            desk.packed.shrink(MOST_KEPT);
            desk.chunk.shrink(MOST_KEPT);
            result
        })
    }
}
