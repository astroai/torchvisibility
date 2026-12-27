//! What has happened to the bytes of a chunk before they were written.

use std::cell::RefCell;
use std::ops::Range;

use bolide_base::direct::Direct;
use bolide_base::{Result, Source, pool};
use gather::{Disk, Origin, each_part, in_order};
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

/// Files that are longer than this are not read as a whole when only a part of the chunk is needed.
const LONG: u64 = 1 << 20;
/// It takes longer to start threads than to unpack fewer bytes than this.
const FOR_THREADS: usize = 256 << 10;
/// So much of a long file is read first.
const PAGE: u64 = 4096;
/// Bytes of a file that one thread reads at a time.
pub const PART: usize = 1 << 20;

/// How a file holds the values of a chunk.
pub enum Layout {
    /// They are there as they are, from this byte on.
    Plain(u64),
    /// They have to be unpacked, all at once.
    Whole,
    /// Each block can be unpacked on its own.
    Blocks(Blocks),
}

/// The blocks of a chunk of Blosc 1.
pub struct Blocks {
    head: [u8; 16],
    /// How many bytes a block has once it is unpacked. The last one can have fewer.
    pub size: usize,
    /// Where they are in the file.
    ranges: Vec<Range<u64>>,
}

impl Codec {
    /// Look how a chunk of `chunk_bytes` is stored in `file`, whose bytes may be here already.
    pub fn layout(self, file: &Disk, bytes: Option<&[u8]>, chunk_bytes: usize) -> Result<Layout> {
        let size = file.size();
        match self {
            Codec::Nothing if size == chunk_bytes as u64 => return Ok(Layout::Plain(0)),
            Codec::Nothing => {
                return Err(damaged!("a chunk has {size} bytes, and should have {chunk_bytes}"));
            }
            Codec::Blosc if size >= 16 => {}
            _ => return Ok(Layout::Whole),
        }
        let mut front = Vec::new();
        let front = match bytes {
            Some(bytes) => bytes,
            None => {
                // Most often this has the table of the blocks as well.
                front.resize(size.min(PAGE) as usize, 0);
                file.read_at(&mut front, 0)?;
                &front
            }
        };
        // Blosc 1 begins with four small numbers and three sizes: of the values, of a block, and of the file.
        let (&head, _) = front.split_first_chunk::<16>().expect("there are 16 bytes");
        let number = |at: usize| u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]) as usize;
        let (flags, all, block) = (head[2], number(4), number(8));
        // Both ways to shuffle at the same time are the sign of Blosc 2. What is not right is left to the decoder.
        if flags & 5 == 5 || all != chunk_bytes || !(1..=all).contains(&block) {
            return Ok(Layout::Whole);
        }
        // It keeps values as they are if they would not get shorter, which is what happens to noise.
        if flags & 2 != 0 {
            let is_complete = size >= 16 + all as u64;
            return Ok(if is_complete { Layout::Plain(16) } else { Layout::Whole });
        }
        // Then comes where each block starts. The threads that wrote them did not always do so in order.
        let table_bytes = 4 * all.div_ceil(block);
        if 16 + table_bytes as u64 > size {
            return Ok(Layout::Whole);
        }
        let mut table = vec![0; table_bytes];
        match front.get(16..16 + table_bytes) {
            Some(front) => table.copy_from_slice(front),
            None => file.read_at(&mut table, 16)?,
        }
        let starts = table.as_chunks().0.iter().map(|&at| u64::from(u32::from_le_bytes(at)));
        let starts: Vec<_> = starts.collect();
        let mut sorted = starts.clone();
        sorted.sort_unstable();
        let ranges = starts.into_iter().map(|start| {
            let next = sorted.partition_point(|&other| other <= start);
            let end = sorted.get(next).copied().unwrap_or(size).min(size);
            start.min(end)..end
        });
        Ok(Layout::Blocks(Blocks {
            head,
            size: block,
            ranges: ranges.collect(),
        }))
    }

    /// Whether the file of a chunk should be read as a whole, before anybody looks at how it is stored.
    pub fn wants_whole(self, file: &Disk) -> bool {
        match self {
            Codec::Nothing => false,
            Codec::Blosc => file.size() <= LONG,
            _ => true,
        }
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

    /// Decode a chunk into the front of `out`, and say how many bytes that are.
    pub fn decode(self, decoder: &mut Decoder, bytes: &[u8], out: &mut [u8]) -> Result<usize> {
        match self {
            Codec::Nothing => {
                let room = out.get_mut(..bytes.len());
                room.ok_or_else(|| damaged!("a chunk is longer than it should be"))?
                    .copy_from_slice(bytes);
                Ok(bytes.len())
            }
            Codec::Blosc => decoder.blosc(bytes, out),
            Codec::Zstd => decoder.zstd(bytes, out),
            Codec::Gzip => decoder.gzip(bytes, out),
            Codec::Zlib => decoder.zlib(bytes, out),
        }
    }
}

impl Blocks {
    /// Unpack some blocks, with their numbers and the memory where each of them goes. `bytes` are those of the whole
    /// file, if somebody has them.
    pub fn unpack(
        &self,
        file: &Disk,
        bytes: Option<&[u8]>,
        blocks: Vec<(usize, &mut [u8])>,
        threads: usize,
    ) -> Result<()> {
        if let Some(bytes) = bytes {
            let threads = if blocks.len() * self.size < FOR_THREADS {
                1
            } else {
                threads
            };
            return pool::run_each(blocks, threads, |(i, out)| {
                let range = self.ranges[i].start as usize..self.ranges[i].end as usize;
                Desk::with(|desk| desk.decoder.blosc_block(&self.head, &bytes[range], out))
            });
        }
        let mut blocks = blocks;
        blocks.sort_unstable_by_key(|(i, _)| self.ranges[*i].start);
        let ranges = blocks.iter().map(|(i, _)| self.ranges[*i].clone()).collect::<Vec<_>>();
        let direct = Direct::new(0..file.size());
        if let Some(way) = direct.way(file.file().file(), &in_order(ranges.clone())) {
            return file.steady(&mut || {
                let jobs = blocks.iter_mut().zip(&ranges);
                let jobs = jobs.map(|((_, out), range)| (&mut **out, vec![range.clone()]));
                way.read_each(jobs.collect(), threads, |out: &mut [u8], loaded| {
                    Desk::with(|desk| desk.decoder.blosc_block(&self.head, loaded[0].bytes(), out))
                })
            });
        }
        // What a thread reads is in its cache when it unpacks it.
        each_part(
            blocks,
            self.size,
            threads,
            |i| file.prepare(ranges[i].clone()),
            |(i, out)| {
                let range = &self.ranges[i];
                Desk::with(|desk| {
                    let bytes = desk.packed.sized((range.end - range.start) as usize)?;
                    file.read_at(bytes, range.start)?;
                    desk.decoder.blosc_block(&self.head, bytes, out)
                })
            },
        )
    }
}

/// Read a whole file into `out`.
pub fn fetch(file: &Disk, out: &mut [u8], threads: usize) -> Result<()> {
    let whole = 0..out.len() as u64;
    if let Some(way) = Direct::new(whole.clone()).way_into(file.file().file(), &whole) {
        return file.steady(&mut || way.read_into(0, out, threads, |_| {}));
    }
    let end = out.len() as u64;
    let range = |i: usize| (i * PART) as u64..end.min(((i + 1) * PART) as u64);
    each_part(
        out.chunks_mut(PART).enumerate().collect(),
        PART,
        threads,
        |i| file.prepare(range(i)),
        |(i, out)| file.read_at(out, range(i).start),
    )
}

/// What a thread needs again for every block or chunk.
#[derive(Default)]
pub struct Desk {
    pub decoder: Decoder,
    /// The bytes of one as its file has them.
    pub packed: Buffer,
}

/// The same for a chunk whose blocks may be done by others: its file, and what was in it.
#[derive(Default)]
pub struct Room {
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
            result
        })
    }
}

impl Room {
    /// Do something with the room of this thread.
    pub fn with<T>(work: impl FnOnce(&mut Room) -> T) -> T {
        thread_local! {
            static ROOM: RefCell<Room> = RefCell::default();
        }
        ROOM.with_borrow_mut(|room| {
            let result = work(room);
            room.packed.shrink(MOST_KEPT);
            room.chunk.shrink(MOST_KEPT);
            result
        })
    }
}
