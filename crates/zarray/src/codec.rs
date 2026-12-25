//! What has happened to the bytes of a chunk before they were written.

use std::cell::RefCell;
use std::ops::Range;

use bolide_base::Result;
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

impl Codec {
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
                let room = out
                    .get_mut(..bytes.len())
                    .ok_or_else(|| damaged!("a chunk is longer than it should be"))?;
                room.copy_from_slice(bytes);
                Ok(bytes.len())
            }
            Codec::Blosc => decoder.blosc_parts(bytes, out, threads, is_wanted),
            Codec::Zstd => decoder.zstd(bytes, out),
            Codec::Gzip => decoder.gzip(bytes, out),
            Codec::Zlib => decoder.zlib(bytes, out),
        }
    }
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
