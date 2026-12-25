//! What has happened to the bytes of a chunk before they were written.

use std::io::Read;

use bolide_base::Result;
use serde_json::Value;

use crate::blosc;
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

    /// Fill `out` with the bytes of a chunk. Only Blosc has parts that do not need each other. `is_wanted` can tell it
    /// which of them to leave out, and it can use many threads.
    pub fn decode(
        self,
        bytes: &[u8],
        out: &mut [u8],
        threads: usize,
        is_wanted: &(dyn Fn(std::ops::Range<usize>) -> bool + Sync),
    ) -> Result<()> {
        match self {
            Codec::Nothing if bytes.len() == out.len() => out.copy_from_slice(bytes),
            Codec::Nothing => {
                return Err(damaged!(
                    "a chunk has {} bytes, and should have {}",
                    bytes.len(),
                    out.len()
                ));
            }
            Codec::Blosc => blosc::decode(bytes, out, threads, is_wanted)?,
            Codec::Zstd => zstd(bytes, out)?,
            Codec::Gzip => inflate(flate2::read::GzDecoder::new(bytes), out)?,
            Codec::Zlib => inflate(flate2::read::ZlibDecoder::new(bytes), out)?,
        }
        Ok(())
    }

    /// All bytes of a chunk when nobody knows how many there are, which has to be less than `most`.
    pub fn decode_all(self, bytes: Vec<u8>, most: usize) -> Result<Vec<u8>> {
        let read = |reader: &mut dyn Read| {
            let mut out = Vec::new();
            let read = reader.take(most as u64).read_to_end(&mut out);
            read.map_err(|error| damaged!("a chunk cannot be decoded: {error}"))?;
            Ok(out)
        };
        match self {
            Codec::Nothing => Ok(bytes),
            Codec::Blosc => {
                let mut out = vec![0; blosc::size(&bytes)?.min(most)];
                blosc::decode(&bytes, &mut out, 1, &|_| true)?;
                Ok(out)
            }
            Codec::Zstd => {
                let decoder = zstd::stream::read::Decoder::new(&*bytes);
                read(&mut decoder.map_err(|error| damaged!("a chunk cannot be decoded: {error}"))?)
            }
            Codec::Gzip => read(&mut flate2::read::GzDecoder::new(&*bytes)),
            Codec::Zlib => read(&mut flate2::read::ZlibDecoder::new(&*bytes)),
        }
    }
}

pub fn zstd(bytes: &[u8], out: &mut [u8]) -> Result<()> {
    match zstd::bulk::decompress_to_buffer(bytes, out) {
        Ok(n) if n == out.len() => Ok(()),
        Ok(n) => Err(damaged!("a chunk has {n} bytes, and should have {}", out.len())),
        Err(error) => Err(damaged!("a chunk cannot be decoded: {error}")),
    }
}

pub fn inflate(mut reader: impl Read, out: &mut [u8]) -> Result<()> {
    let read = reader.read_exact(out);
    read.map_err(|error| damaged!("a chunk cannot be decoded: {error}"))?;
    match reader.read(&mut [0]) {
        Ok(0) => Ok(()),
        _ => Err(damaged!("a chunk is longer than it should be")),
    }
}
