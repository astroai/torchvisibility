//! Descriptions of arrays: shapes, chunks, types and names of the axes.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use bolide_base::{DType, Error, Result, Source};
use gather::Disk;
use serde_json::Value;

use crate::Map;
use crate::codec::{Codec, Desk, Room};
use crate::error::{damaged, unsupported};
use crate::kept::Kept;
use crate::kind::Kind;
use crate::read::Span;

/// Neither more bytes nor more pieces of text than this are the names of something.
const LONGEST_TEXT: usize = 1 << 26;

#[derive(Clone, Debug)]
pub struct Array {
    path: PathBuf,
    pub shape: Vec<usize>,
    pub kind: Kind,
    /// The names of the axes, if the file has them.
    pub dimensions: Vec<String>,
    pub attributes: Map,
    /// The shape of every chunk. Those at the ends of the axes reach over them.
    pub(crate) chunks: Vec<usize>,
    /// What stands in front of the numbers of a chunk in the name of its file, and between them.
    prefix: &'static str,
    separator: char,
    pub(crate) codec: Codec,
    pub(crate) is_swapped: bool,
    /// The bytes of one value in chunks that nobody wrote.
    pub(crate) fill: Vec<u8>,
    pub(crate) kept: Arc<Kept>,
}

impl Array {
    pub(crate) fn version_2(path: &Path, about: &Value, attributes: Map) -> Result<Array> {
        let name = about.get("dtype").and_then(Value::as_str);
        let name = name.ok_or_else(|| unsupported!("the values have the type {:?}", about.get("dtype")))?;
        let (kind, is_swapped) = Kind::version_2(name)?;
        // The way in which text of any length is written counts as a filter.
        let filters = about
            .get("filters")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default();
        let is_text = |filter: &Value| filter.get("id").and_then(Value::as_str) == Some("vlen-utf8");
        match (kind, filters) {
            (Kind::Text, [filter]) if is_text(filter) => {}
            (Kind::Text, _) => return Err(unsupported!("the array holds objects of Python")),
            (_, []) => {}
            _ => return Err(unsupported!("chunks are written with the filters {filters:?}")),
        }
        if about.get("order").and_then(Value::as_str) == Some("F") {
            return Err(unsupported!("the first axis is the fastest one"));
        }
        let codec = match about.get("compressor") {
            None | Some(Value::Null) => Codec::Nothing,
            Some(compressor) => Codec::named(compressor.get("id").and_then(Value::as_str).unwrap_or_default())?,
        };
        let dimensions = attributes.get("_ARRAY_DIMENSIONS").and_then(Value::as_array);
        Array {
            path: path.to_owned(),
            shape: lengths(about.get("shape"))?,
            kind,
            dimensions: dimensions.map(|names| texts(names)).unwrap_or_default(),
            attributes,
            chunks: lengths(about.get("chunks"))?,
            prefix: "",
            separator: match about.get("dimension_separator").and_then(Value::as_str) {
                Some("/") => '/',
                _ => '.',
            },
            codec,
            is_swapped,
            fill: kind.fill(about.get("fill_value").unwrap_or(&Value::Null))?,
            kept: Arc::default(),
        }
        .checked()
    }

    pub(crate) fn version_3(path: &Path, about: &Value) -> Result<Array> {
        let grid = about.pointer("/chunk_grid/name").and_then(Value::as_str);
        if grid != Some("regular") {
            return Err(unsupported!("the chunks lie in the grid {grid:?}"));
        }
        let has_transformers = |list: &Vec<Value>| !list.is_empty();
        if about
            .get("storage_transformers")
            .and_then(Value::as_array)
            .is_some_and(has_transformers)
        {
            return Err(unsupported!("chunks are stored in a way of their own"));
        }
        let kind = Kind::version_3(about.get("data_type").unwrap_or(&Value::Null))?;
        let codecs = about
            .get("codecs")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default();
        let (codec, is_swapped) = Codec::version_3(codecs)?;
        let keys = about.get("chunk_key_encoding");
        let separator = keys.and_then(|keys| keys.pointer("/configuration/separator")?.as_str());
        let (prefix, separator) = match (keys.and_then(|keys| keys.get("name")?.as_str()), separator) {
            (Some("default") | None, Some("/") | None) => ("c/", '/'),
            (Some("default") | None, Some(".")) => ("c.", '.'),
            (Some("v2"), Some("/")) => ("", '/'),
            (Some("v2"), Some(".") | None) => ("", '.'),
            _ => return Err(unsupported!("the files of chunks have other names")),
        };
        let names = about.get("dimension_names").and_then(Value::as_array);
        Array {
            path: path.to_owned(),
            shape: lengths(about.get("shape"))?,
            kind,
            dimensions: names.map(|names| texts(names)).unwrap_or_default(),
            attributes: about
                .get("attributes")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default(),
            chunks: lengths(about.pointer("/chunk_grid/configuration/chunk_shape"))?,
            prefix,
            separator,
            codec,
            is_swapped,
            fill: kind.fill(about.get("fill_value").unwrap_or(&Value::Null))?,
            kept: Arc::default(),
        }
        .checked()
    }

    /// Refuse what no file can have, and give the empty value the order of bytes that all others have.
    fn checked(mut self) -> Result<Array> {
        let volume = |shape: &[usize]| {
            let size = self.kind.size().unwrap_or(1);
            let volume = shape.iter().try_fold(size, |all, &n| all.checked_mul(n));
            volume.filter(|&volume| volume <= isize::MAX as usize)
        };
        if self.chunks.len() != self.shape.len() || self.chunks.contains(&0) {
            return Err(damaged!("chunks of {:?} do not fill {:?}", self.chunks, self.shape));
        }
        if volume(&self.shape).is_none() || volume(&self.chunks).is_none() {
            return Err(damaged!(
                "no array has {:?} values in chunks of {:?}",
                self.shape,
                self.chunks
            ));
        }
        if self.is_swapped {
            self.fill.chunks_mut(self.kind.unit()).for_each(<[u8]>::reverse);
        }
        Ok(self)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The type of the numbers. Text has none.
    pub fn dtype(&self) -> Result<DType> {
        self.kind.dtype().map_err(|error| error.at(self.path.display()))
    }

    /// Bytes of a value, for arrays of anything but text of any length.
    pub(crate) fn size(&self) -> Result<usize> {
        let size = self.kind.size();
        size.ok_or_else(|| unsupported!("{}: the values have no fixed size", self.path.display()))
    }

    /// Where the file of a chunk is, if somebody wrote it.
    pub(crate) fn path_of(&self, place: &[usize]) -> PathBuf {
        let mut name = self.prefix.to_owned();
        for (i, number) in place.iter().enumerate() {
            if i > 0 {
                name.push(self.separator);
            }
            name.push_str(&number.to_string());
        }
        if place.is_empty() {
            // An array without axes has one chunk.
            name = if self.prefix.is_empty() { "0".into() } else { "c".into() };
        }
        self.path.join(name)
    }

    /// The file of a chunk, if somebody wrote it. No chunk that is right has more than `most` bytes.
    pub(crate) fn chunk(&self, place: &[usize], most: usize) -> Result<Option<Disk>> {
        match Disk::open(self.path_of(place)) {
            Ok(file) if file.size() > most as u64 => {
                Err(damaged!("{}: this chunk is too long", file.file().path().display()))
            }
            Ok(file) => Ok(Some(file)),
            Err(Error::Missing(_)) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// All text of a small array. Text of any length can only have one axis.
    pub fn texts(&self) -> Result<Vec<String>> {
        self.read_texts().map_err(|error| error.at(self.path.display()))
    }

    fn read_texts(&self) -> Result<Vec<String>> {
        let size = match self.kind {
            Kind::Letters(letters) => 4 * letters,
            Kind::Bytes(size) => size,
            Kind::Text => return self.read_texts_of_any_length(),
            Kind::Number(dtype) => return Err(unsupported!("these are numbers of the type {}", dtype.name())),
        };
        if self.len() > LONGEST_TEXT / size {
            return Err(unsupported!("there are {} pieces of text", self.len()));
        }
        let mut bytes = vec![0; self.len() * size];
        self.read(&Span::whole(&self.shape), &mut bytes, 1)?;
        let text = |bytes: &[u8]| match self.kind {
            Kind::Letters(_) => {
                let letters = bytes.as_chunks().0.iter().map(|&letter| u32::from_ne_bytes(letter));
                let letters = letters.take_while(|&letter| letter != 0);
                letters
                    .map(|letter| char::from_u32(letter).unwrap_or(char::REPLACEMENT_CHARACTER))
                    .collect()
            }
            _ => {
                let end = bytes.iter().position(|&byte| byte == 0).unwrap_or(size);
                String::from_utf8_lossy(&bytes[..end]).into_owned()
            }
        };
        Ok(bytes.chunks_exact(size).map(text).collect())
    }

    fn read_texts_of_any_length(&self) -> Result<Vec<String>> {
        let (&[length], &[chunk]) = (&*self.shape, &*self.chunks) else {
            return Err(unsupported!("text of any length has the shape {:?}", self.shape));
        };
        if length > LONGEST_TEXT {
            return Err(unsupported!("there are {length} pieces of text"));
        }
        let mut texts = Vec::new();
        for i in 0..length.div_ceil(chunk) {
            let n = chunk.min(length - texts.len());
            let end = texts.len() + n;
            let chunk = Room::with(|room| {
                let Some(file) = self.chunk(&[i], LONGEST_TEXT)? else {
                    return Ok(vec![String::new(); n]);
                };
                file.read_at(room.packed.sized(file.size() as usize)?, 0)?;
                // Nobody knows before how long it will be. Memory that stays empty costs nothing.
                let chunk = room.chunk.sized(LONGEST_TEXT)?;
                let size = Desk::with(|desk| self.codec.decode(&mut desk.decoder, room.packed.bytes(), chunk))?;
                texts_of_any_length(&chunk[..size])
            })?;
            texts.extend(chunk.into_iter().take(n));
            if texts.len() != end {
                return Err(damaged!("a chunk of text is too short"));
            }
        }
        Ok(texts)
    }
}

/// Text of any length: how many there are, and then each with its length.
fn texts_of_any_length(bytes: &[u8]) -> Result<Vec<String>> {
    let cut = || damaged!("a chunk of text is cut off");
    let number = |bytes: &mut &[u8]| {
        let (number, rest) = bytes.split_first_chunk().ok_or_else(cut)?;
        *bytes = rest;
        Ok::<_, Error>(u32::from_le_bytes(*number) as usize)
    };
    let mut rest = bytes;
    let mut texts = Vec::new();
    for _ in 0..number(&mut rest)? {
        let length = number(&mut rest)?;
        let (text, after) = rest.split_at_checked(length).ok_or_else(cut)?;
        texts.push(String::from_utf8_lossy(text).into_owned());
        rest = after;
    }
    Ok(texts)
}

fn lengths(value: Option<&Value>) -> Result<Vec<usize>> {
    let number = |value: &Value| value.as_u64().and_then(|n| usize::try_from(n).ok());
    let lengths = value
        .and_then(Value::as_array)
        .and_then(|list| list.iter().map(number).collect());
    lengths.ok_or_else(|| damaged!("a shape is {value:?}"))
}

fn texts(values: &[Value]) -> Vec<String> {
    values
        .iter()
        .map(|value| value.as_str().unwrap_or_default().to_owned())
        .collect()
}
