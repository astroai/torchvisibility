//! AipsIO, the format in which casacore writes objects one after the other: a header with length, name and version,
//! and then the fields. Everything about a table except for its cells is stored like this.

use bolide_base::Result;

use crate::error::damaged;

/// The first four bytes of every outermost object. It is also the length of an object from a program that could not go back
/// to write the right one.
const MAGIC: u32 = 0xbebe_bebe;

#[derive(Clone)]
pub struct AipsIo<'a> {
    bytes: &'a [u8],
    at: usize,
    is_big: bool,
    depth: usize,
}

/// An object whose header has been read.
#[must_use]
pub struct Object {
    pub version: u32,
    end: Option<usize>,
}

macro_rules! numbers {
    ($($name:ident $type:ty),*) => { $(
        pub fn $name(&mut self) -> Result<$type> {
            let bytes = self.take(size_of::<$type>())?.try_into().expect("it has this length");
            Ok(if self.is_big { <$type>::from_be_bytes(bytes) } else { <$type>::from_le_bytes(bytes) })
        }
    )* };
}

impl<'a> AipsIo<'a> {
    pub fn new(bytes: &'a [u8], is_big: bool) -> Self {
        AipsIo {
            bytes,
            at: 0,
            is_big,
            depth: 0,
        }
    }

    /// For something that was in an object, with the highest byte first.
    pub fn part(bytes: &'a [u8]) -> Self {
        AipsIo {
            depth: 1,
            ..AipsIo::new(bytes, true)
        }
    }

    /// How many bytes come before the next one.
    pub fn at(&self) -> usize {
        self.at
    }

    numbers!(u8 u8, i8 i8, i16 i16, u16 u16, i32 i32, u32 u32, i64 i64, u64 u64, f32 f32, f64 f64);

    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let rest = &self.bytes[self.at..];
        let taken = rest
            .get(..n)
            .ok_or_else(|| damaged!("{n} bytes are wanted, and only {} are left", rest.len()))?;
        self.at += n;
        Ok(taken)
    }

    pub fn bool(&mut self) -> Result<bool> {
        Ok(self.u8()? & 1 == 1)
    }

    /// Booleans in a row take one bit each, the lowest one first.
    pub fn bools(&mut self, n: usize) -> Result<Vec<bool>> {
        let bits = self.take(n.div_ceil(8))?;
        Ok((0..n).map(|i| bits[i / 8] >> (i % 8) & 1 == 1).collect())
    }

    pub fn string(&mut self) -> Result<String> {
        let length = self.u32()? as usize;
        Ok(String::from_utf8_lossy(self.take(length)?).into_owned())
    }

    /// Read `n` items that take at least `least` bytes each. A damaged count does not get memory before that is checked.
    pub fn list<T>(&mut self, n: usize, least: usize, read: impl Fn(&mut Self) -> Result<T>) -> Result<Vec<T>> {
        let left = self.bytes.len() - self.at;
        if n.checked_mul(least).is_none_or(|bytes| bytes > left) {
            return Err(damaged!("{n} items cannot be in {left} bytes"));
        }
        (0..n).map(|_| read(self)).collect()
    }

    /// The name of the object that comes next.
    pub fn next_name(&self) -> Result<String> {
        let mut ahead = self.clone();
        ahead.header()
    }

    fn header(&mut self) -> Result<String> {
        if self.depth == 0 && self.u32()? != MAGIC {
            return Err(damaged!("the magic number of AipsIO is missing"));
        }
        self.u32()?;
        self.string()
    }

    pub fn start(&mut self, name: &str) -> Result<Object> {
        // The length of an object includes its header, but not the magic number.
        let start = self.at + if self.depth == 0 { 4 } else { 0 };
        let found = self.header()?;
        if found != name {
            return Err(damaged!("there should be an object {name}, but it is {found:?}"));
        }
        let mut again = AipsIo {
            at: start,
            ..self.clone()
        };
        let end = match again.u32()? {
            MAGIC => None,
            length => {
                let end = start.checked_add(length as usize);
                let end = end.filter(|&end| end <= self.bytes.len() && end >= self.at + 4);
                Some(end.ok_or_else(|| damaged!("the object {name} is longer than its file"))?)
            }
        };
        self.depth += 1;
        Ok(Object {
            version: self.u32()?,
            end,
        })
    }

    /// Everything in an object has been read. Its length tells whether that was understood in the way it was meant.
    pub fn end(&mut self, object: Object) -> Result<()> {
        if let Some(end) = object.end.filter(|&end| end != self.at) {
            return Err(damaged!("an object ends at byte {}, and not at {end}", self.at));
        }
        self.depth -= 1;
        Ok(())
    }

    /// Lengths of axes, the fastest one first.
    pub fn position_object(&mut self) -> Result<Vec<i64>> {
        let object = self.start("IPosition")?;
        let n = self.u32()? as usize;
        let shape = match object.version {
            1 => self.list(n, 4, |io| Ok(io.i32()?.into()))?,
            2 => self.list(n, 8, Self::i64)?,
            version => return Err(damaged!("IPosition has the unknown version {version}")),
        };
        self.end(object)?;
        Ok(shape)
    }

    pub fn block<T>(&mut self, least: usize, read: impl Fn(&mut Self) -> Result<T>) -> Result<Vec<T>> {
        let object = self.start("Block")?;
        let n = self.u32()? as usize;
        let items = self.list(n, least, read)?;
        self.end(object)?;
        Ok(items)
    }
}

/// Writes such objects. Lengths of strings and lists fit into 32 bits, because nobody has longer ones in a table.
pub struct Writer {
    bytes: Vec<u8>,
    is_big: bool,
    /// Where the objects start that have no end yet.
    starts: Vec<usize>,
    /// Whether all of it goes into another object, so that no magic number comes first.
    is_part: bool,
}

impl Writer {
    pub fn new(is_big: bool) -> Writer {
        Writer {
            bytes: Vec::new(),
            is_big,
            starts: Vec::new(),
            is_part: false,
        }
    }

    /// For something that goes into an object that is there already, with the highest byte first.
    pub fn part() -> Writer {
        Writer {
            is_part: true,
            ..Writer::new(true)
        }
    }

    pub fn put(&mut self, bytes: &[u8]) -> &mut Self {
        self.bytes.extend_from_slice(bytes);
        self
    }

    /// The bytes of a number with the lowest one first, in the order of the file.
    pub fn number<const N: usize>(&mut self, mut bytes: [u8; N]) -> &mut Self {
        if self.is_big {
            bytes.reverse();
        }
        self.put(&bytes)
    }

    pub fn u8(&mut self, value: u8) -> &mut Self {
        self.put(&[value])
    }

    pub fn u32(&mut self, value: u32) -> &mut Self {
        self.number(value.to_le_bytes())
    }

    pub fn i32(&mut self, value: i32) -> &mut Self {
        self.number(value.to_le_bytes())
    }

    /// A length or a count.
    pub fn count(&mut self, n: usize) -> &mut Self {
        self.u32(u32::try_from(n).expect("nothing in a table is so long"))
    }

    pub fn string(&mut self, text: &str) -> &mut Self {
        self.count(text.len()).put(text.as_bytes())
    }

    pub fn start(&mut self, name: &str, version: u32) -> &mut Self {
        if self.starts.is_empty() && !self.is_part {
            self.u32(MAGIC);
        }
        self.starts.push(self.bytes.len());
        // The length comes when the object ends.
        self.u32(0).string(name).u32(version)
    }

    pub fn end(&mut self) -> &mut Self {
        let start = self.starts.pop().expect("an object has begun");
        let length = u32::try_from(self.bytes.len() - start).expect("nothing in a table is so long");
        let length = if self.is_big {
            length.to_be_bytes()
        } else {
            length.to_le_bytes()
        };
        self.bytes[start..start + 4].copy_from_slice(&length);
        self
    }

    /// Lengths of axes, the slowest one first.
    pub fn position(&mut self, shape: &[usize]) -> &mut Self {
        self.start("IPosition", 1).count(shape.len());
        for &n in shape.iter().rev() {
            self.count(n);
        }
        self.end()
    }

    pub fn block(&mut self, numbers: impl ExactSizeIterator<Item = u32>) -> &mut Self {
        self.start("Block", 1).count(numbers.len());
        for number in numbers {
            self.u32(number);
        }
        self.end()
    }

    pub fn finish(self) -> Vec<u8> {
        assert!(self.starts.is_empty(), "every object has an end");
        self.bytes
    }
}
