//! AipsIO, the format in which casacore writes objects one after the other: a header with length, name and version,
//! and then the fields. Everything about a table except for its cells is stored like this.

use bolide_base::Result;

use crate::error::damaged;

/// The first four bytes of every outermost object.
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
    end: usize,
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
        let length = again.u32()? as usize;
        let end = start
            .checked_add(length)
            .filter(|&end| end <= self.bytes.len() && end >= self.at + 4);
        let end = end.ok_or_else(|| damaged!("the object {name} is longer than its file"))?;
        self.depth += 1;
        Ok(Object {
            version: self.u32()?,
            end,
        })
    }

    /// Everything in an object has been read. Its length tells whether that was understood in the way it was meant.
    pub fn end(&mut self, object: Object) -> Result<()> {
        if self.at != object.end {
            return Err(damaged!(
                "an object ends at byte {}, and not at {}",
                self.at,
                object.end
            ));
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
