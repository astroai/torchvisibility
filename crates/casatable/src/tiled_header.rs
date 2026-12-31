//! `table.f` and the number of a tiled storage manager: which cubes it has, in which files, and which rows are in them.

use bolide_base::Result;

use crate::aips::{AipsIo, Writer};
use crate::error::{damaged, unsupported};
use crate::record::Record;

pub(crate) struct Header {
    /// Its name, and what its version is.
    pub kind: String,
    pub version: u32,
    /// The version of what all of these managers share. The third one counts with 64 bits.
    pub base_version: u32,
    pub is_big: bool,
    pub number: u32,
    pub rows: u64,
    pub about: About,
    /// For each number of a file, how many bytes it has, unless there is no such file.
    pub files: Vec<Option<u64>>,
    pub cubes: Vec<CubeHeader>,
    /// The shape of the tiles of new cubes, with the fastest axis first. It can be empty.
    pub tile: Vec<i64>,
    /// Up to each of these rows, there is a cube, and the place of that row in it. Only TiledShapeStMan has them.
    pub runs: Vec<Run>,
    /// From each of these rows on, there is a cube, and the place on its last axis where that row is. The last row has only
    /// those that nobody has written behind it. Only TiledDataStMan has them.
    pub chunks: Vec<(u64, usize, u64)>,
}

/// What nobody changes later.
pub(crate) struct About {
    /// The types of the columns.
    pub types: Vec<i32>,
    /// What the table calls these columns together.
    pub name: String,
    pub cache: u64,
    /// The number of axes that a cube has.
    pub axes: usize,
}

pub(crate) struct CubeHeader {
    /// The values of coordinates, as they are in the file.
    pub values: Vec<u8>,
    pub is_extensible: bool,
    /// Both have the fastest axis first.
    pub shape: Vec<i64>,
    pub tile: Vec<i64>,
    /// None is for rows that nobody has written.
    pub file: Option<usize>,
    pub offset: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct Run {
    pub last: u64,
    pub cube: usize,
    pub place: u64,
}

/// The one that has a cube for every shape, and for each row where it is.
pub(crate) const SHAPE: &str = "TiledShapeStMan";
/// The one whose cubes somebody has made one by one, and which can have rows along several axes.
pub(crate) const DATA: &str = "TiledDataStMan";

impl Header {
    pub fn read(bytes: &[u8], kind: &str) -> Result<Header> {
        let mut io = AipsIo::new(bytes, true);
        let object = io.start(kind)?;
        let mut tile = Vec::new();
        if ![SHAPE, DATA].contains(&kind) {
            tile = io.position_object()?;
        }
        let base = io.start("TiledStMan")?;
        let is_big = base.version < 2 || io.bool()?;
        let is_long = base.version > 2;
        let number = |io: &mut AipsIo| if is_long { io.u64() } else { Ok(io.u32()?.into()) };
        let own_number = io.u32()?;
        let rows = number(&mut io)?;
        let n = io.u32()? as usize;
        let about = About {
            types: io.list(n, 4, AipsIo::i32)?,
            name: io.string()?,
            cache: number(&mut io)?,
            axes: io.u32()? as usize,
        };
        let n = number(&mut io)? as usize;
        let files = io.list(n, 1, |io| {
            if !io.bool()? {
                return Ok(None);
            }
            let version = io.u32()?;
            io.u32()?; // its number, which is its place in the list
            Ok(Some(if version == 1 { io.u32()?.into() } else { io.u64()? }))
        })?;
        let n = number(&mut io)? as usize;
        let cubes = io.list(n, 20, |io| {
            let version = io.u32()?;
            let start = io.at();
            Record::read(io)?;
            let values = bytes[start..io.at()].to_vec();
            let is_extensible = io.bool()?;
            io.u32()?;
            let (shape, tile) = (io.position_object()?, io.position_object()?);
            let file = usize::try_from(io.i32()?).ok();
            let offset = if version == 1 { io.u32()?.into() } else { io.u64()? };
            Ok(CubeHeader {
                values,
                is_extensible,
                shape,
                tile,
                file: file.filter(|&file| files.get(file).is_some_and(Option::is_some)),
                offset,
            })
        })?;
        let base_version = base.version;
        io.end(base)?;

        let mut runs = Vec::new();
        if kind == SHAPE {
            tile = io.position_object()?;
            let n = io.u32()? as usize;
            let last = io.block(4, number)?;
            let of_rows = io.block(4, |io| Ok(io.u32()? as usize))?;
            let places = io.block(4, number)?;
            let is_right = last.len() == n && of_rows.len() == n && places.len() == n;
            if !is_right || !last.is_sorted() || of_rows.iter().any(|&cube| cube >= cubes.len()) {
                return Err(damaged!("its map of rows contradicts itself"));
            }
            let all = last.into_iter().zip(of_rows).zip(places);
            runs = all.map(|((last, cube), place)| Run { last, cube, place }).collect();
        }
        let version = object.version;
        let mut chunks = Vec::new();
        if kind == DATA {
            let is_old = version < 2;
            let end = if is_old && !is_long {
                io.u32()?.into()
            } else {
                io.u64()?
            };
            let used = if is_old { io.u32()? as usize } else { usize::MAX };
            let row_bytes = if is_old { 4 } else { 8 };
            let first = io.block(row_bytes, |io| if is_old { Ok(io.u32()?.into()) } else { io.u64() })?;
            let of_rows = io.block(4, |io| Ok(io.u32()? as usize))?;
            let places = io.block(4, |io| Ok(u64::from(io.u32()?)))?;
            let n = first.len().min(used);
            let is_right = of_rows.len() >= n && places.len() >= n && first[..n].is_sorted();
            if !is_right || first[..n].last() > Some(&end) || of_rows[..n].iter().any(|&cube| cube >= cubes.len()) {
                return Err(damaged!("its map of rows contradicts itself"));
            }
            chunks = first
                .into_iter()
                .zip(of_rows)
                .zip(places)
                .take(n)
                .map(|((first, cube), place)| (first, cube, place))
                .collect();
            chunks.push((end, 0, 0));
        }
        io.end(object)?;
        Ok(Header {
            kind: kind.to_owned(),
            version,
            base_version,
            is_big,
            number: own_number,
            rows,
            about,
            files,
            cubes,
            tile,
            runs,
            chunks,
        })
    }

    pub fn write(&self) -> Result<Vec<u8>> {
        // Nobody else gets here with them.
        if self.base_version > 2 {
            return Err(unsupported!("it counts with 64 bits, and can only be read"));
        }
        let mut io = Writer::new(true);
        io.start(&self.kind, self.version);
        if self.kind != SHAPE {
            position(&mut io, &self.tile)?;
        }
        io.start("TiledStMan", self.base_version);
        if self.base_version > 1 {
            io.u8(u8::from(self.is_big));
        }
        let About {
            types,
            name,
            cache,
            axes,
        } = &self.about;
        io.u32(self.number).count(self.rows as usize).count(types.len());
        for &dtype in types {
            io.i32(dtype);
        }
        io.string(name).count(*cache as usize).count(*axes);
        io.count(self.files.len());
        for (i, file) in self.files.iter().enumerate() {
            let Some(bytes) = *file else {
                io.u8(0);
                continue;
            };
            io.u8(1);
            // casacore draws the line at half of what 32 bits can count.
            match u32::try_from(bytes).ok().filter(|&bytes| bytes < 1 << 31) {
                Some(bytes) => io.u32(1).count(i).u32(bytes),
                None => io.u32(2).count(i).number(bytes.to_le_bytes()),
            };
        }
        io.count(self.cubes.len());
        for cube in &self.cubes {
            let offset = u32::try_from(cube.offset).ok().filter(|&offset| offset < 1 << 31);
            io.u32(if offset.is_some() { 1 } else { 2 })
                .put(&cube.values)
                .u8(u8::from(cube.is_extensible))
                .count(cube.shape.len());
            position(&mut io, &cube.shape)?;
            position(&mut io, &cube.tile)?;
            io.i32(cube.file.map_or(-1, |file| file as i32));
            match offset {
                Some(offset) => io.u32(offset),
                None => io.number(cube.offset.to_le_bytes()),
            };
        }
        io.end();
        if self.kind == SHAPE {
            position(&mut io, &self.tile)?;
            io.count(self.runs.len())
                .block(self.runs.iter().map(|run| run.last as u32))
                .block(self.runs.iter().map(|run| run.cube as u32))
                .block(self.runs.iter().map(|run| run.place as u32));
        }
        io.end();
        Ok(io.finish())
    }
}

/// Lengths of axes, the fastest one first.
fn position(io: &mut Writer, axes: &[i64]) -> Result<()> {
    let lengths = axes
        .iter()
        .rev()
        .map(|&n| usize::try_from(n).ok().filter(|&n| n <= i32::MAX as usize));
    let lengths = lengths.collect::<Option<Vec<_>>>();
    io.position(&lengths.ok_or_else(|| unsupported!("the shape {axes:?} in a file that is not only read"))?);
    Ok(())
}

impl CubeHeader {
    /// One without coordinates.
    pub fn new(shape: Vec<i64>, tile: Vec<i64>, file: Option<usize>, offset: u64) -> Result<CubeHeader> {
        let mut values = Writer::part();
        Record::default().write(&mut values, "Record")?;
        Ok(CubeHeader {
            values: values.finish(),
            is_extensible: false,
            shape,
            tile,
            file,
            offset,
        })
    }
}
