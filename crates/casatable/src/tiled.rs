//! The tiled storage managers, which have the visibilities, flags and weights of nearly every Measurement Set.
//!
//! Cells are put together to cubes, with the row as the last axis, and cubes are cut into tiles. A tile is written as a
//! whole, for one column after the other. Note 260 of casacore leaves this format out. What is known here comes from
//! the files and from what casacore does with them, and docs/tiled.md has it in words.

use std::collections::HashMap;
use std::sync::Arc;

use bolide_base::Result;
use bolide_base::lock::Lock;
use bolide_gather::{Block, Encoding, Gather, Goal, Origin};
use smallvec::{SmallVec, smallvec};

use crate::aips::AipsIo;
use crate::cells::{Rows, Section};
use crate::description::{ColumnDescription, Manager, shape};
use crate::error::{damaged, unsupported};
use crate::manager::{Context, StorageManager, encoding};
use crate::record::{Record, Value, Values};
use crate::table::Table;

/// A cube, the first place in it, the number of rows from there on, and how many rows come before these.
type Part<'a> = (&'a Cube, u64, usize, usize);

/// Something for each axis. Cells hardly ever have more than three, and the rows are one more.
type Axes<T> = SmallVec<[T; 4]>;

struct Cube {
    /// The lengths of the axes, with the fastest one first.
    shape: Vec<u64>,
    tile: Vec<u64>,
    file: Option<usize>,
    /// Where its first tile starts.
    offset: u64,
    /// How many tiles come before the next one along each axis.
    tiles_apart: Vec<u64>,
    /// The bytes of a tile, and where each column starts in it.
    tile_bytes: u64,
    columns: Vec<u64>,
}

/// Where a row is.
enum Places {
    /// All rows are in the first cube.
    One,
    /// Every row has a cube of its own.
    Each,
    /// Up to each of these rows, there is a cube, and the place of that row in it.
    Runs {
        last: Vec<u64>,
        cubes: Vec<usize>,
        places: Vec<u64>,
    },
}

pub(crate) struct Tiled {
    context: Context,
    rows: u64,
    encodings: Vec<Encoding>,
    /// The place of a column of the manager in [`Cube::columns`], unless its values are in the header.
    order: Vec<Option<usize>>,
    /// The number of axes that a cell has.
    ndim: usize,
    cubes: Vec<Cube>,
    places: Places,
    files: Lock<HashMap<usize, Arc<dyn Origin>>>,
}

impl Tiled {
    pub fn open(
        context: Context,
        manager: &Manager,
        columns: &[Arc<ColumnDescription>],
        hypercolumns: &Record,
    ) -> Result<Tiled> {
        let bytes = context.read("")?;
        let mut io = AipsIo::new(&bytes, true);
        let object = io.start(&manager.kind)?;
        if manager.kind != "TiledShapeStMan" {
            io.position_object()?; // the shape of the tiles of new cubes
        }
        let base = io.start("TiledStMan")?;
        let is_big = base.version < 2 || io.bool()?;
        if is_big != context.is_big {
            return Err(damaged!("it has another order of bytes than the table"));
        }
        let is_long = base.version > 2;
        let number = |io: &mut AipsIo| if is_long { io.u64() } else { Ok(io.u32()?.into()) };
        io.u32()?; // the number of this manager
        let rows = number(&mut io)?;
        let n = io.u32()? as usize;
        if n != columns.len() {
            return Err(damaged!("it has {n} columns, but the table gives it {}", columns.len()));
        }
        io.list(n, 4, AipsIo::i32)?; // their types
        let name = io.string()?;
        number(&mut io)?; // the size of the cache
        let axes = io.u32()? as usize;

        // Of the columns that share tiles, the one with the largest values comes first. Among equals it is the last one,
        // because casacore sorts them the other way round and then reverses them.
        let data = data_columns(hypercolumns, &name, columns)?;
        let encodings = columns
            .iter()
            .map(|column| encoding(column.dtype, is_big))
            .collect::<Result<Vec<_>>>()?;
        let mut sorted = data.clone();
        let size = |&column: &usize| {
            if encodings[column] == Encoding::Bits {
                0
            } else {
                encodings[column].size()
            }
        };
        sorted.sort_by_key(size);
        sorted.reverse();
        let order = (0..n)
            .map(|column| sorted.iter().position(|&other| other == column))
            .collect();

        let n = number(&mut io)? as usize;
        let files = io.list(n, 1, |io| {
            if !io.bool()? {
                return Ok(None);
            }
            let version = io.u32()?;
            let number = io.u32()?;
            io.take(if version == 1 { 4 } else { 8 })?; // its length
            Ok(Some(number))
        })?;
        let n = number(&mut io)? as usize;
        let mut cubes = io.list(n, 20, |io| {
            let version = io.u32()?;
            Record::read(io)?; // the values of coordinates
            io.bool()?; // whether it can grow
            io.u32()?;
            let (shape, tile) = (io.position_object()?, io.position_object()?);
            let file = usize::try_from(io.i32()?).ok();
            let offset = if version == 1 { io.u32()?.into() } else { io.u64()? };
            let sizes = sorted.iter().map(|&column| encodings[column]);
            Cube::new(
                &shape,
                &tile,
                file.filter(|&file| files.get(file).is_some_and(Option::is_some)),
                offset,
                sizes,
            )
        })?;
        io.end(base)?;

        let places = match manager.kind.as_str() {
            "TiledColumnStMan" => Places::One,
            "TiledCellStMan" => Places::Each,
            _ => {
                io.position_object()?;
                let n = io.u32()? as usize;
                let long = |io: &mut AipsIo| number(io);
                let last = io.block(4, long)?;
                let cubes_of_rows = io.block(4, |io| Ok(io.u32()? as usize))?;
                let places = io.block(4, long)?;
                let is_right = last.len() == n && cubes_of_rows.len() == n && places.len() == n;
                if !is_right || !last.is_sorted() || cubes_of_rows.iter().any(|&cube| cube >= cubes.len()) {
                    return Err(damaged!("its map of rows contradicts itself"));
                }
                Places::Runs {
                    last,
                    cubes: cubes_of_rows,
                    places,
                }
            }
        };
        io.end(object)?;
        // The cube without data, which holds rows that nobody wrote, has no axes.
        let ndim = axes.checked_sub(if matches!(places, Places::Each) { 0 } else { 1 });
        let ndim = ndim
            .filter(|&n| n > 0)
            .ok_or_else(|| damaged!("its cells have no axes"))?;
        for cube in &mut cubes {
            if cube.shape.len() != axes {
                cube.file = None;
            }
        }
        Ok(Tiled {
            context,
            rows,
            encodings,
            order,
            ndim,
            cubes,
            places,
            files: Lock::default(),
        })
    }

    fn file(&self, number: usize) -> Result<Arc<dyn Origin>> {
        let mut files = self.files.lock();
        if let Some(file) = files.get(&number) {
            return Ok(file.clone());
        }
        let file = self.context.open(&format!("_TSM{number}"))?;
        files.insert(number, file.clone());
        Ok(file)
    }

    /// The cube of a row, its place there, and how many rows follow in the same way. Without a cube, nobody wrote them.
    fn find(&self, row: u64) -> Result<(Option<&Cube>, u64, u64)> {
        let (cube, place, rows) = match &self.places {
            Places::One => (self.cubes.first(), row, u64::MAX),
            Places::Each => (self.cubes.get(row as usize), 0, 1),
            Places::Runs { last, cubes, places } => {
                let i = last.partition_point(|&last| last < row);
                if i == last.len() {
                    return Ok((None, 0, u64::MAX));
                }
                let left = last[i] - row;
                // For rows that nobody has written, the place says nothing.
                let cube = self.cubes.get(cubes[i]).filter(|cube| cube.file.is_some());
                if cube.is_none() {
                    return Ok((None, 0, left + 1));
                }
                let place = places[i]
                    .checked_sub(left)
                    .ok_or_else(|| damaged!("row {row} is in front of its cube"))?;
                (cube, place, left + 1)
            }
        };
        let cube = cube.filter(|cube| cube.file.is_some());
        if let (Some(cube), false) = (cube, matches!(self.places, Places::Each)) {
            let left = cube.shape[self.ndim].checked_sub(place).filter(|&left| left > 0);
            let left = left.ok_or_else(|| damaged!("row {row} is behind its cube"))?;
            return Ok((Some(cube), place, rows.min(left)));
        }
        Ok((cube, place, rows))
    }

    /// The place of a column in a tile, and where its rows are. Rows that follow each other in the same cube are one
    /// part.
    fn parts(&self, column: usize, rows: &Rows, section: &Section) -> Result<(usize, Vec<Part<'_>>)> {
        let place_in_tile = self.order[column].ok_or_else(|| unsupported!("it is a coordinate of tiles"))?;
        let mut done = 0;
        let mut parts: Vec<Part> = Vec::new();
        for (mut row, mut n) in rows.runs() {
            while n > 0 {
                let (cube, place, left) = self.find(row)?;
                let cube = cube.ok_or_else(|| damaged!("row {row} has no value"))?;
                let lengths = section.shape.iter().map(|&n| n as u64);
                if !cube.shape[..self.ndim].iter().rev().copied().eq(lengths) {
                    return Err(crate::manager::other_shape(row, &cube.cell(self.ndim)?, &section.shape));
                }
                let count = n.min(usize::try_from(left).unwrap_or(usize::MAX));
                // Each window of frequencies has a cube of its own, and there its rows follow each other.
                match parts.last_mut() {
                    Some(last) if std::ptr::eq(last.0, cube) && last.1 + last.2 as u64 == place => last.2 += count,
                    _ => parts.push((cube, place, count, done)),
                }
                (row, n, done) = (row + count as u64, n - count, done + count);
            }
        }
        Ok((place_in_tile, parts))
    }
}

impl Cube {
    fn new(
        shape: &[i64],
        tile: &[i64],
        file: Option<usize>,
        offset: u64,
        columns: impl Iterator<Item = Encoding>,
    ) -> Result<Cube> {
        let cannot_be = || damaged!("a cube has the shape {shape:?} and tiles of {tile:?}");
        let lengths = |axes: &[i64]| axes.iter().map(|&n| u64::try_from(n).ok()).collect::<Option<Vec<_>>>();
        let (Some(axes), Some(mut tile_axes)) = (lengths(shape), lengths(tile)) else {
            return Err(cannot_be());
        };
        if file.is_none() || axes.is_empty() {
            tile_axes = vec![1; axes.len()];
        }
        if axes.len() != tile_axes.len() || tile_axes.contains(&0) {
            return Err(cannot_be());
        }
        let mut tiles_apart = Vec::with_capacity(axes.len());
        let mut tiles = 1u64;
        for (length, tile) in axes.iter().zip(&tile_axes) {
            tiles_apart.push(tiles);
            tiles = tiles.checked_mul(length.div_ceil(*tile).max(1)).ok_or_else(cannot_be)?;
        }
        let pixels = tile_axes
            .iter()
            .try_fold(1u64, |all, &n| all.checked_mul(n))
            .filter(|&n| n < 1 << 40);
        let pixels = pixels.ok_or_else(cannot_be)?;
        let mut tile_bytes = 0;
        let columns = columns.map(|encoding| {
            let start = tile_bytes;
            tile_bytes += if encoding == Encoding::Bits {
                pixels.div_ceil(8)
            } else {
                pixels * encoding.size() as u64
            };
            start
        });
        let columns = columns.collect();
        // Nothing overflows later when the last byte has a number.
        tiles
            .checked_mul(tile_bytes)
            .and_then(|bytes| bytes.checked_add(offset))
            .ok_or_else(cannot_be)?;
        Ok(Cube {
            shape: axes,
            tile: tile_axes,
            file,
            offset,
            tiles_apart,
            tile_bytes,
            columns,
        })
    }

    fn cell(&self, ndim: usize) -> Result<Vec<usize>> {
        let axes: Vec<i64> = self.shape[..ndim].iter().map(|&n| n as i64).collect();
        shape(&axes)
    }

    /// Call `add` for all that rows of this cube have in its tiles. `rows` says where some of them begin, how many follow
    /// each other there, and which of the results they are.
    fn each_block(
        &self,
        mut add: impl FnMut(Block) -> Result<()>,
        column: usize,
        section: &Section,
        mut rows: impl Iterator<Item = (u64, usize, usize)>,
    ) -> Result<()> {
        let ndim = section.spans.len();
        if self.shape.len() == ndim || self.tile[..ndim] != self.shape[..ndim] {
            return rows.try_for_each(|rows| self.each_tile(&mut add, column, section, rows));
        }
        // The cells follow each other in a tile. That is worth its own way, because rows often alternate with others.
        let (size, tile) = (section.len(), self.tile[ndim]);
        let apart = self.tile[..ndim].iter().product::<u64>();
        let cell = section.block(self.offset + self.columns[column], 0, 0, 1);
        for (mut place, count, first) in rows {
            let mut done = 0;
            while done < count {
                let inside = place % tile;
                let here = (count - done).min(usize::try_from(tile - inside).unwrap_or(usize::MAX));
                let mut block = cell.clone();
                block.base += place / tile * self.tile_bytes;
                block.from += inside * apart;
                block.to = (first + done) * size;
                block.repeat(here, apart, size);
                add(block)?;
                (place, done) = (place + here as u64, done + here);
            }
        }
        Ok(())
    }

    /// The same for tiles that do not have whole cells, or only one.
    fn each_tile(
        &self,
        mut add: impl FnMut(Block) -> Result<()>,
        column: usize,
        section: &Section,
        (place, count, first): (u64, usize, usize),
    ) -> Result<()> {
        let (ndim, to) = (section.spans.len(), first * section.len());
        // One entry per axis, the fastest one first: where the section starts, how many places it has, how far they are
        // apart, and how far apart the results are.
        let mut size = 1;
        let mut axes: Axes<(u64, u64, u64, usize)> = Axes::new();
        for span in section.spans.iter().rev() {
            axes.push((span.start as u64, span.count as u64, span.step as u64, size));
            size *= span.count;
        }
        if self.shape.len() > ndim {
            axes.push((place, count as u64, 1, size));
        }
        let mut pixels_apart = Axes::<u64>::new();
        self.tile.iter().fold(1, |apart, &length| {
            pixels_apart.push(apart);
            apart * length
        });
        // Counts through the tiles like an odometer, by the first place of the section in each of them.
        let mut done: Axes<u64> = smallvec![0; axes.len()];
        loop {
            let (mut tile, mut from, mut start, mut parts) = (0, 0, to, Axes::<u64>::new());
            for (axis, &(first, count, step, apart)) in axes.iter().enumerate() {
                let at = first + done[axis] * step;
                let (number, inside) = (at / self.tile[axis], at % self.tile[axis]);
                let here = (self.tile[axis] - inside).div_ceil(step).min(count - done[axis]);
                tile += number * self.tiles_apart[axis];
                from += inside * pixels_apart[axis];
                start += done[axis] as usize * apart;
                parts.push(here);
            }
            let mut block = Block::run(
                self.offset + tile * self.tile_bytes + self.columns[column],
                from,
                start,
                1,
            );
            for (axis, &here) in parts.iter().enumerate() {
                block.repeat(here as usize, axes[axis].2 * pixels_apart[axis], axes[axis].3);
            }
            add(block)?;
            let mut axis = 0;
            loop {
                if axis == axes.len() {
                    return Ok(());
                }
                done[axis] += parts[axis];
                if done[axis] < axes[axis].1 {
                    break;
                }
                done[axis] = 0;
                axis += 1;
            }
        }
    }
}

impl StorageManager for Tiled {
    fn rows(&self) -> Option<u64> {
        Some(self.rows)
    }

    fn shape(&self, _table: &Table, _column: usize, row: u64) -> Result<Option<Vec<usize>>> {
        self.find(row)?.0.map(|cube| cube.cell(self.ndim)).transpose()
    }

    fn read(&self, _table: &Table, column: usize, rows: &Rows, section: &Section, mut goal: Goal) -> Result<()> {
        let (encoding, size) = (self.encodings[column], section.len());
        let (place_in_tile, parts) = self.parts(column, rows, section)?;
        let bytes = encoding.size() * size;
        let mut open: Option<(usize, Arc<dyn Origin>)> = None;
        for same in parts.chunk_by(|a, b| a.0.file == b.0.file) {
            let number = same[0].0.file.expect("only cubes with files are found");
            if open.as_ref().is_none_or(|open| open.0 != number) {
                open = Some((number, self.file(number)?));
            }
            let source = &open.as_ref().expect("it was just opened").1;
            let (first, last) = (same[0].3, same[same.len() - 1]);
            let goal = goal.part(first * bytes..(last.3 + last.2) * bytes);
            let mut gather = Gather::new(source, encoding, goal);
            for same in same.chunk_by(|a, b| std::ptr::eq(a.0, b.0)) {
                let rows = same.iter().map(|&(_, place, count, done)| (place, count, done - first));
                same[0]
                    .0
                    .each_block(|block| gather.add(block), place_in_tile, section, rows)?;
            }
            gather.finish()?;
        }
        Ok(())
    }

    fn write(
        &self,
        _table: &Table,
        column: usize,
        rows: &Rows,
        section: &Section,
        values: &[u8],
        threads: usize,
    ) -> Result<()> {
        let (place_in_tile, mut parts) = self.parts(column, rows, section)?;
        parts.sort_by_key(|part| part.0.file);
        for same in parts.chunk_by(|a, b| a.0.file == b.0.file) {
            let number = same[0].0.file.expect("only cubes with files are found");
            let mut blocks = Vec::new();
            let mut add = |block| {
                blocks.push(block);
                Ok(())
            };
            for &(cube, place, count, done) in same {
                cube.each_block(&mut add, place_in_tile, section, [(place, count, done)].into_iter())?;
            }
            let file = format!("_TSM{number}");
            self.context
                .put(&file, self.encodings[column], blocks, values, threads)?;
        }
        Ok(())
    }

    fn strings(&self, _table: &Table, _column: usize, _rows: &Rows) -> Result<Vec<Vec<String>>> {
        Err(unsupported!("tiles have no strings"))
    }

    fn rows_together(&self, _table: &Table, _column: usize) -> u64 {
        // Cubes of one table have tiles of about the same height.
        self.cubes
            .iter()
            .filter(|cube| cube.file.is_some())
            .filter_map(|cube| cube.tile.get(self.ndim))
            .max()
            .copied()
            .unwrap_or(1)
    }
}

/// The columns that have their values in tiles, in the order of the hypercolumn, if the table describes it.
fn data_columns(hypercolumns: &Record, name: &str, columns: &[Arc<ColumnDescription>]) -> Result<Vec<usize>> {
    let Some(Value::Record(hypercolumn)) = hypercolumns.get(&format!("Hypercolumn_{name}")) else {
        return Ok((0..columns.len()).collect());
    };
    let Some(Value::Array {
        values: Values::String(names),
        ..
    }) = hypercolumn.get("data")
    else {
        return Err(damaged!("the hypercolumn {name} does not name its columns"));
    };
    let place = |name: &String| columns.iter().position(|column| column.name == *name);
    let missing = |name: &String| damaged!("the column {name} is not in its hypercolumn");
    names
        .iter()
        .map(|name| place(name).ok_or_else(|| missing(name)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cube_that_cannot_be() {
        let new = |shape: &[i64], tile: &[i64]| Cube::new(shape, tile, Some(0), 0, [Encoding::Bits].into_iter());
        assert!(new(&[4, 64, 100], &[4, 32, 10]).is_ok());
        assert!(new(&[4, 64], &[4, 0]).is_err());
        assert!(new(&[-4, 64], &[4, 2]).is_err());
        assert!(new(&[i64::MAX, i64::MAX], &[1, 1]).is_err());
    }
}
