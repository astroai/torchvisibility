//! The tiled storage managers, which have the visibilities, flags and weights of nearly every Measurement Set.
//!
//! Cells are put together to cubes, with the row as the last axis, and cubes are cut into tiles. A tile is written as a
//! whole, for one column after the other. Note 260 of casacore leaves this format out. What is known here comes from
//! the files and from what casacore does with them, and docs/tiled.md has it in words.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use bolide_base::lock::Lock;
use bolide_base::{DType, Result};
use bolide_gather::{Block, Encoding, Gather, Goal, Origin, scatter};
use smallvec::{SmallVec, smallvec};

use crate::aips::{AipsIo, Writer};
use crate::cells::{Rows, Section};
use crate::create::tile;
use crate::description::{ColumnDescription, Manager, shape};
use crate::error::{argument, damaged, unsupported};
use crate::manager::{Context, Edit, StorageManager, encoding, other_shape};
use crate::record::{DataType, Record, Value, Values};
use crate::table::Table;
use crate::tiled_header::{CubeHeader, DATA, Header, Run, SHAPE};

/// A cube, the first place in it, the number of rows from there on, and how many rows come before these.
type Part<'a> = (&'a Cube, u64, usize, usize);

/// The one that has a cube for every row.
const CELL: &str = "TiledCellStMan";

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
    Runs(Vec<Run>),
}

/// A column whose values are in the header.
struct Coordinate {
    /// The axis with a value for each of its places. Without one, there is one value for the whole cube.
    axis: Option<usize>,
    dtype: DataType,
    /// The values for each cube, if somebody has given some.
    values: Vec<Option<Vec<u8>>>,
}

pub(crate) struct Tiled {
    context: Context,
    rows: u64,
    kind: String,
    encodings: Vec<Encoding>,
    /// Those of the columns that are in tiles, in the order in which a tile has them.
    in_tiles: Vec<Encoding>,
    /// The place of a column of the manager in [`Cube::columns`], unless its values are in the header.
    order: Vec<Option<usize>>,
    /// The other columns, which say something about each cube or about the places on one of its axes.
    coordinates: Vec<Option<Coordinate>>,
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
        let header = Header::read(&context.read("")?, &manager.kind)?;
        if header.is_big != context.is_big {
            return Err(damaged!("it has another order of bytes than the table"));
        }
        let n = header.about.types.len();
        if n != columns.len() {
            return Err(damaged!("it has {n} columns, but the table gives it {}", columns.len()));
        }
        // Of the columns that share tiles, the one with the largest values comes first. Among equals it is the last one,
        // because casacore sorts them the other way round and then reverses them.
        let encodings = columns
            .iter()
            .map(|column| encoding(column.dtype, header.is_big))
            .collect::<Result<Vec<_>>>()?;
        let (data, coordinates) = data_columns(hypercolumns, &header.about.name, columns)?;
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
        let order: Vec<_> = (0..n)
            .map(|column| sorted.iter().position(|&other| other == column))
            .collect();
        let in_tiles: Vec<_> = sorted.iter().map(|&column| encodings[column]).collect();

        let mut cubes = header
            .cubes
            .iter()
            .map(|cube| Cube::new(cube, &in_tiles))
            .collect::<Result<Vec<_>>>()?;
        // Everything that is no axis of a cell is one for rows, of which most have a single one or none.
        let axes = header.about.axes;
        let ndim = match manager.kind.as_str() {
            CELL => Some(axes),
            DATA => data
                .first()
                .and_then(|&column| columns[column].ndim)
                .filter(|&ndim| ndim < axes),
            _ => axes.checked_sub(1),
        };
        let ndim = ndim
            .filter(|&n| n > 0)
            .ok_or_else(|| damaged!("its cells have no axes"))?;
        for cube in &mut cubes {
            // The cube without data, which holds rows that nobody wrote, has no axes.
            if cube.shape.len() != axes {
                cube.file = None;
            }
        }
        let places = match manager.kind.as_str() {
            "TiledColumnStMan" => Places::One,
            CELL => Places::Each,
            DATA => {
                let run = |pair: &[(u64, usize, u64)]| {
                    let (first, cube, place) = pair[0];
                    let last = pair[1].0.checked_sub(1).filter(|&last| last >= first)?;
                    let before = cubes[cube].rows_apart(ndim).checked_mul(place)?;
                    let place = before.checked_add(last - first)?;
                    Some(Run { last, cube, place })
                };
                Places::Runs(header.chunks.windows(2).filter_map(run).collect())
            }
            _ => Places::Runs(header.runs),
        };
        let coordinate = |(column, order): (usize, &Option<usize>)| {
            if order.is_some() {
                return Ok(None);
            }
            let about = &columns[column];
            let values = header.cubes.iter().map(|cube| {
                let record = Record::read(&mut AipsIo::part(&cube.values))?;
                record
                    .get(&about.name)
                    .map(|value| native(value, about.dtype))
                    .transpose()
            });
            Ok(Some(Coordinate {
                axis: coordinates.iter().position(|name| *name == about.name),
                dtype: about.dtype,
                values: values.collect::<Result<_>>()?,
            }))
        };
        let coordinates = order.iter().enumerate().map(coordinate).collect::<Result<_>>()?;
        Ok(Tiled {
            context,
            rows: header.rows,
            kind: header.kind,
            encodings,
            in_tiles,
            order,
            coordinates,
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
            Places::Runs(runs) => {
                let i = runs.partition_point(|run| run.last < row);
                let Some(run) = runs.get(i) else {
                    return Ok((None, 0, u64::MAX));
                };
                let left = run.last - row;
                // For rows that nobody has written, the place says nothing.
                let cube = self.cubes.get(run.cube).filter(|cube| cube.file.is_some());
                if cube.is_none() {
                    return Ok((None, 0, left + 1));
                }
                let place = run
                    .place
                    .checked_sub(left)
                    .ok_or_else(|| damaged!("row {row} is in front of its cube"))?;
                (cube, place, left + 1)
            }
        };
        let cube = cube.filter(|cube| cube.file.is_some());
        if let (Some(cube), false) = (cube, matches!(self.places, Places::Each)) {
            let in_cube: u64 = cube.shape[self.ndim..].iter().product();
            let left = in_cube.checked_sub(place).filter(|&left| left > 0);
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
                    return Err(other_shape(row, &cube.cell(self.ndim)?, &section.shape));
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
    /// `columns` are in the order in which a tile has them.
    fn new(header: &CubeHeader, columns: &[Encoding]) -> Result<Cube> {
        let CubeHeader {
            shape,
            tile,
            file,
            offset,
            ..
        } = header;
        let (file, offset) = (*file, *offset);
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
        // From here on, no product of lengths can be too large.
        axes.iter()
            .try_fold(1u64, |all, &n| all.checked_mul(n.max(1)))
            .ok_or_else(cannot_be)?;
        let mut tile_bytes = 0;
        let columns = columns.iter().map(|encoding| {
            let start = tile_bytes;
            tile_bytes += if *encoding == Encoding::Bits {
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

    /// So many bytes have all of its tiles.
    fn bytes(&self) -> u64 {
        let tiles = self.shape.iter().zip(&self.tile);
        tiles.map(|(length, tile)| length.div_ceil(*tile)).product::<u64>() * self.tile_bytes
    }

    /// How many rows are between two places on the last axis, if cells have so many axes.
    fn rows_apart(&self, ndim: usize) -> u64 {
        let axes = self.shape.get(ndim..).unwrap_or_default();
        axes.split_last().map_or(1, |(_, others)| others.iter().product())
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
        if self.shape.len() != ndim + 1 || self.tile[..ndim] != self.shape[..ndim] {
            // If rows have several axes, they go along the first one of these at a time.
            let length = if self.shape.len() > ndim + 1 {
                self.shape[ndim]
            } else {
                u64::MAX
            };
            return rows.try_for_each(|(mut place, mut count, mut first)| {
                while count > 0 {
                    let here = count.min(usize::try_from(length - place % length).unwrap_or(usize::MAX));
                    self.each_tile(&mut add, column, section, (place, here, first))?;
                    (place, count, first) = (place + here as u64, count - here, first + here);
                }
                Ok(())
            });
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
        let mut place = place;
        for (axis, &length) in self.shape.iter().enumerate().skip(ndim) {
            let is_last = axis + 1 == self.shape.len();
            let at = if is_last { place } else { place % length };
            axes.push((at, if axis == ndim { count as u64 } else { 1 }, 1, size));
            place /= length;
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

impl Tiled {
    fn read_coordinate(&self, coordinate: &Coordinate, rows: &Rows, section: &Section, out: &mut [u8]) -> Result<()> {
        let size = coordinate.dtype.dtype().map_or(0, DType::size);
        let as_it_is = Encoding::Plain { size, swapped: None };
        let mut done = 0;
        for (mut row, mut n) in rows.runs() {
            while n > 0 {
                let (cube, place, left) = self.find(row)?;
                let cube = cube.ok_or_else(|| damaged!("row {row} has no value"))?;
                let number = self.cubes.iter().position(|other| std::ptr::eq(other, cube));
                let values = number.and_then(|number| coordinate.values[number].as_ref());
                let values = values.ok_or_else(|| damaged!("the coordinates of row {row} have no values"))?;
                let count = n.min(usize::try_from(left).unwrap_or(usize::MAX));
                for i in 0..count {
                    // The first value for this row.
                    let from = match coordinate.axis {
                        None => 0,
                        Some(axis) if axis < self.ndim => {
                            let length = cube.shape[axis] as usize;
                            if section.shape != [length] {
                                return Err(other_shape(row, &[length], &section.shape));
                            }
                            0
                        }
                        Some(axis) => {
                            let apart: u64 = cube.shape[self.ndim..axis].iter().product();
                            let at = (place + i as u64) / apart;
                            if axis + 1 < cube.shape.len() {
                                at % cube.shape[axis]
                            } else {
                                at
                            }
                        }
                    };
                    let block = section.block(0, from, (done + i) * section.len(), 1);
                    scatter(values, 0, &block, as_it_is, out)?;
                }
                (row, n, done) = (row + count as u64, n - count, done + count);
            }
        }
        Ok(())
    }
}

/// What it takes to have more rows.
impl Tiled {
    /// More rows for a cube, whose cells are zero. It can only grow at the end of its file.
    fn grow(&self, header: &mut Header, cube: usize, rows: u64) -> Result<()> {
        let about = &mut header.cubes[cube];
        let (before, axis) = (Cube::new(about, &self.in_tiles)?, self.ndim);
        about.shape[axis] = rows as i64;
        let after = Cube::new(about, &self.in_tiles)?;
        let file = about.file.ok_or_else(|| damaged!("a cube has no file"))?;
        let [start, end] = [&before, &after].map(|cube| cube.offset + cube.bytes());
        if !about.is_extensible || header.files[file] != Some(start) {
            return Err(unsupported!("one of its cubes cannot grow"));
        }
        header.files[file] = Some(end);
        self.context.grow(&format!("_TSM{file}"), start, end)
    }

    /// The shape of the tiles of a new cube, which has so many rows if they are one of its axes. Both have the fastest
    /// axis first.
    fn new_tile(&self, header: &Header, shape: &[usize], rows: Option<u64>) -> Vec<i64> {
        let axes = shape.iter().rev().map(|&n| Some(n as i64));
        let axes: Vec<_> = axes.chain(rows.map(|_| None)).collect();
        if header.tile.len() == axes.len() {
            // casacore takes it as it is, but no axis is longer than that of the cube. A zero stands for all of it.
            let length = |(&tile, axis): (&i64, &Option<i64>)| match axis {
                Some(n) if tile <= 0 || tile > *n => *n,
                _ => tile.max(1),
            };
            return header.tile.iter().zip(&axes).map(length).collect();
        }
        let bits = self.in_tiles.iter().map(|encoding| match encoding {
            Encoding::Bits => 1,
            Encoding::Plain { size, .. } => size * 8,
        });
        let mut tile = tile(shape, bits.sum(), rows.unwrap_or(1));
        tile.truncate(axes.len());
        tile
    }

    /// The new rows are in a cube with this shape.
    fn add_run(&self, header: &mut Header, rows: &Range<u64>, shape: &[usize]) -> Result<()> {
        let axes: Vec<i64> = shape.iter().rev().map(|&n| n as i64).collect();
        let is_same = |cube: &CubeHeader| cube.file.is_some() && cube.shape.get(..self.ndim) == Some(&axes);
        let number = header.cubes.iter().position(is_same).unwrap_or(header.cubes.len());
        let count = rows.end - rows.start;
        if number == header.cubes.len() {
            let tile = self.new_tile(header, shape, Some(count));
            let file = header.files.len().max(number);
            let mut cube = CubeHeader::new([&axes[..], &[0]].concat(), tile, Some(file), 0)?;
            cube.is_extensible = true;
            header.cubes.push(cube);
            header.files.resize(file, None);
            header.files.push(Some(0));
            self.context.create(&format!("_TSM{file}"))?;
        }
        let place = header.cubes[number].shape[self.ndim] as u64;
        self.grow(header, number, place + count)?;
        let next = header.runs.last().map_or(0, |run| run.last + 1);
        if next < rows.start {
            // Nobody has written these.
            header.runs.push(Run {
                last: rows.start - 1,
                cube: 0,
                place: 0,
            });
        }
        match header.runs.last_mut() {
            Some(run) if run.cube == number && run.place + 1 == place => {
                (run.last, run.place) = (rows.end - 1, place + count - 1)
            }
            _ => header.runs.push(Run {
                last: rows.end - 1,
                cube: number,
                place: place + count - 1,
            }),
        }
        Ok(())
    }

    /// Every new row has a cube of its own, all in the first file.
    fn add_cells(&self, header: &mut Header, rows: &Range<u64>, shape: Option<&Vec<usize>>) -> Result<()> {
        let nothing = Vec::new();
        let shape = shape.unwrap_or(&nothing);
        let tile = self.new_tile(header, shape, None);
        let axes: Vec<i64> = shape.iter().rev().map(|&n| n as i64).collect();
        let first = header.files.first().copied().flatten();
        let start = first.ok_or_else(|| damaged!("it has no file for its cubes"))?;
        let mut end = start;
        for _ in rows.clone() {
            let offset = if shape.is_empty() { 0 } else { end };
            let cube = CubeHeader::new(axes.clone(), tile.clone(), Some(0), offset)?;
            if !shape.is_empty() {
                end += Cube::new(&cube, &self.in_tiles)?.bytes();
            }
            header.cubes.push(cube);
        }
        header.files[0] = Some(end);
        self.context.grow("_TSM0", start, end)
    }
}

impl StorageManager for Tiled {
    fn rows(&self) -> Option<u64> {
        Some(self.rows)
    }

    fn shape(&self, _table: &Table, column: usize, row: u64) -> Result<Option<Vec<usize>>> {
        let Some(cube) = self.find(row)?.0 else { return Ok(None) };
        match &self.coordinates[column] {
            None => cube.cell(self.ndim).map(Some),
            Some(Coordinate { axis: Some(axis), .. }) => Ok(Some(vec![cube.shape[*axis] as usize])),
            Some(_) => Err(damaged!("nothing says which axis has these arrays")),
        }
    }

    fn read(&self, _table: &Table, column: usize, rows: &Rows, section: &Section, mut goal: Goal) -> Result<()> {
        if let Some(coordinate) = &self.coordinates[column] {
            let Some(out) = goal.memory() else { return Ok(()) };
            return self.read_coordinate(coordinate, rows, section, out);
        }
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

    fn extend(&self, _table: &Table, rows: Range<u64>, shapes: &[Option<Vec<usize>>]) -> Result<Option<Edit>> {
        if self.order.contains(&None) {
            return Err(unsupported!(
                "its tiles have coordinates, and new rows would need some as well"
            ));
        }
        if self.kind == DATA {
            return Err(unsupported!(
                "somebody would have to say in which of its cubes new rows are"
            ));
        }
        let mut header = Header::read(&self.context.read("")?, &self.kind)?;
        if header.rows < rows.start {
            return Err(damaged!(
                "it has {} rows, and the table has {}",
                header.rows,
                rows.start
            ));
        }
        header.rows = rows.end;
        // All of its columns have cells of the same shape.
        let mut given = shapes.iter().flatten();
        let shape = given.next();
        if let Some(other) = given.find(|other| Some(*other) != shape) {
            return Err(argument!(
                "its columns share their tiles, so their shapes cannot be {shape:?} and {other:?}"
            ));
        }
        if let Some(shape) = shape
            && (shape.len() != self.ndim || shape.iter().any(|n| !(1..=i32::MAX as usize).contains(n)))
        {
            return Err(argument!(
                "its cells have {} axes, and none can have the shape {shape:?}",
                self.ndim
            ));
        }
        // An earlier try can have left rows that the table does not know.
        match (self.kind.as_str(), shape) {
            (SHAPE, _) => {
                let i = header.runs.partition_point(|run| run.last < rows.start);
                let first = i.checked_sub(1).map_or(0, |i| header.runs[i].last + 1);
                if let Some(run) = header.runs.get_mut(i).filter(|_| first < rows.start) {
                    run.place = run.place.saturating_sub(run.last + 1 - rows.start);
                    run.last = rows.start - 1;
                }
                header.runs.truncate(if first < rows.start { i + 1 } else { i });
                if let Some(shape) = shape {
                    self.add_run(&mut header, &rows, shape)?;
                }
            }
            (CELL, _) => {
                header.cubes.truncate(rows.start as usize);
                self.add_cells(&mut header, &rows, shape)?;
            }
            _ => {
                let cube = self.cubes.first().ok_or_else(|| damaged!("it has no cube"))?;
                let cell = cube.cell(self.ndim)?;
                if let Some(shape) = shape.filter(|shape| **shape != cell) {
                    return Err(other_shape(0, &cell, shape));
                }
                self.grow(&mut header, 0, rows.end)?;
            }
        }
        Ok(Some((0, header.write()?)))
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

/// The columns that have their values in tiles, in the order of the hypercolumn, if the table describes it, and the names
/// of those that have the coordinates of its axes.
fn data_columns<'a>(
    hypercolumns: &'a Record,
    name: &str,
    columns: &[Arc<ColumnDescription>],
) -> Result<(Vec<usize>, &'a [String])> {
    let Some(Value::Record(hypercolumn)) = hypercolumns.get(&format!("Hypercolumn_{name}")) else {
        return Ok(((0..columns.len()).collect(), &[]));
    };
    let names = |field: &str| match hypercolumn.get(field) {
        Some(Value::Array {
            values: Values::String(names),
            ..
        }) => Some(names.as_slice()),
        _ => None,
    };
    let data = names("data").ok_or_else(|| damaged!("the hypercolumn {name} does not name its columns"))?;
    let place = |name: &String| columns.iter().position(|column| column.name == *name);
    let missing = |name: &String| damaged!("the column {name} is not in its hypercolumn");
    let data = data.iter().map(|name| place(name).ok_or_else(|| missing(name)));
    Ok((data.collect::<Result<_>>()?, names("coord").unwrap_or_default()))
}

/// The numbers of a keyword as this machine has them, with a byte for each boolean.
fn native(value: &Value, dtype: DataType) -> Result<Vec<u8>> {
    let values = match value {
        Value::Scalar(_, values) | Value::Array { values, .. } => values,
        _ => return Err(damaged!("a coordinate has no numbers")),
    };
    if let Values::Bool(values) = values {
        return Ok(values.iter().map(|&value| value.into()).collect());
    }
    let mut io = Writer::new(cfg!(target_endian = "big"));
    values.write(&mut io, dtype)?;
    Ok(io.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cube_that_cannot_be() {
        let new = |shape: &[i64], tile: &[i64]| {
            let header = CubeHeader::new(shape.to_vec(), tile.to_vec(), Some(0), 0).unwrap();
            Cube::new(&header, &[Encoding::Bits])
        };
        assert!(new(&[4, 64, 100], &[4, 32, 10]).is_ok());
        assert!(new(&[4, 64], &[4, 0]).is_err());
        assert!(new(&[-4, 64], &[4, 2]).is_err());
        assert!(new(&[i64::MAX, i64::MAX], &[1, 1]).is_err());
    }
}
