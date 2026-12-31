//! New tables, and new columns for tables that are there.
//!
//! Numbers and strings go to a StandardStMan, and arrays that are large to a TiledShapeStMan for each column. Both are
//! what CASA uses for these. Every reader knows them, and tiles can be written by many threads at the same time.

use std::collections::hash_map::RandomState;
use std::fs::{self, File};
use std::hash::BuildHasher;
use std::path::{Path, PathBuf};

use bolide_base::system::FileExt;
use bolide_base::{Error, Result, publish};

use crate::aips::Writer;
use crate::cells::{Rows, Section, volume};
use crate::description::{ColumnDescription, Manager, new_table};
use crate::dysco::{Dysco, Together, new_file};
use crate::error::argument;
use crate::lock::new_lock;
use crate::record::{DataType, Record, Value};
use crate::standard;
use crate::table::Table;
use crate::tiled_header::{About, CubeHeader, Header, Run, SHAPE};

/// Bytes in front of the buckets of StandardStMan.
const HEADER: usize = 512;
/// What is in front of the strings in a bucket.
const STRING_HEADER: usize = 16;
/// Buckets have about so many bytes if there are enough rows, and never less than the second number.
const BUCKET: usize = 1 << 17;
const LEAST_BUCKET: usize = 128;
/// Even a small table has room for a few more rows, as with casacore.
const LEAST_ROWS: usize = 32;
/// About so many bytes are in one tile, and at least so many rows, if there are enough.
const TILE: usize = 1 << 20;
const ROWS_IN_TILE: usize = 32;

/// A column that is not there yet.
#[derive(Clone, Debug)]
pub struct NewColumn {
    pub name: String,
    pub comment: String,
    pub keywords: Record,
    pub cells: Cells,
}

/// Cells whose numbers are in the order of this machine, with a byte for each boolean. The shapes have the slowest axis
/// first.
#[derive(Clone, Debug)]
pub enum Cells {
    /// Every row has a number, or an array of this shape. Without any values they are zero.
    Same {
        dtype: DataType,
        shape: Vec<usize>,
        values: Vec<u8>,
    },
    /// Every row has an array that is large. So many rows after each other have each of these shapes, or nothing. All of
    /// it is zero before somebody writes it with [`Column::write`](crate::Column::write).
    Tiles {
        dtype: DataType,
        ndim: usize,
        shapes: Vec<(u64, Option<Vec<usize>>)>,
    },
    /// Every row has an array of this shape, with channels and polarizations, which DyscoStMan rounds to a few bits.
    /// Before somebody writes it, it is zero.
    Rounded {
        dtype: DataType,
        shape: Vec<usize>,
        how: Dysco,
        together: Together,
    },
    /// Every row has a small array of any shape, or nothing.
    Any {
        dtype: DataType,
        ndim: Option<usize>,
        values: Vec<Option<(Vec<usize>, Vec<u8>)>>,
    },
    Strings(Vec<String>),
    /// Arrays of strings, or nothing.
    Texts {
        ndim: Option<usize>,
        values: Vec<Option<(Vec<usize>, Vec<String>)>>,
    },
}

/// A table that is not there yet.
#[derive(Clone, Debug, Default)]
pub struct NewTable {
    /// What it is, such as `Measurement Set`, and a line for whoever looks into its folder.
    pub kind: String,
    pub readme: String,
    pub keywords: Record,
    pub rows: u64,
    pub columns: Vec<NewColumn>,
    pub subtables: Vec<(String, NewTable)>,
}

/// A table or another folder under a hidden name, which gets its own when everything is there. Without
/// [`publish`](Draft::publish), it is gone when this is dropped.
pub struct Draft {
    path: PathBuf,
    target: PathBuf,
    replaces: bool,
    signs: &'static [&'static str],
    is_published: bool,
    process: u32,
}

impl NewColumn {
    pub fn new(name: &str, cells: Cells) -> NewColumn {
        NewColumn {
            name: name.to_owned(),
            comment: String::new(),
            keywords: Record::default(),
            cells,
        }
    }

    pub(crate) fn description(&self) -> ColumnDescription {
        let (dtype, ndim, shape, is_array) = match &self.cells {
            Cells::Same { dtype, shape, .. } if shape.is_empty() => (*dtype, None, None, false),
            Cells::Same { dtype, shape, .. } | Cells::Rounded { dtype, shape, .. } => {
                (*dtype, Some(shape.len()), Some(shape.clone()), true)
            }
            Cells::Tiles { dtype, ndim, .. } => (*dtype, Some(*ndim), None, true),
            Cells::Any { dtype, ndim, .. } => (*dtype, *ndim, None, true),
            Cells::Strings(_) => (DataType::String, None, None, false),
            Cells::Texts { ndim, .. } => (DataType::String, *ndim, None, true),
        };
        ColumnDescription {
            name: self.name.clone(),
            comment: self.comment.clone(),
            dtype,
            is_array,
            ndim,
            is_direct: shape.is_some(),
            shape,
            keywords: self.keywords.clone(),
            max_length: 0,
        }
    }

    /// Whether it has a storage manager of its own.
    fn is_large(&self) -> bool {
        matches!(self.cells, Cells::Tiles { .. } | Cells::Rounded { .. })
    }

    /// Whether there is something for each of so many rows, and it has the size that it should have.
    pub(crate) fn check(&self, rows: u64) -> Result<()> {
        let is_sized = |dtype: DataType, shape: &[usize], values: &[u8]| {
            let size = dtype.dtype().map_or(0, |dtype| dtype.size());
            Ok::<_, Error>(size > 0 && volume(shape)?.checked_mul(size) == Some(values.len()))
        };
        let (found, is_right) = match &self.cells {
            Cells::Same { dtype, shape, values } => {
                let all = [&[rows as usize], shape.as_slice()].concat();
                let is_right = values.is_empty() && dtype.dtype().is_some() || is_sized(*dtype, &all, values)?;
                (rows, is_right)
            }
            Cells::Tiles { dtype, ndim, shapes } => {
                let is_right = |shape: &Vec<usize>| shape.len() == *ndim && !shape.contains(&0);
                let is_right = dtype.dtype().is_some()
                    && *ndim > 0
                    && shapes.iter().all(|(_, shape)| shape.as_ref().is_none_or(is_right));
                (shapes.iter().map(|(rows, _)| rows).sum(), is_right)
            }
            // Whoever writes the header checks the shape.
            Cells::Rounded { .. } => (rows, true),
            Cells::Any { dtype, ndim, values } => {
                let mut is_right = true;
                for (shape, values) in values.iter().flatten() {
                    is_right &= is_sized(*dtype, shape, values)? && ndim.is_none_or(|ndim| ndim == shape.len());
                }
                (values.len() as u64, is_right)
            }
            Cells::Strings(values) => (values.len() as u64, true),
            Cells::Texts { ndim, values } => {
                let mut is_right = true;
                for (shape, values) in values.iter().flatten() {
                    is_right &= volume(shape)? == values.len() && ndim.is_none_or(|ndim| ndim == shape.len());
                }
                (values.len() as u64, is_right)
            }
        };
        if !is_right {
            return Err(argument!(
                "the column {}: its values do not have the shapes that it says",
                self.name
            ));
        }
        if found != rows {
            return Err(argument!(
                "the column {} has {found} rows, and the table {rows}",
                self.name
            ));
        }
        Ok(())
    }
}

/// What a storage manager has for `table.dat`, after its files are written.
pub(crate) fn storage(
    folder: &Path,
    number: u32,
    rows: u64,
    is_big: bool,
    columns: &[(usize, &NewColumn)],
) -> Result<Manager> {
    let (kind, notes) = match columns {
        [(_, column)] => match &column.cells {
            Cells::Tiles { .. } => ("TiledShapeStMan", tiled(folder, number, rows, is_big, column)?),
            Cells::Rounded {
                dtype,
                shape,
                how,
                together,
            } => {
                let (header, size) = new_file(&column.name, *how, *dtype, shape, *together, rows)?;
                let file = create(folder, format!("table.f{number}"))?;
                file.write(&header, 0)?;
                file.grow(size)?;
                ("DyscoStMan", Vec::new())
            }
            _ => ("StandardStMan", standard(folder, number, rows, is_big, columns)?),
        },
        _ => ("StandardStMan", standard(folder, number, rows, is_big, columns)?),
    };
    Ok(Manager {
        kind: kind.to_owned(),
        number,
        notes,
        columns: columns.iter().map(|column| column.0).collect(),
    })
}

fn create(folder: &Path, name: String) -> Result<Named> {
    let path = folder.join(name);
    match File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&path)
    {
        Ok(file) => Ok(Named(file, path)),
        Err(error) => Err(Error::io(&path, &error)),
    }
}

/// A new file, whose errors have its name.
struct Named(File, PathBuf);

impl Named {
    fn write(&self, bytes: &[u8], at: usize) -> Result<()> {
        self.0
            .write_all_at(bytes, at as u64)
            .map_err(|error| Error::io(&self.1, &error))
    }

    fn grow(&self, bytes: u64) -> Result<()> {
        self.0.set_len(bytes).map_err(|error| Error::io(&self.1, &error))
    }
}

/// Strings that go on from one bucket to the next.
struct Heap {
    bytes: Vec<u8>,
    /// So many of them fit into a bucket.
    room: usize,
    first_bucket: usize,
}

impl Heap {
    /// The bucket, the offset and the length of these bytes.
    fn add(&mut self, bytes: &[u8]) -> [i32; 3] {
        let at = self.bytes.len();
        self.bytes.extend_from_slice(bytes);
        [self.first_bucket + at / self.room, at % self.room, bytes.len()].map(|number| number as i32)
    }

    fn buckets(&self) -> usize {
        self.bytes.len().div_ceil(self.room)
    }
}

fn standard(folder: &Path, number: u32, rows: u64, is_big: bool, columns: &[(usize, &NewColumn)]) -> Result<Vec<u8>> {
    let bits = |column: &NewColumn| {
        Ok(match &column.cells {
            Cells::Same { dtype, shape, .. } => {
                let bits = match dtype.dtype() {
                    _ if *dtype == DataType::Bool => 1,
                    Some(dtype) => dtype.size() * 8,
                    None => 0,
                };
                volume(shape)?.saturating_mul(bits)
            }
            // The place of an array in the other file, and that of a string in a bucket.
            Cells::Any { .. } => 64,
            Cells::Strings(_) | Cells::Texts { .. } => 96,
            Cells::Tiles { .. } | Cells::Rounded { .. } => unreachable!("they have a storage manager of their own"),
        })
    };
    let bits = columns
        .iter()
        .map(|column| bits(column.1))
        .collect::<Result<Vec<usize>>>()?;
    let row_bits = bits.iter().fold(0usize, |all, &bits| all.saturating_add(bits)).max(1);
    let per_bucket = (BUCKET * 8 / row_bits / LEAST_ROWS * LEAST_ROWS)
        .min((rows as usize).next_multiple_of(LEAST_ROWS))
        .max(LEAST_ROWS);
    let (mut offsets, mut bucket) = (Vec::new(), 0usize);
    for bits in &bits {
        offsets.push(bucket as u32);
        bucket = bits
            .checked_mul(per_bucket)
            .and_then(|bits| bucket.checked_add(bits.div_ceil(8)))
            .filter(|&bucket| bucket < i32::MAX as usize)
            .ok_or_else(|| {
                argument!(
                    "the cells of {} are too large for this kind of column",
                    columns[0].1.name
                )
            })?;
    }
    let bucket = bucket.max(LEAST_BUCKET);
    let data_buckets = (rows as usize).div_ceil(per_bucket);

    let mut heap = Heap {
        bytes: Vec::new(),
        room: bucket - STRING_HEADER,
        first_bucket: data_buckets,
    };
    let file = create(folder, format!("table.f{number}"))?;
    let bytes_of = |number: i32| {
        if is_big {
            number.to_be_bytes()
        } else {
            number.to_le_bytes()
        }
    };
    // Where the strings are, or the strings themselves if they are short.
    let mut places: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut arrays = Vec::new();
    for (i, (_, column)) in columns.iter().enumerate() {
        match &column.cells {
            Cells::Strings(strings) => {
                let mut words = Vec::with_capacity(strings.len() * 12);
                for string in strings {
                    if string.len() <= 8 {
                        let mut short = [0; 8];
                        short[..string.len()].copy_from_slice(string.as_bytes());
                        words.extend(short);
                        words.extend(bytes_of(string.len() as i32));
                    } else {
                        words.extend(heap.add(string.as_bytes()).into_iter().flat_map(bytes_of));
                    }
                }
                places.push((i, words));
            }
            Cells::Texts { values, .. } => {
                let mut words = Vec::with_capacity(values.len() * 12);
                for value in values {
                    let Some((shape, strings)) = value else {
                        words.extend([0; 12]);
                        continue;
                    };
                    // The highest byte comes first here in all tables.
                    let mut io = Writer::new(true);
                    io.count(shape.len());
                    for &n in shape.iter().rev() {
                        io.count(n);
                    }
                    // Somebody has written them.
                    io.u32(1);
                    for string in strings {
                        io.string(string);
                    }
                    words.extend(heap.add(&io.finish()).into_iter().flat_map(bytes_of));
                }
                places.push((i, words));
            }
            Cells::Any { dtype, values, .. } => {
                if arrays.is_empty() {
                    // A version, the length of the file, and room.
                    arrays.resize(16, 0);
                }
                let mut starts = Vec::with_capacity(values.len() * 8);
                for value in values {
                    let Some((shape, values)) = value else {
                        starts.extend([0; 8]);
                        continue;
                    };
                    let start = arrays.len() as u64;
                    starts.extend(if is_big {
                        start.to_be_bytes()
                    } else {
                        start.to_le_bytes()
                    });
                    arrays.extend(bytes_of(shape.len() as i32));
                    for &n in shape.iter().rev() {
                        arrays.extend(bytes_of(n as i32));
                    }
                    arrays.extend(encoded(*dtype, values, is_big));
                }
                places.push((i, starts));
            }
            Cells::Same { .. } => (),
            Cells::Tiles { .. } | Cells::Rounded { .. } => unreachable!("they have a storage manager of their own"),
        }
    }
    if !arrays.is_empty()
        || columns
            .iter()
            .any(|(_, column)| matches!(column.cells, Cells::Any { .. }))
    {
        arrays.resize(arrays.len().max(16), 0);
        let length = arrays.len() as u64;
        arrays[4..12].copy_from_slice(&if is_big {
            length.to_be_bytes()
        } else {
            length.to_le_bytes()
        });
        create(folder, format!("table.f{number}i"))?.write(&arrays, 0)?;
    }

    // The index has the last row in each bucket.
    let mut io = Writer::new(is_big);
    io.start("SSMIndex", 1)
        .count(data_buckets)
        .count(per_bucket)
        .count(columns.len());
    io.start("SimpleOrderedMap", 1).u32(0).u32(0).u32(1).end();
    io.block(
        (1..=data_buckets)
            .map(|i| (i * per_bucket).min(rows as usize) as u32 - 1)
            .collect::<Vec<_>>()
            .into_iter(),
    );
    io.block((0..data_buckets).map(|i| i as u32).collect::<Vec<_>>().into_iter());
    io.end();
    let index = io.finish();
    let index_bucket = data_buckets + heap.buckets();
    let index_buckets = index.len().div_ceil(bucket - 8);
    let all = index_bucket + index_buckets;
    let last_strings = if heap.bytes.is_empty() {
        -1
    } else {
        index_bucket as i32 - 1
    };

    let header = standard::Header {
        bucket_bytes: bucket as u32,
        buckets: all as u32,
        cache: 2,
        unused: 0,
        first_unused: -1,
        index_buckets: index_buckets as u32,
        first_index: index_bucket as i32,
        index_offset: if index_buckets == 1 { 8 } else { 0 },
        last_strings,
        index_bytes: index.len() as u32,
        sets: 1,
    };
    file.grow((HEADER + all * bucket) as u64)?;
    file.write(&header.write(is_big), 0)?;
    for (i, strings) in heap.bytes.chunks(heap.room).enumerate() {
        let is_last = i + 1 == heap.buckets();
        let next = if is_last { -1 } else { (data_buckets + i + 1) as i32 };
        let head = [0, strings.len() as i32, (heap.room - strings.len()) as i32, next];
        let head: Vec<u8> = head.into_iter().flat_map(i32::to_be_bytes).collect();
        file.write(&[&head, strings].concat(), HEADER + (data_buckets + i) * bucket)?;
    }
    for (i, index) in index.chunks(bucket - 8).enumerate() {
        let next = if i + 1 == index_buckets {
            -1
        } else {
            (index_bucket + i + 1) as i32
        };
        let head = [next.to_be_bytes(), next.to_be_bytes()].concat();
        file.write(&[&head, index].concat(), HEADER + (index_bucket + i) * bucket)?;
    }
    for (i, places) in &places {
        // Every bucket has its rows one after the other.
        for (bucket_number, places) in places.chunks(per_bucket * bits[*i] / 8).enumerate() {
            file.write(places, HEADER + bucket_number * bucket + offsets[*i] as usize)?;
        }
    }

    let mut io = Writer::new(true);
    io.start("SSM", 2).string("StandardStMan");
    io.block(offsets.into_iter())
        .block(vec![0; columns.len()].into_iter())
        .end();
    Ok(io.finish())
}

/// Numbers as a table has them.
fn encoded(dtype: DataType, values: &[u8], is_big: bool) -> Vec<u8> {
    if dtype == DataType::Bool {
        let bits = |values: &[u8]| {
            values
                .iter()
                .rev()
                .fold(0, |bits, &value| bits << 1 | u8::from(value != 0))
        };
        return values.chunks(8).map(bits).collect();
    }
    let mut values = values.to_vec();
    if let Some(dtype) = dtype
        .dtype()
        .filter(|dtype| dtype.unit() > 1 && is_big != cfg!(target_endian = "big"))
    {
        bolide_gather::swap(&mut values, Some(dtype.unit()));
    }
    values
}

/// The shape of a tile, with the rows as its last axis and the fastest axis first. A cell that is large is cut along its
/// slowest axis, which are the channels.
pub(crate) fn tile(shape: &[usize], bits: usize, rows: u64) -> Vec<i64> {
    let mut tile: Vec<_> = shape.iter().rev().copied().collect();
    let row_bits = TILE * 8 / ROWS_IN_TILE;
    for axis in (0..tile.len()).rev() {
        let others: usize = tile
            .iter()
            .enumerate()
            .filter(|(other, _)| *other != axis)
            .map(|(_, &n)| n)
            .product();
        tile[axis] = tile[axis].min((row_bits / (others * bits)).max(1));
    }
    let row = tile.iter().product::<usize>() * bits;
    let most = usize::try_from(rows).unwrap_or(usize::MAX).max(1);
    tile.push((TILE * 8 / row).max(1).min(most));
    tile.into_iter().map(|n| n as i64).collect()
}

fn tiled(folder: &Path, number: u32, rows: u64, is_big: bool, column: &NewColumn) -> Result<Vec<u8>> {
    let Cells::Tiles { dtype, ndim, shapes } = &column.cells else {
        unreachable!("somebody else has all other cells")
    };
    let bits = if *dtype == DataType::Bool {
        1
    } else {
        dtype.dtype().map_or(8, |dtype| dtype.size() * 8)
    };
    // Cubes with all rows of the same shape, and where each run of rows is in them.
    let mut cubes: Vec<(&Vec<usize>, u64)> = Vec::new();
    let mut runs = Vec::new();
    let mut before = 0;
    for (count, shape) in shapes.iter().filter(|(count, _)| *count > 0) {
        before += count;
        let Some(shape) = shape else {
            // They are in the first cube, which has no place for them.
            runs.push(Run {
                last: before - 1,
                cube: 0,
                place: 0,
            });
            continue;
        };
        let cube = cubes.iter().position(|cube| cube.0 == shape).unwrap_or_else(|| {
            cubes.push((shape, 0));
            cubes.len() - 1
        });
        cubes[cube].1 += count;
        runs.push(Run {
            last: before - 1,
            cube: cube + 1,
            place: cubes[cube].1 - 1,
        });
    }
    let tiles: Vec<_> = cubes.iter().map(|&(shape, rows)| tile(shape, bits, rows)).collect();
    let axes = |shape: &[usize], rows: u64| shape.iter().rev().map(|&n| n as i64).chain([rows as i64]).collect();
    // The first cube has rows that nobody has written, and no file.
    let mut header = Header {
        kind: SHAPE.to_owned(),
        version: 1,
        base_version: 2,
        is_big,
        number,
        rows,
        about: About {
            types: vec![dtype.code()],
            name: column.name.clone(),
            cache: 0,
            axes: ndim + 1,
        },
        files: vec![None],
        cubes: vec![CubeHeader::new(Vec::new(), Vec::new(), None, 0)?],
        tile: tiles.first().cloned().unwrap_or_default(),
        runs,
        chunks: Vec::new(),
    };
    for (i, (&(shape, rows), tile)) in cubes.iter().zip(&tiles).enumerate() {
        let in_tile = tile.iter().product::<i64>() as usize * bits;
        let shape: Vec<i64> = axes(shape, rows);
        let count: u64 = shape
            .iter()
            .zip(tile)
            .map(|(&n, &tile)| (n as u64).div_ceil(tile as u64))
            .product();
        let bytes = count * in_tile.div_ceil(8) as u64;
        create(folder, format!("table.f{number}_TSM{}", i + 1))?.grow(bytes)?;
        header.files.push(Some(bytes));
        // The rows are the slowest axis, along which a cube can grow.
        header.cubes.push(CubeHeader {
            is_extensible: true,
            ..CubeHeader::new(shape, tile.clone(), Some(i + 1), 0)?
        });
    }
    create(folder, format!("table.f{number}"))?.write(&header.write()?, 0)?;
    Ok(Vec::new())
}

impl NewTable {
    /// Write the files of the table into a folder that is there and empty.
    fn write(&self, folder: &Path) -> Result<()> {
        // This version of the format counts rows with 32 bits.
        let rows = u32::try_from(self.rows).ok().filter(|&rows| rows < i32::MAX as u32);
        let rows = rows.ok_or_else(|| argument!("{} rows are too many for one table", self.rows))?;
        for (i, column) in self.columns.iter().enumerate() {
            column.check(self.rows)?;
            if self.columns[..i].iter().any(|other| other.name == column.name) {
                return Err(argument!("there are two columns with the name {}", column.name));
            }
        }
        let (tiled, others): (Vec<_>, Vec<_>) = self.columns.iter().enumerate().partition(|column| column.1.is_large());
        let groups = (!others.is_empty()).then_some(others).into_iter();
        let groups = groups.chain(tiled.into_iter().map(|column| vec![column]));
        let managers = groups
            .enumerate()
            .map(|(i, columns)| storage(folder, i as u32, self.rows, false, &columns));
        let managers = managers.collect::<Result<Vec<_>>>()?;
        let mut keywords = self.keywords.clone();
        for (name, _) in &self.subtables {
            keywords.set(name, Value::Table(format!("././{name}")));
        }
        let descriptions: Vec<_> = self.columns.iter().map(NewColumn::description).collect();
        let info = format!("Type = {}\nSubType = \n\n{}\n", self.kind, self.readme);
        for (name, bytes) in [
            ("table.dat", new_table(rows, &keywords, &descriptions, &managers)?),
            ("table.info", info.into_bytes()),
            ("table.lock", new_lock(rows, self.columns.len(), managers.len())),
        ] {
            create(folder, name.to_owned())?.write(&bytes, 0)?;
        }
        for (name, table) in &self.subtables {
            let folder = folder.join(name);
            fs::create_dir(&folder).map_err(|error| Error::io(&folder, &error))?;
            table
                .write(&folder)
                .map_err(|error| error.at(format_args!("the subtable {name}")))?;
        }
        // The same way as for everything that comes later.
        let table = Table::open(folder)?;
        for column in &self.columns {
            if let Cells::Same { shape, values, .. } = &column.cells
                && !values.is_empty()
            {
                let all = Rows::Range(0..self.rows);
                table
                    .column(&column.name)?
                    .write(&all, &Section::all(shape), values, 1)?;
            }
        }
        Ok(())
    }

    /// Make the table beside `target`. What is there already may be replaced, if it is a table, or is an error.
    pub fn create(&self, target: impl AsRef<Path>, replaces: bool) -> Result<Draft> {
        let draft = Draft::new(target.as_ref(), replaces, &["table.dat"])?;
        self.write(&draft.path)
            .map_err(|error| error.at(draft.target.display()))?;
        Ok(draft)
    }
}

/// Only something of the same kind is ever replaced, which has one of these files, and nothing else that somebody has in
/// this place.
fn check_target(target: &Path, replaces: bool, signs: &[&str]) -> Result<()> {
    if fs::symlink_metadata(target).is_err() {
        return Ok(());
    }
    if !replaces {
        return Err(Error::File(format!("{}: there is something already", target.display())));
    }
    if !target.is_dir() || !signs.iter().any(|sign| target.join(sign).exists()) {
        return Err(argument!(
            "{}: this is something else than what is to be written, and stays as it is",
            target.display()
        ));
    }
    Ok(())
}

impl Draft {
    /// An empty folder beside `target`. What is there already may be replaced, if it has a file with one of the names in
    /// `signs`, or is an error.
    pub fn new(target: &Path, replaces: bool, signs: &'static [&'static str]) -> Result<Draft> {
        let failed = |error: std::io::Error| Error::io(target, &error);
        check_target(target, replaces, signs)?;
        let name = target
            .file_name()
            .ok_or_else(|| argument!("{}: this is no name for a new folder", target.display()))?;
        let number = RandomState::new().hash_one(std::process::id());
        let name = name.to_string_lossy();
        let name: String = name.chars().take(60).collect();
        let path = target.with_file_name(format!(".{name}.{number:016x}.part"));
        fs::create_dir(&path).map_err(failed)?;
        Ok(Draft {
            path,
            target: target.to_owned(),
            replaces,
            signs,
            is_published: false,
            process: std::process::id(),
        })
    }

    /// Where it is until then.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The table, to write the values of its columns.
    pub fn table(&self) -> Result<Table> {
        Table::open(&self.path)
    }

    /// Give it its name.
    pub fn publish(mut self) -> Result<()> {
        check_target(&self.target, self.replaces, self.signs)?;
        let failed = |error: std::io::Error| Error::io(&self.target, &error);
        if !self.target.exists() {
            fs::rename(&self.path, &self.target).map_err(failed)?;
            self.is_published = true;
            return Ok(());
        }
        if publish::exchange(&self.path, &self.target).is_ok() {
            // The old one is in the place of the draft now, and goes with it.
            return Ok(());
        }
        let old = self.path.with_extension("old");
        fs::rename(&self.target, &old).map_err(failed)?;
        fs::rename(&self.path, &self.target).map_err(failed)?;
        self.is_published = true;
        // The new one is there, so an error would say too much.
        let _ = fs::remove_dir_all(old);
        Ok(())
    }
}

impl Drop for Draft {
    fn drop(&mut self) {
        // A child process has a copy, and leaves the files to its parent.
        if !self.is_published && self.process == std::process::id() {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}
