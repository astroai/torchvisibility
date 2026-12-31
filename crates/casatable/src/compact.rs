//! Storage managers that casacore got in 2025 for what repeats in a Measurement Set. Each has one file with rows of equal
//! size and a short header, always with the lowest byte first:
//!
//! - AntennaPairStMan: the pairs of antennas of one time, which are the same at every other time.
//! - UvwStMan: a position for each antenna at each time. The uvw of a pair is the difference of two of them.
//! - StokesIStMan: one number for all four polarizations, where the first and the last are the same and the others zero.

use std::sync::Arc;

use bolide_base::{Array, DType, Element, Result};
use bolide_gather::{Block, Encoding, Gather, Goal, Origin};

use crate::cells::{Rows, Section, volume};
use crate::description::ColumnDescription;
use crate::error::{damaged, unsupported};
use crate::manager::{Context, StorageManager, encoding, other_shape};
use crate::record::DataType;
use crate::table::Table;

/// The part of the header that all of them have.
const HEADER: usize = 28;
const MAGIC: &[u8; 4] = b"Crbf";
/// So many bytes of the file are read before they are unpacked, or one row.
const TOGETHER: usize = 1 << 19;
/// An antenna without a position.
const UNSET: f64 = f64::MAX;

/// A file with rows of equal size.
struct RowFile {
    source: Arc<dyn Origin>,
    /// Where the first row starts.
    start: u64,
    row_bytes: u64,
    rows: u64,
    /// What this manager has in the header after its name.
    numbers: Vec<u64>,
}

impl RowFile {
    /// Open the file of a manager that has so many numbers in the header.
    fn open(context: &Context, name: &[u8; 8], n: usize) -> Result<RowFile> {
        let source = context.open("")?;
        let own = 8 * (1 + n);
        let header = source.read_range(0..(HEADER + own) as u64)?;
        let word = |at: usize| u32::from_le_bytes(header[at..][..4].try_into().expect("it has four bytes"));
        let long = |at: usize| u64::from_le_bytes(header[at..][..8].try_into().expect("it has eight bytes"));
        if header[..4] != *MAGIC {
            return Err(damaged!("the file does not begin with {MAGIC:?}"));
        }
        let version = word(4) >> 8 & 0xff;
        if version > 1 {
            return Err(unsupported!("a file with rows of the version {version}"));
        }
        // A later version can have a longer header.
        let first = u64::from(word(8));
        let own_header = source.read_range(first..first.saturating_add(own as u64))?;
        if long(20) != own as u64 || own_header[..8] != *name {
            return Err(damaged!("the header is not that of this storage manager"));
        }
        let (start, row_bytes) = (first + own as u64, long(12));
        let numbers = own_header.as_chunks::<8>().0.iter().skip(1);
        Ok(RowFile {
            start,
            row_bytes,
            rows: source.size().saturating_sub(start).checked_div(row_bytes).unwrap_or(0),
            numbers: numbers.map(|&bytes| u64::from_le_bytes(bytes)).collect(),
            source,
        })
    }

    /// The numbers in some of the rows, which have nothing else.
    fn numbers<T: Element>(&self, rows: impl Iterator<Item = u64>) -> Result<Vec<T>> {
        let size = T::DTYPE.size();
        let each = self.row_bytes as usize / size;
        let (mut blocks, mut n) = (Vec::<Block>::new(), 0);
        for row in rows {
            let mut block = Block::run(self.start, 0, n * each, each);
            block.from = row * each as u64;
            blocks.push(block);
            n += 1;
        }
        let mut out = Array::new(T::DTYPE, &[n * each])?;
        let encoding = encoding(DataType::of(T::DTYPE).expect("casacore has these numbers"), false)?;
        let mut gather = Gather::new(&self.source, encoding, Goal::Read(out.bytes_mut()));
        blocks.into_iter().try_for_each(|block| gather.add(block))?;
        gather.finish()?;
        Ok(out.numbers::<T>().to_vec())
    }
}

/// Write the section of each cell into the result.
fn put<T: Copy, const N: usize>(
    cells: &[T],
    shape: &[usize],
    section: &Section,
    bytes: fn(T) -> [u8; N],
    out: &mut [u8],
) {
    let cell = shape.iter().product::<usize>().max(1);
    let mut out = out.as_chunks_mut::<N>().0.iter_mut();
    for cell in cells.chunks_exact(cell) {
        match section.spans.as_slice() {
            [] => *out.next().expect("there is room") = bytes(cell[0]),
            spans => {
                for place in spans[0].places() {
                    *out.next().expect("there is room") = bytes(cell[place]);
                }
            }
        }
    }
}

pub(crate) struct AntennaPairs {
    /// The pairs until they repeat.
    pairs: Vec<[i32; 2]>,
    repeats: bool,
    /// Which antenna of a pair each column has.
    columns: Vec<usize>,
}

impl AntennaPairs {
    pub fn open(context: Context, columns: &[Arc<ColumnDescription>]) -> Result<AntennaPairs> {
        let file = RowFile::open(&context, b"AntPair\0", 1)?;
        if file.row_bytes != 8 {
            return Err(damaged!("a pair of antennas has {} bytes", file.row_bytes));
        }
        let numbers = file.numbers::<i32>(0..file.rows)?;
        let pairs = numbers.as_chunks().0.to_vec();
        // This number is 0 as long as nothing has repeated.
        let period = file.numbers[0];
        if period != 0 && period != pairs.len() as u64 {
            return Err(damaged!(
                "{period} pairs of antennas repeat, but the file has {}",
                pairs.len()
            ));
        }
        let column = |column: &Arc<ColumnDescription>| match (column.name.as_str(), column.dtype, column.is_array) {
            ("ANTENNA1", DataType::Int, false) => Ok(0),
            ("ANTENNA2", DataType::Int, false) => Ok(1),
            (name, ..) => Err(damaged!("AntennaPairStMan has the column {name}")),
        };
        Ok(AntennaPairs {
            pairs,
            repeats: period != 0,
            columns: columns.iter().map(column).collect::<Result<_>>()?,
        })
    }
}

impl StorageManager for AntennaPairs {
    fn rows(&self) -> Option<u64> {
        None
    }

    fn shape(&self, _table: &Table, _column: usize, _row: u64) -> Result<Option<Vec<usize>>> {
        Ok(Some(Vec::new()))
    }

    fn read(&self, _table: &Table, column: usize, rows: &Rows, _section: &Section, goal: Goal) -> Result<()> {
        let Some(out) = goal.memory() else { return Ok(()) };
        let (which, n) = (self.columns[column], self.pairs.len() as u64);
        for (i, out) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let row = rows.get(i);
            let place = if self.repeats { row % n } else { row };
            let pair = self.pairs.get(place as usize);
            // The lowest number is what nobody has written.
            let antenna = pair.map(|pair| pair[which]).filter(|&antenna| antenna != i32::MIN);
            *out = antenna.ok_or_else(|| damaged!("row {row} has no value"))?.to_ne_bytes();
        }
        Ok(())
    }

    fn strings(&self, _table: &Table, _column: usize, _rows: &Rows) -> Result<Vec<Vec<String>>> {
        Err(unsupported!("AntennaPairStMan has no strings"))
    }

    fn rows_together(&self, _table: &Table, _column: usize) -> u64 {
        1
    }
}

pub(crate) struct Uvw {
    file: RowFile,
    rows_per_time: u64,
    /// The antenna whose position is zero, and which the file leaves out.
    reference: u64,
    antennas: u64,
}

impl Uvw {
    pub fn open(context: Context, columns: &[Arc<ColumnDescription>]) -> Result<Uvw> {
        let file = RowFile::open(&context, b"Uvw-col\0", 3)?;
        if file.row_bytes != 24 {
            return Err(damaged!("a position has {} bytes", file.row_bytes));
        }
        let column = columns.first().filter(|_| columns.len() == 1);
        if column.is_none_or(|column| column.dtype != DataType::Double || !column.is_array) {
            return Err(damaged!("UvwStMan has other columns than uvw"));
        }
        let [rows_per_time, reference, antennas] = file.numbers[..] else {
            unreachable!("three numbers were asked for")
        };
        if antennas > 0 && (reference >= antennas || antennas - 1 > file.source.size()) {
            return Err(damaged!("the antenna {reference} is none of {antennas}"));
        }
        Ok(Uvw {
            file,
            rows_per_time,
            reference,
            antennas,
        })
    }

    /// The place of the position of an antenna at a time, unless it is zero.
    fn place(&self, time: u64, antenna: u64) -> Result<Option<u64>> {
        let inside = match antenna {
            antenna if antenna >= self.antennas => {
                return Err(damaged!(
                    "UvwStMan has {} antennas, and none with the number {antenna}",
                    self.antennas
                ));
            }
            antenna if antenna == self.reference => return Ok(None),
            antenna if antenna < self.reference => antenna,
            antenna => antenna - 1,
        };
        let place = time
            .checked_mul(self.antennas - 1)
            .and_then(|start| start.checked_add(inside));
        place.map(Some).ok_or_else(|| damaged!("there is no time {time}"))
    }
}

/// The two antennas of these rows. They are in other columns of the table.
pub(crate) fn antennas(table: &Table, rows: &Rows) -> Result<Vec<[u64; 2]>> {
    let of = |name: &str| {
        let column = table.column(name)?;
        if column.description().is_array || column.dtype()? != DType::Int32 {
            return Err(damaged!("the column {name} has no numbers of antennas"));
        }
        let mut numbers = Array::new(DType::Int32, &[rows.len()])?;
        column.read_once(rows, &Section::all(&[]), numbers.bytes_mut(), 1)?;
        let antennas = numbers.numbers::<i32>().iter();
        let antennas = antennas.map(|&n| u64::try_from(n).map_err(|_| damaged!("there is no antenna {n}")));
        antennas.collect::<Result<Vec<_>>>()
    };
    let (first, second) = (of("ANTENNA1")?, of("ANTENNA2")?);
    Ok(first.into_iter().zip(second).map(|(a, b)| [a, b]).collect())
}

impl StorageManager for Uvw {
    /// The last time has room for rows that nobody has written.
    fn rows(&self) -> Option<u64> {
        None
    }

    fn shape(&self, _table: &Table, _column: usize, _row: u64) -> Result<Option<Vec<usize>>> {
        Ok(Some(vec![3]))
    }

    fn read(&self, table: &Table, _column: usize, rows: &Rows, section: &Section, goal: Goal) -> Result<()> {
        if section.shape != [3] {
            return Err(other_shape(rows.get(0), &[3], &section.shape));
        }
        let Some(out) = goal.memory() else { return Ok(()) };
        if out.is_empty() {
            return Ok(());
        }
        let row_bytes = out.len() / rows.len();
        const STEP: usize = TOGETHER / 48;
        for (i, out) in out.chunks_mut(STEP * row_bytes).enumerate() {
            let rows = rows.part(i * STEP..rows.len().min((i + 1) * STEP));
            let mut places = Vec::with_capacity(rows.len());
            for (i, [a, b]) in antennas(table, &rows)?.into_iter().enumerate() {
                let time = rows.get(i).checked_div(self.rows_per_time).unwrap_or(0);
                // The difference of an antenna and itself is zero, whether it has a position or not.
                places.push(if a == b {
                    [None; 2]
                } else {
                    [self.place(time, a)?, self.place(time, b)?]
                });
            }
            let mut wanted: Vec<u64> = places.iter().flatten().filter_map(|&place| place).collect();
            wanted.sort_unstable();
            wanted.dedup();
            if let Some(&last) = wanted.last().filter(|&&last| last >= self.file.rows) {
                return Err(damaged!("the file has no position {last}"));
            }
            let positions = self.file.numbers::<f64>(wanted.iter().copied())?;
            let positions = positions.as_chunks::<3>().0;
            let position = |place: Option<u64>| match place {
                None => [0.0; 3],
                Some(place) => positions[wanted.partition_point(|&other| other < place)],
            };
            let mut uvw = Vec::with_capacity(3 * rows.len());
            for (i, [a, b]) in places.into_iter().enumerate() {
                let (a, b) = (position(a), position(b));
                if a[0] == UNSET || b[0] == UNSET {
                    return Err(damaged!("row {} has an antenna without a position", rows.get(i)));
                }
                uvw.extend((0..3).map(|axis| b[axis] - a[axis]));
            }
            put(&uvw, &[3], section, f64::to_ne_bytes, out);
        }
        Ok(())
    }

    fn strings(&self, _table: &Table, _column: usize, _rows: &Rows) -> Result<Vec<Vec<String>>> {
        Err(unsupported!("UvwStMan has no strings"))
    }

    fn rows_together(&self, _table: &Table, _column: usize) -> u64 {
        self.rows_per_time
    }
}

/// Polarizations of a cell in StokesIStMan.
const POLARIZATIONS: usize = 4;

pub(crate) struct StokesI {
    file: RowFile,
    columns: Vec<StokesColumn>,
}

struct StokesColumn {
    channels: usize,
    dtype: DataType,
    /// Where it starts in a row.
    offset: u64,
}

impl StokesI {
    pub fn open(context: Context, columns: &[Arc<ColumnDescription>]) -> Result<StokesI> {
        let file = RowFile::open(&context, b"StkIcol\0", 0)?;
        let (mut all, mut offset) = (Vec::with_capacity(columns.len()), 0_u64);
        for column in columns {
            let Some(&[channels, POLARIZATIONS]) = column.shape.as_deref() else {
                return Err(damaged!("the column {} should have four polarizations", column.name));
            };
            let bytes = match column.dtype {
                DataType::Bool => channels.div_ceil(8),
                DataType::Float => volume(&[channels, 4])?,
                DataType::Complex => volume(&[channels, 8])?,
                other => return Err(damaged!("the column {} has the type {other:?}", column.name)),
            };
            all.push(StokesColumn {
                channels,
                dtype: column.dtype,
                offset,
            });
            offset = offset.saturating_add(bytes as u64);
        }
        if offset != file.row_bytes {
            return Err(damaged!(
                "a row has {} bytes, and its columns have {offset}",
                file.row_bytes
            ));
        }
        Ok(StokesI { file, columns: all })
    }
}

impl StorageManager for StokesI {
    fn rows(&self) -> Option<u64> {
        Some(self.file.rows)
    }

    fn shape(&self, _table: &Table, column: usize, _row: u64) -> Result<Option<Vec<usize>>> {
        Ok(Some(vec![self.columns[column].channels, POLARIZATIONS]))
    }

    fn read(&self, _table: &Table, column: usize, rows: &Rows, section: &Section, goal: Goal) -> Result<()> {
        let column = &self.columns[column];
        let shape = [column.channels, POLARIZATIONS];
        if section.shape != shape {
            return Err(other_shape(rows.get(0), &shape, &section.shape));
        }
        // The file is one row after the other of channels, as far as the values of a column go.
        let channels = Section {
            shape: vec![column.channels],
            spans: vec![section.spans[0]],
        };
        let encoding = encoding(column.dtype, false)?;
        let polarizations = section.spans[1];
        let add = |rows: &Rows, goal: Goal| -> Result<()> {
            let mut gather = Gather::new(&self.file.source, encoding, goal);
            let mut to = 0;
            for (first, n) in rows.runs() {
                for row in first..first + n as u64 {
                    let place = row.checked_mul(self.file.row_bytes);
                    let place = place.and_then(|place| place.checked_add(self.file.start + column.offset));
                    let place = place.ok_or_else(|| damaged!("row {row} is too far"))?;
                    gather.add(channels.block(place, 0, to, 1))?;
                    to += channels.len();
                }
            }
            gather.finish()
        };
        let goal = match goal {
            Goal::Ask => return add(rows, Goal::Ask),
            goal => goal,
        };
        let Some(out) = goal.memory() else { return Ok(()) };
        if out.is_empty() {
            return Ok(());
        }
        let (size, row_bytes) = (encoding.size(), out.len() / rows.len());
        let step = (TOGETHER / (channels.len() * size)).max(1);
        let mut numbers = vec![0; step.min(rows.len()) * channels.len() * size];
        for (i, out) in out.chunks_mut(step * row_bytes).enumerate() {
            let rows = rows.part(i * step..rows.len().min((i + 1) * step));
            let numbers = &mut numbers[..rows.len() * channels.len() * size];
            add(&rows, Goal::Read(numbers))?;
            for (number, out) in numbers
                .chunks_exact(size)
                .zip(out.chunks_exact_mut(polarizations.count * size))
            {
                for (polarization, out) in polarizations.places().zip(out.chunks_exact_mut(size)) {
                    // A flag is that of all four.
                    match polarization {
                        1 | 2 if encoding != Encoding::Bits => out.fill(0),
                        _ => out.copy_from_slice(number),
                    }
                }
            }
        }
        Ok(())
    }

    fn strings(&self, _table: &Table, _column: usize, _rows: &Rows) -> Result<Vec<Vec<String>>> {
        Err(unsupported!("StokesIStMan has no strings"))
    }

    fn rows_together(&self, _table: &Table, _column: usize) -> u64 {
        1
    }
}
