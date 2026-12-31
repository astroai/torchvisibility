//! LofarStMan, the files into which the correlator of LOFAR writes while it observes, before any program has made another
//! table of them. casacore reads them only where the LOFAR software has added its own library.
//!
//! One storage manager has all columns of the table. Its file `meta` has what stays the same, and `data` has one block
//! for each time: a number that counts the times, the visibilities of all baselines, and then for each baseline and
//! channel how many samples have gone into them. Lost times are no blocks, so the number says which time it is. The file
//! `seqnr` has these numbers again, one after the other. Most columns are not in the files at all, because all of their
//! values are 0 or 1. Nor is `UVW`: that library works it out from where the stations are and how far the earth has turned.

use std::sync::Arc;

use bolide_base::{Error, Result};
use bolide_gather::{Block, Encoding, Gather, Goal, Origin};

use crate::aips::AipsIo;
use crate::cells::{Rows, Section, volume};
use crate::description::ColumnDescription;
use crate::error::{damaged, unsupported};
use crate::manager::{Context, StorageManager, encoding, other_shape};
use crate::record::DataType;
use crate::table::Table;

/// The name of this storage manager in a table.
pub(crate) const LOFAR: &str = "LofarStMan";
/// What a block begins with from version 2 on.
const MAGIC: u32 = 0x0000_da7a;
/// So many bytes of numbers of samples are read before they are unpacked, or one row.
const TOGETHER: usize = 1 << 19;

/// What a column has.
#[derive(Clone, Copy, Debug, PartialEq)]
enum What {
    Visibilities,
    /// The samples behind a value, as a part of those that could be there.
    Weights,
    /// Whether there are none.
    Flags,
    /// One or the other antenna of a baseline.
    Antenna(usize),
    Time,
    Interval,
    /// A number or a bit that is 0 in every row.
    Zero,
    /// The number 1 for each polarization.
    Ones,
    Uvw,
    /// casacore demands the column, and nobody has ever written it.
    Nothing,
}

/// The columns with their types, whether they have arrays, and what these are.
const COLUMNS: [(&str, DataType, bool, What); 23] = [
    ("DATA", DataType::Complex, true, What::Visibilities),
    ("WEIGHT_SPECTRUM", DataType::Float, true, What::Weights),
    ("FLAG", DataType::Bool, true, What::Flags),
    ("ANTENNA1", DataType::Int, false, What::Antenna(0)),
    ("ANTENNA2", DataType::Int, false, What::Antenna(1)),
    ("TIME", DataType::Double, false, What::Time),
    ("TIME_CENTROID", DataType::Double, false, What::Time),
    ("INTERVAL", DataType::Double, false, What::Interval),
    ("EXPOSURE", DataType::Double, false, What::Interval),
    ("WEIGHT", DataType::Float, true, What::Ones),
    ("SIGMA", DataType::Float, true, What::Ones),
    ("UVW", DataType::Double, true, What::Uvw),
    ("FLAG_CATEGORY", DataType::Bool, true, What::Nothing),
    ("FLAG_ROW", DataType::Bool, false, What::Zero),
    ("ARRAY_ID", DataType::Int, false, What::Zero),
    ("DATA_DESC_ID", DataType::Int, false, What::Zero),
    ("FEED1", DataType::Int, false, What::Zero),
    ("FEED2", DataType::Int, false, What::Zero),
    ("FIELD_ID", DataType::Int, false, What::Zero),
    ("OBSERVATION_ID", DataType::Int, false, What::Zero),
    ("PROCESSOR_ID", DataType::Int, false, What::Zero),
    ("SCAN_NUMBER", DataType::Int, false, What::Zero),
    ("STATE_ID", DataType::Int, false, What::Zero),
];

pub(crate) struct Lofar {
    context: Context,
    is_big: bool,
    source: Arc<dyn Origin>,
    columns: Vec<What>,
    /// The first and the second antennas of the baselines.
    antennas: [Vec<i32>; 2],
    /// The middle of the time with the number 0.
    start: f64,
    interval: f64,
    /// Channels and polarizations.
    shape: [usize; 2],
    /// So many samples are behind a value from which nothing is missing.
    most_samples: f64,
    /// How the number of samples is written.
    samples: Encoding,
    /// The bytes of a block, and where the visibilities and the numbers of samples start in it.
    block: u64,
    parts: [u64; 2],
    times: u64,
    /// The numbers of the times, if there is a file with them, and otherwise where they are in a block.
    numbers: Option<Vec<u32>>,
    has_magic: bool,
    /// The first versions have the visibilities of the two antennas the other way round.
    is_conjugate: bool,
}

impl Lofar {
    pub fn open(context: Context, columns: &[Arc<ColumnDescription>]) -> Result<Lofar> {
        let about = context.read("meta")?;
        // casacore writes this file for itself with the highest byte first, whatever order the others have.
        let mut io = AipsIo::new(&about, true);
        let object = io.start(LOFAR)?;
        let version = object.version;
        if !(1..=3).contains(&version) {
            return Err(unsupported!("LofarStMan of the version {version}"));
        }
        let mut antennas = [io.block(4, AipsIo::i32)?, io.block(4, AipsIo::i32)?];
        if version == 2 {
            antennas.reverse();
        }
        let (start, interval) = (io.f64()?, io.f64()?);
        let (channels, polarizations) = (io.u32()?, io.u32()?);
        let (most_samples, alignment, is_big) = (io.f64()?, u64::from(io.u32()?).max(1), io.bool()?);
        let size = if version == 1 { 2 } else { io.u32()? as usize };
        io.end(object)?;
        let is_swapped = is_big != cfg!(target_endian = "big") && size > 1;
        if ![1, 2, 4].contains(&size) {
            return Err(damaged!("the number of samples has {size} bytes"));
        }
        if antennas[0].len() != antennas[1].len() {
            let [first, second] = antennas.map(|antennas| antennas.len());
            return Err(damaged!("there are {first} first antennas and {second} second ones"));
        }
        let shape = [channels as usize, polarizations as usize];
        let baselines = antennas[0].len() as u64;
        volume(&shape)?;
        let bytes = |each: u64| {
            let bytes = baselines.checked_mul(channels.into())?.checked_mul(each)?;
            bytes.checked_next_multiple_of(alignment)
        };
        let header = if version == 1 { 4 } else { 8 };
        let first = if alignment > 1 { alignment } else { header };
        let block = || {
            let second = bytes(8 * u64::from(polarizations))?.checked_add(first)?;
            Some((second, bytes(size as u64)?.checked_add(second)?))
        };
        let (second, block) = block().ok_or_else(|| damaged!("no block has {baselines} baselines of {shape:?}"))?;
        if first < header {
            return Err(damaged!("the visibilities start at byte {first} of a block"));
        }
        let source = context.open("data")?;
        // The last block can be one that is still being written.
        let times = source.size() / block;
        let numbers = match context.read("seqnr") {
            Err(Error::Missing(_)) => None,
            numbers => Some(numbers?).filter(|bytes| bytes.len() as u64 == 4 * times),
        };
        let number = |&bytes: &[u8; 4]| match is_big {
            true => u32::from_be_bytes(bytes),
            false => u32::from_le_bytes(bytes),
        };
        let what = |column: &Arc<ColumnDescription>| {
            let mut known = COLUMNS.iter().filter(|known| known.0 == column.name);
            match known.next() {
                Some(&(_, dtype, is_array, what)) if (dtype, is_array) == (column.dtype, column.is_array) => Ok(what),
                _ => Err(damaged!("LofarStMan has no such column {}", column.name)),
            }
        };
        Ok(Lofar {
            columns: columns.iter().map(what).collect::<Result<_>>()?,
            is_big,
            source,
            antennas,
            start: start + interval * 0.5,
            interval,
            shape,
            most_samples,
            samples: Encoding::Plain {
                size,
                swapped: is_swapped.then_some(size),
            },
            block,
            parts: [first, second],
            times,
            numbers: numbers.map(|bytes| bytes.as_chunks().0.iter().map(number).collect()),
            has_magic: version > 1,
            is_conjugate: version < 3,
            context,
        })
    }

    fn shape_of(&self, what: What) -> Option<Vec<usize>> {
        match what {
            What::Visibilities | What::Weights | What::Flags => Some(self.shape.to_vec()),
            What::Ones => Some(vec![self.shape[1]]),
            What::Uvw => Some(vec![3]),
            What::Nothing => None,
            What::Antenna(_) | What::Time | What::Interval | What::Zero => Some(Vec::new()),
        }
    }

    /// Where the section of each row is. `part` says in which part of a block, whose values have so many bytes.
    fn blocks(&self, rows: &Rows, part: usize, size: usize, section: &Section) -> Result<Vec<Block>> {
        let (baselines, cell) = (self.antennas[0].len() as u64, section.shape.iter().product::<usize>());
        let (mut blocks, mut to) = (Vec::new(), 0);
        for (first, n) in rows.runs() {
            let (mut row, end) = (first, first + n as u64);
            while row < end {
                let (time, baseline) = self.place(row)?;
                let count = (end - row).min(baselines - baseline);
                let base = time * self.block + self.parts[part] + baseline * (cell * size) as u64;
                blocks.push(section.block(base, 0, to, count as usize));
                to += count as usize * section.len();
                row += count;
            }
        }
        Ok(blocks)
    }

    /// The time and the baseline of a row, both counted from 0. All bytes of that time are in the file.
    fn place(&self, row: u64) -> Result<(u64, u64)> {
        let baselines = self.antennas[0].len() as u64;
        match row.checked_div(baselines) {
            Some(time) if time < self.times => Ok((time, row % baselines)),
            _ => Err(damaged!("row {row} is not in the file, which has {} times", self.times)),
        }
    }

    fn gather(&self, blocks: Vec<Block>, encoding: Encoding, goal: Goal) -> Result<()> {
        let mut gather = Gather::new(&self.source, encoding, goal);
        blocks.into_iter().try_for_each(|block| gather.add(block))?;
        gather.finish()
    }

    /// The number of a time among all times of the observation.
    fn number(&self, time: u64) -> Result<u32> {
        if let Some(numbers) = &self.numbers {
            return Ok(numbers[time as usize]);
        }
        let start = time * self.block;
        let header = self
            .source
            .read_range(start..start + if self.has_magic { 8 } else { 4 })?;
        let word = |bytes: &[u8]| {
            let bytes = bytes.try_into().expect("a word has four bytes");
            if self.is_big {
                u32::from_be_bytes(bytes)
            } else {
                u32::from_le_bytes(bytes)
            }
        };
        if self.has_magic && word(&header[..4]) != MAGIC {
            return Err(damaged!(
                "the block of time {time} does not begin with its magic number"
            ));
        }
        Ok(word(&header[header.len() - 4..]))
    }

    fn times(&self, rows: &Rows, out: &mut [u8]) -> Result<()> {
        let mut last = None;
        for (i, out) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let (time, _) = self.place(rows.get(i))?;
            let value = match last {
                Some((other, value)) if other == time => value,
                _ => self.start + f64::from(self.number(time)?) * self.interval,
            };
            last = Some((time, value));
            *out = value.to_ne_bytes();
        }
        Ok(())
    }

    /// Something for each value that depends on how many samples it has. All polarizations of a channel have as many.
    fn samples<const N: usize>(
        &self,
        rows: &Rows,
        section: &Section,
        goal: Goal,
        make: impl Fn(u32) -> [u8; N],
    ) -> Result<()> {
        let channels = Section {
            shape: vec![section.shape[0]],
            spans: vec![section.spans[0]],
        };
        let (size, polarizations) = (self.samples.size(), section.spans[1].count);
        let read = |rows: &Rows, goal: Goal| self.gather(self.blocks(rows, 1, size, &channels)?, self.samples, goal);
        let goal = match goal {
            Goal::Ask => return read(rows, Goal::Ask),
            goal => goal,
        };
        let Some(out) = goal.memory().filter(|out| !out.is_empty()) else {
            return Ok(());
        };
        let row_bytes = channels.len() * size;
        let step = (TOGETHER / row_bytes).max(1);
        let mut numbers = vec![0; step.min(rows.len()) * row_bytes];
        for (i, out) in out.chunks_mut(step * channels.len() * polarizations * N).enumerate() {
            let rows = rows.part(i * step..rows.len().min((i + 1) * step));
            let numbers = &mut numbers[..rows.len() * row_bytes];
            read(&rows, Goal::Read(numbers))?;
            // For two years, the correlator wrote the highest number for a value without samples.
            let make = |n: u32| make(if f64::from(n) > self.most_samples { 0 } else { n });
            let mut out = out.as_chunks_mut::<N>().0.chunks_exact_mut(polarizations);
            let mut fill = |n: u32| out.next().expect("there is room").fill(make(n));
            match size {
                1 => numbers.iter().for_each(|&n| fill(n.into())),
                2 => (numbers.as_chunks().0.iter()).for_each(|&n| fill(u16::from_ne_bytes(n).into())),
                _ => (numbers.as_chunks().0.iter()).for_each(|&n| fill(u32::from_ne_bytes(n))),
            }
        }
        Ok(())
    }
}

/// The other sign for the imaginary part of each number.
fn conjugate(numbers: &mut [u8]) {
    for number in numbers.as_chunks_mut::<8>().0 {
        let [_, _, _, _, imaginary @ ..] = number;
        *imaginary = (-f32::from_ne_bytes(*imaginary)).to_ne_bytes();
    }
}

fn fill<const N: usize>(out: &mut [u8], value: [u8; N]) {
    out.as_chunks_mut::<N>().0.fill(value);
}

impl StorageManager for Lofar {
    fn rows(&self) -> Option<u64> {
        Some(self.times.saturating_mul(self.antennas[0].len() as u64))
    }

    fn shape(&self, _table: &Table, column: usize, _row: u64) -> Result<Option<Vec<usize>>> {
        Ok(self.shape_of(self.columns[column]))
    }

    fn read(&self, _table: &Table, column: usize, rows: &Rows, section: &Section, goal: Goal) -> Result<()> {
        let what = self.columns[column];
        let shape = self.shape_of(what).ok_or_else(|| damaged!("nobody has written it"))?;
        if section.shape != shape {
            return Err(other_shape(rows.get(0), &shape, &section.shape));
        }
        match what {
            What::Visibilities => {
                let encoding = encoding(DataType::Complex, self.is_big)?;
                let blocks = self.blocks(rows, 0, encoding.size(), section)?;
                if !self.is_conjugate {
                    return self.gather(blocks, encoding, goal);
                }
                match goal {
                    Goal::Ask => return self.gather(blocks, encoding, Goal::Ask),
                    goal => {
                        let Some(out) = goal.memory() else { return Ok(()) };
                        self.gather(blocks, encoding, Goal::Read(out))?;
                        conjugate(out);
                    }
                }
                return Ok(());
            }
            What::Flags => return self.samples(rows, section, goal, |n| [u8::from(n == 0)]),
            What::Weights => {
                let weight = |n: u32| ((f64::from(n) / self.most_samples) as f32).to_ne_bytes();
                return self.samples(rows, section, goal, weight);
            }
            What::Uvw => {
                return Err(unsupported!(
                    "the files of the correlator have no uvw. The LOFAR software works it out from the positions of the \
                     stations and from tables of how the earth turns"
                ));
            }
            _ => (),
        }
        let Some(out) = goal.memory() else { return Ok(()) };
        match what {
            What::Time => self.times(rows, out)?,
            What::Interval => fill(out, self.interval.to_ne_bytes()),
            What::Antenna(which) => {
                for (i, out) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let (_, baseline) = self.place(rows.get(i))?;
                    *out = self.antennas[which][baseline as usize].to_ne_bytes();
                }
            }
            // That has the same bytes in all types.
            What::Zero => out.fill(0),
            What::Ones => fill(out, 1_f32.to_ne_bytes()),
            _ => unreachable!("the others were done before"),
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
        if self.columns[column] != What::Visibilities {
            return Err(unsupported!(
                "LofarStMan only changes its visibilities. A new column can take the place of this one"
            ));
        }
        if section.shape != self.shape {
            return Err(other_shape(rows.get(0), &self.shape, &section.shape));
        }
        let encoding = encoding(DataType::Complex, self.is_big)?;
        let blocks = self.blocks(rows, 0, encoding.size(), section)?;
        if !self.is_conjugate {
            return self.context.put("data", encoding, blocks, values, threads);
        }
        let mut values = values.to_vec();
        conjugate(&mut values);
        self.context.put("data", encoding, blocks, &values, threads)
    }

    fn strings(&self, _table: &Table, _column: usize, _rows: &Rows) -> Result<Vec<Vec<String>>> {
        Err(unsupported!("LofarStMan has no strings"))
    }

    fn rows_together(&self, _table: &Table, _column: usize) -> u64 {
        1
    }
}
