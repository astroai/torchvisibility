//! DyscoStMan: visibilities and weights that are rounded to a few bits, as LOFAR and MWA keep them.
//!
//! Rows are put together to blocks, which have all pairs of antennas at one time. A block has some factors for each
//! column, and then a number of a few bits for each value, which says which one it is of the [values of a
//! distribution](Distribution). The product of both is the visibility. docs/dysco.md has the format in words.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use bolide_base::{Array, DType, Result, pool};
use bolide_gather::{Block, Encoding, Gather, Goal, Origin};

use crate::cells::{Rows, Section, Span, volume};
use crate::description::ColumnDescription;
use crate::distribution::Distribution;
use crate::error::{argument, damaged, unsupported};
use crate::manager::{Context, Edit, StorageManager, other_shape};
use crate::put::collect;
use crate::record::DataType;
use crate::rounding::{Chance, Normalization, Symbols, Visibilities};
use crate::table::Table;

/// How a new column of DyscoStMan is rounded. Columns with float32 are weights, and only need the bits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dysco {
    pub bits: u8,
    pub distribution: Distribution,
    pub normalization: Normalization,
}

impl Dysco {
    /// Whether DyscoStMan has something like this.
    pub fn check(&self) -> Result<()> {
        if !BITS.contains(&self.bits) {
            return Err(argument!(
                "Dysco has one of {BITS:?} bits for a number, and not {}",
                self.bits
            ));
        }
        self.distribution
            .values(3)
            .map(drop)
            .map_err(|error| argument!("{error}"))
    }
}

/// The rows that share their factors in a new column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Together {
    pub rows: usize,
    /// One more than the largest number of an antenna.
    pub antennas: usize,
}

/// The only column that has weights.
const WEIGHTS: &str = "WEIGHT_SPECTRUM";
/// Factors take room as well, so that at least about so many rows share them.
const LEAST_ROWS: usize = 32;
/// More bytes than these are never rounded together.
const LARGEST_BLOCK: usize = 1 << 28;

impl Together {
    /// Rows of one time, field and kind of data are next to each other, and there are about as many as in the longest of
    /// such runs. `same` has something for each row that all of these have in common. The cells have this shape.
    ///
    /// casacore cannot read a last block that has room for more rows than the table has. So all of them have to be full.
    pub fn new<T: PartialEq>(same: impl IntoIterator<Item = T>, antennas: [&[i32]; 2], shape: &[usize]) -> Together {
        let (mut rows, mut longest, mut run, mut last) = (0usize, 0, 0, None);
        for one in same.into_iter().map(Some) {
            run = if one == last { run + 1 } else { 1 };
            (rows, longest, last) = (rows + 1, longest.max(run), one);
        }
        let antennas = antennas.into_iter().flatten().copied().max().unwrap_or(-1);
        let most = LARGEST_BLOCK / shape.iter().fold(8usize, |all, &n| all.saturating_mul(n)).max(1);
        let wanted = longest.max(LEAST_ROWS) as f64;
        let small = (1..=rows.isqrt()).filter(|&part| rows.is_multiple_of(part));
        let parts = small.flat_map(|part| [part, rows / part]).filter(|&part| part <= most);
        let far = |part: &usize| (*part as f64 / wanted).ln().abs();
        Together {
            rows: parts.min_by(|a, b| far(a).total_cmp(&far(b))).unwrap_or(1),
            antennas: (antennas + 1) as usize,
        }
    }

    /// The same for the rows of a table, which has to have the columns that a Measurement Set has for this.
    pub fn of(table: &Table, shape: &[usize]) -> Result<Together> {
        let all = Rows::Range(0..table.rows());
        let whole = |name: &str| table.column(name)?.values::<i32>(&all);
        let (times, fields) = (table.column("TIME")?.values::<f64>(&all)?, whole("FIELD_ID")?);
        let kinds = whole("DATA_DESC_ID")?;
        let same = times.iter().map(|time| time.to_bits()).zip(fields).zip(kinds);
        Ok(Together::new(same, [&whole("ANTENNA1")?, &whole("ANTENNA2")?], shape))
    }
}

/// So many bytes of the file are read before they are unpacked, or a little more.
const TOGETHER: usize = 1 << 20;
/// The bits that a number can have.
const BITS: [u8; 8] = [2, 3, 4, 6, 8, 10, 12, 16];
/// Numbers are unpacked in groups. Such a group has as many bytes as a number has bits.
const GROUP: usize = 8;
/// If somebody wants a smaller part of the channels than this, only that part of a row is read.
const FEW: usize = 4;

#[derive(Clone)]
enum Content {
    /// The values that the numbers stand for.
    Visibilities(Symbols),
    /// Numbers are parts of the largest weight in the block. All polarizations have the same.
    Weights,
}

#[derive(Clone)]
struct Column {
    content: Content,
    channels: usize,
    polarizations: usize,
    bits: usize,
    /// Where it starts in a block, and where its numbers start after that.
    offset: u64,
    factors: usize,
}

impl Column {
    /// Numbers that a channel has.
    fn width(&self) -> usize {
        match self.content {
            Content::Visibilities(_) => 2 * self.polarizations,
            Content::Weights => 1,
        }
    }

    /// The number that stands for zero.
    fn zero(&self) -> u16 {
        match &self.content {
            Content::Visibilities(symbols) => (symbols.values.len() / 2 - 1) as u16,
            Content::Weights => 0,
        }
    }
}

#[derive(Clone)]
pub(crate) struct Blocks {
    context: Context,
    source: Arc<dyn Origin>,
    /// Where the first block starts.
    start: u64,
    block_bytes: u64,
    /// So many rows have a place in a block.
    block_rows: usize,
    antennas: usize,
    normalization: Normalization,
    columns: Vec<Column>,
}

/// Fields of the header. Whatever the order of bytes in the table is, the lowest one comes first here.
struct Header<'a>(&'a [u8]);

impl Header<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        let (first, rest) = self
            .0
            .split_first_chunk()
            .ok_or_else(|| damaged!("the header of DyscoStMan is cut off"))?;
        self.0 = rest;
        Ok(*first)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take()?))
    }

    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take()?))
    }
}

/// The file of a new column without any values, up to its first block, and the bytes that it has with all blocks.
pub(crate) fn new_file(
    name: &str,
    how: Dysco,
    dtype: DataType,
    shape: &[usize],
    together: Together,
    rows: u64,
) -> Result<(Vec<u8>, u64)> {
    let [channels, polarizations] = *shape else {
        return Err(argument!(
            "DyscoStMan has cells with channels and polarizations, and none with the shape {shape:?}"
        ));
    };
    if (name == WEIGHTS) != (dtype == DataType::Float) {
        return Err(argument!(
            "casacore demands that the weights in DyscoStMan are called {WEIGHTS}, and are the only column of float32"
        ));
    }
    how.check()?;
    volume(shape)?;
    let block_rows = together.rows.max(1);
    let (width, factors) = match (dtype, how.normalization) {
        (DataType::Float, _) => (1, 1),
        (DataType::Complex, Normalization::Antennas) => {
            (2 * polarizations, polarizations * (channels + together.antennas))
        }
        (DataType::Complex, Normalization::Rows) => (2 * polarizations, polarizations * (channels + block_rows)),
        (DataType::Complex, Normalization::WholeRows) => (2 * polarizations, block_rows),
        _ => {
            return Err(argument!(
                "DyscoStMan has columns of complex64 for visibilities, and of float32 for weights"
            ));
        }
    };
    let numbers = (block_rows * channels * width).checked_mul(how.bits.into());
    let block_bytes = numbers.and_then(|bits| u32::try_from(bits.div_ceil(8) + 4 * factors).ok());
    let block_bytes =
        block_bytes.ok_or_else(|| argument!("a single row of the shape {shape:?} is too large for DyscoStMan"))?;
    // casacore has some room between the headers of columns and the first block.
    let (manager, column) = (b"DyscoStMan", 12);
    let columns_at = 52 + manager.len() as u32;
    let start = columns_at + 2 * column;
    let mut bytes = Vec::new();
    for word in [start, columns_at, 1, manager.len() as u32] {
        bytes.extend(word.to_le_bytes());
    }
    bytes.extend(manager);
    for word in [block_rows as u32, together.antennas as u32, block_bytes, 1] {
        bytes.extend(word.to_le_bytes());
    }
    let (distribution, nu, end) = match how.distribution {
        Distribution::Gaussian => (0, 0.0, 0.0),
        Distribution::Uniform => (1, 0.0, 0.0),
        Distribution::StudentT { nu } => (2, nu, 0.0),
        Distribution::TruncatedGaussian { end } => (3, 0.0, end),
    };
    let normalization = match how.normalization {
        Normalization::Antennas => 0,
        Normalization::Rows => 1,
        Normalization::WholeRows => 2,
    };
    bytes.extend([how.bits, how.bits, distribution, normalization]);
    bytes.extend([nu, end].map(f64::to_le_bytes).concat());
    for word in [column, block_bytes, together.antennas as u32] {
        bytes.extend(word.to_le_bytes());
    }
    bytes.resize(start as usize, 0);
    let blocks = rows.div_ceil(block_rows as u64);
    Ok((bytes, u64::from(start) + blocks * u64::from(block_bytes)))
}

/// Rows that follow each other in a block.
struct Piece {
    block: u64,
    /// Its first row, counted from the start of the block.
    row: usize,
    count: usize,
    /// The place of that row in the result.
    to: usize,
}

impl Blocks {
    pub fn open(context: Context, columns: &[Arc<ColumnDescription>]) -> Result<Blocks> {
        const LONGEST: u64 = 1 << 20;
        let source = context.open("")?;
        let bytes = source.read_range(0..source.size().min(LONGEST))?;
        let mut header = Header(&bytes);
        let (start, columns_at) = (header.u32()?, header.u32()? as usize);
        let (n, length) = (header.u32()? as usize, header.u32()? as usize);
        header.0 = header.0.get(length..).unwrap_or_default(); // the name of this manager
        let (block_rows, antennas, block_bytes) = (header.u32()? as usize, header.u32()? as usize, header.u32()?);
        let version = u16::from_le_bytes(header.take()?);
        header.take::<2>()?;
        if version != 1 {
            return Err(unsupported!("DyscoStMan has the version {version}"));
        }
        let [data_bits, weight_bits, distribution, normalization] = header.take()?;
        let (nu, end) = (header.f64()?, header.f64()?);
        let distribution = match distribution {
            0 => Distribution::Gaussian,
            1 => Distribution::Uniform,
            2 => Distribution::StudentT { nu },
            3 => Distribution::TruncatedGaussian { end },
            other => return Err(unsupported!("DyscoStMan has the distribution {other}")),
        };
        let normalization = match normalization {
            0 => Normalization::Antennas,
            1 => Normalization::Rows,
            2 => Normalization::WholeRows,
            other => return Err(unsupported!("DyscoStMan has the normalization {other}")),
        };
        if n != columns.len() {
            return Err(damaged!("it has {n} columns, but the table gives it {}", columns.len()));
        }
        let mut dysco = Blocks {
            context,
            source,
            start: start.into(),
            block_bytes: block_bytes.into(),
            block_rows,
            antennas,
            normalization,
            columns: Vec::with_capacity(n),
        };
        // Each column has a header of its own, which begins with its length.
        let (mut rest, mut offset) = (bytes.get(columns_at..).unwrap_or_default(), 0);
        for description in columns {
            let mut header = Header(rest);
            let (length, size) = (header.u32()? as usize, header.u32()?);
            rest = rest.get(length.max(8)..).unwrap_or_default();
            let bits = match description.dtype {
                DataType::Float => weight_bits,
                _ => data_bits,
            };
            let column = dysco.column(description, bits.into(), distribution, offset)?;
            let wanted = dysco.bytes(&column);
            // Before anybody has written, there are no blocks.
            if block_rows > 0 && wanted.is_none_or(|wanted| wanted > u64::from(size)) {
                let name = &description.name;
                return Err(damaged!(
                    "the blocks of the column {name} have {size} bytes, which are too few"
                ));
            }
            dysco.columns.push(column);
            offset += u64::from(size);
        }
        if offset > dysco.block_bytes {
            return Err(damaged!(
                "a block has {block_bytes} bytes, and its columns have {offset}"
            ));
        }
        Ok(dysco)
    }

    fn column(
        &self,
        description: &ColumnDescription,
        bits: usize,
        distribution: Distribution,
        offset: u64,
    ) -> Result<Column> {
        let name = &description.name;
        let Some(&[channels, polarizations]) = description.shape.as_deref() else {
            return Err(damaged!(
                "the column {name} of DyscoStMan has no fixed number of channels and polarizations"
            ));
        };
        if !BITS.map(usize::from).contains(&bits) {
            return Err(damaged!("DyscoStMan has {bits} bits for a value"));
        }
        volume(&[channels, polarizations])?;
        let (content, factors) = match description.dtype {
            DataType::Complex => {
                let factors = match self.normalization {
                    Normalization::Antennas => polarizations.saturating_mul(channels + self.antennas),
                    Normalization::Rows => polarizations.saturating_mul(channels + self.block_rows),
                    Normalization::WholeRows => self.block_rows,
                };
                (Content::Visibilities(Symbols::new(distribution, bits)?), factors)
            }
            DataType::Float => (Content::Weights, 1),
            other => return Err(unsupported!("DyscoStMan has the column {name} with the type {other:?}")),
        };
        Ok(Column {
            content,
            channels,
            polarizations,
            bits,
            offset,
            factors,
        })
    }

    /// The bytes that a column needs in a block, if that is a number.
    fn bytes(&self, column: &Column) -> Option<u64> {
        let numbers = (column.channels as u64)
            .checked_mul(column.width() as u64)?
            .checked_mul(self.block_rows as u64)?;
        let bits = numbers.checked_mul(column.bits as u64)?;
        (column.factors as u64).checked_mul(4)?.checked_add(bits.div_ceil(8))
    }

    /// The rows, cut where a block ends.
    fn pieces(&self, rows: &Rows) -> Result<Vec<Piece>> {
        if self.block_rows == 0 {
            return Err(damaged!("nobody has written to DyscoStMan yet"));
        }
        let (mut pieces, mut to, block_rows) = (Vec::new(), 0, self.block_rows as u64);
        for (mut first, mut n) in rows.runs() {
            while n > 0 {
                let row = (first % block_rows) as usize;
                let count = n.min(self.block_rows - row);
                let block = first / block_rows;
                pieces.push(Piece { block, row, count, to });
                (first, n, to) = (first + count as u64, n - count, to + count);
            }
        }
        Ok(pieces)
    }
}

/// What has to be read to make some pieces, and where it is in the memory for them.
struct Reading<'a> {
    dysco: &'a Blocks,
    column: &'a Column,
    /// The numbers that somebody wants of each row, from the first channel to the last one.
    numbers: (usize, usize),
    /// Pieces of the file, with their places in the memory.
    blocks: Vec<Block>,
    size: usize,
    /// Where the factors of each block are that belong to all of its rows.
    common: BTreeMap<u64, usize>,
}

/// Where the parts of a piece are in the memory.
struct Place {
    common: usize,
    own: usize,
    /// The first group of the numbers of its first row, and how many bytes lie between those of two rows. If all rows
    /// are there with everything, there is nothing between them.
    numbers: usize,
    apart: Option<usize>,
}

impl Reading<'_> {
    /// Take bytes from a place in a column of a block to the memory. Behind them is room for zeros.
    fn add(&mut self, block: u64, at: usize, bytes: usize, room: usize) -> Result<usize> {
        let to = self.size;
        let start = block
            .checked_mul(self.dysco.block_bytes)
            .and_then(|start| start.checked_add(self.dysco.start + self.column.offset + at as u64));
        let start = start.ok_or_else(|| damaged!("there is no block {block}"))?;
        self.blocks.push(Block::run(0, start, to, bytes));
        self.size += room.max(bytes);
        Ok(to)
    }

    /// The groups with the numbers from the first one up to the last one, without that.
    fn groups(&mut self, block: u64, first: usize, last: usize) -> Result<usize> {
        let (column, rows) = (self.column, self.dysco.block_rows);
        let end = (column.channels * column.width() * rows * column.bits).div_ceil(8);
        let (from, to) = (first / GROUP * column.bits, last.div_ceil(GROUP) * column.bits);
        // The last group of a block may not be complete.
        self.add(block, column.factors * 4 + from, to.min(end) - from, to - from)
    }

    fn piece(&mut self, piece: &Piece) -> Result<Place> {
        let (dysco, column) = (self.dysco, self.column);
        let shared = match (&column.content, dysco.normalization) {
            (Content::Weights, _) => 1,
            (_, Normalization::Antennas) => column.factors,
            (_, Normalization::Rows) => column.channels * column.polarizations,
            (_, Normalization::WholeRows) => 0,
        };
        let common = match self.common.get(&piece.block) {
            Some(&place) => place,
            None => {
                let place = self.add(piece.block, 0, 4 * shared, 0)?;
                self.common.insert(piece.block, place);
                place
            }
        };
        let each = match (&column.content, dysco.normalization) {
            (Content::Weights, _) | (_, Normalization::Antennas) => 0,
            (_, Normalization::Rows) => column.polarizations,
            (_, Normalization::WholeRows) => 1,
        };
        let own = self.add(piece.block, 4 * (shared + piece.row * each), 4 * piece.count * each, 0)?;
        let row = column.channels * column.width();
        let (first, last) = self.numbers;
        if (last - first) * FEW > row {
            let numbers = self.groups(piece.block, piece.row * row, (piece.row + piece.count) * row)?;
            return Ok(Place {
                common,
                own,
                numbers,
                apart: None,
            });
        }
        let start = self.size;
        // Rows can begin at any place in a group, and some of them touch one group more than others.
        let apart = ((last - first).div_ceil(GROUP) + 1) * column.bits;
        for i in piece.row..piece.row + piece.count {
            self.size = start + (i - piece.row) * apart;
            self.groups(piece.block, i * row + first, i * row + last)?;
        }
        self.size = start + piece.count * apart;
        Ok(Place {
            common,
            own,
            numbers: start,
            apart: Some(apart),
        })
    }

    fn gather(&self, goal: Goal) -> Result<()> {
        let plain = Encoding::Plain { size: 1, swapped: None };
        let mut gather = Gather::new(&self.dysco.source, plain, goal);
        for block in &self.blocks {
            gather.add(block.clone())?;
        }
        gather.finish()
    }
}

fn factors(bytes: &[u8]) -> impl Iterator<Item = f64> + '_ {
    let each = bytes.as_chunks().0.iter();
    each.map(|&bytes| f64::from(f32::from_le_bytes(bytes)))
}

/// Eight numbers of so many bits from as many bytes, the lowest bits first.
fn unpack_groups<const BITS: usize>(bytes: &[u8], out: &mut [u16]) {
    let mask = ((1_u32 << BITS) - 1) as u16;
    for (bytes, out) in bytes.as_chunks::<BITS>().0.iter().zip(out.as_chunks_mut::<GROUP>().0) {
        if BITS <= 8 {
            let mut word = [0; 8];
            word[..BITS].copy_from_slice(bytes);
            let word = u64::from_le_bytes(word);
            for (i, out) in out.iter_mut().enumerate() {
                *out = (word >> (i * BITS)) as u16 & mask;
            }
        } else {
            let mut word = [0; 16];
            word[..BITS].copy_from_slice(bytes);
            let word = u128::from_le_bytes(word);
            for (i, out) in out.iter_mut().enumerate() {
                *out = (word >> (i * BITS)) as u16 & mask;
            }
        }
    }
}

/// The way back.
fn pack_groups<const BITS: usize>(numbers: &[u16], out: &mut [u8]) {
    for (numbers, out) in numbers.as_chunks::<GROUP>().0.iter().zip(out.as_chunks_mut::<BITS>().0) {
        let word = numbers
            .iter()
            .rev()
            .fold(0u128, |word, &number| word << BITS | u128::from(number));
        out.copy_from_slice(&word.to_le_bytes()[..BITS]);
    }
}

fn pack(bits: usize, numbers: &[u16], out: &mut [u8]) {
    match bits {
        2 => pack_groups::<2>(numbers, out),
        3 => pack_groups::<3>(numbers, out),
        4 => pack_groups::<4>(numbers, out),
        6 => pack_groups::<6>(numbers, out),
        8 => pack_groups::<8>(numbers, out),
        10 => pack_groups::<10>(numbers, out),
        12 => pack_groups::<12>(numbers, out),
        16 => pack_groups::<16>(numbers, out),
        _ => unreachable!("`open` has refused {bits} bits"),
    }
}

fn unpack(bits: usize, bytes: &[u8], out: &mut [u16]) {
    match bits {
        2 => unpack_groups::<2>(bytes, out),
        3 => unpack_groups::<3>(bytes, out),
        4 => unpack_groups::<4>(bytes, out),
        6 => unpack_groups::<6>(bytes, out),
        8 => unpack_groups::<8>(bytes, out),
        10 => unpack_groups::<10>(bytes, out),
        12 => unpack_groups::<12>(bytes, out),
        16 => unpack_groups::<16>(bytes, out),
        _ => unreachable!("`open` has refused {bits} bits"),
    }
}

impl StorageManager for Blocks {
    /// The last block has room for rows that nobody has written.
    fn rows(&self) -> Option<u64> {
        None
    }

    fn shape(&self, _table: &Table, column: usize, _row: u64) -> Result<Option<Vec<usize>>> {
        let column = &self.columns[column];
        Ok(Some(vec![column.channels, column.polarizations]))
    }

    fn read(&self, table: &Table, column: usize, rows: &Rows, section: &Section, goal: Goal) -> Result<()> {
        let column = &self.columns[column];
        let shape = [column.channels, column.polarizations];
        if section.shape != shape {
            return Err(other_shape(rows.get(0), &shape, &section.shape));
        }
        if section.is_empty() {
            return Ok(());
        }
        let (channels, width) = (section.spans[0], column.width());
        let last = channels.start + (channels.count - 1) * channels.step;
        let numbers = (channels.start * width, (last + 1) * width);
        let pieces = self.pieces(rows)?;
        // Several pieces are read together, until they are long enough.
        let row_bytes = (column.channels * width * column.bits).div_ceil(8).max(1);
        let mut together = Vec::new();
        for piece in pieces {
            let most = (TOGETHER / row_bytes).max(1);
            for first in (0..piece.count).step_by(most) {
                together.push(Piece {
                    block: piece.block,
                    row: piece.row + first,
                    count: most.min(piece.count - first),
                    to: piece.to + first,
                });
            }
        }
        let new = || Reading {
            dysco: self,
            column,
            numbers,
            blocks: Vec::new(),
            size: 0,
            common: BTreeMap::new(),
        };
        if let Goal::Ask = goal {
            let mut reading = new();
            for piece in &together {
                reading.piece(piece)?;
            }
            return reading.gather(Goal::Ask);
        }
        let Some(out) = goal.memory() else { return Ok(()) };
        let mut rest = &together[..];
        while !rest.is_empty() {
            let (mut reading, mut places) = (new(), Vec::new());
            while let Some((piece, others)) = rest.split_first()
                && (places.is_empty() || reading.size < TOGETHER)
            {
                places.push((piece, reading.piece(piece)?));
                rest = others;
            }
            let mut bytes = vec![0; reading.size];
            reading.gather(Goal::Read(&mut bytes))?;
            match &column.content {
                Content::Visibilities(symbols) => {
                    let values = &symbols.values;
                    self.visibilities(table, column, values, rows, section, numbers, &bytes, &places, out)?;
                }
                Content::Weights => weights(column, section, numbers, &bytes, &places, out),
            }
        }
        Ok(())
    }

    fn write(
        &self,
        table: &Table,
        place: usize,
        rows: &Rows,
        section: &Section,
        values: &[u8],
        threads: usize,
    ) -> Result<()> {
        let column = &self.columns[place];
        let shape = [column.channels, column.polarizations];
        if section.shape != shape {
            return Err(other_shape(rows.get(0), &shape, &section.shape));
        }
        // The rows of each block, and where their values are. If there are two for the same row, the later one counts.
        let mut blocks: BTreeMap<u64, BTreeMap<usize, usize>> = BTreeMap::new();
        for piece in self.pieces(rows)? {
            let these = (0..piece.count).map(|i| (piece.row + i, piece.to + i));
            blocks.entry(piece.block).or_default().extend(these);
        }
        let blocks: Vec<_> = blocks.into_iter().collect();
        let Some(&(last, _)) = blocks.last() else { return Ok(()) };
        let size = self.end(last + 1)?;
        let block_bytes = usize::try_from(self.block_bytes).unwrap_or(usize::MAX).max(1);
        let at_once = (TOGETHER * 16 / block_bytes).clamp(threads.max(1), 1 << 12);
        for blocks in blocks.chunks(at_once) {
            // Somebody who has a file open to change it cannot read it at the same time.
            let now = Blocks {
                source: self.context.open("")?,
                ..self.clone()
            };
            let write =
                |(block, rows): &(u64, BTreeMap<usize, usize>)| now.block(table, place, *block, rows, section, values);
            let ready = pool::map_each(blocks.iter().collect(), threads, write)?;
            let pieces: Vec<_> = ready.iter().map(|(at, bytes)| (*at, bytes.as_slice())).collect();
            if now.source.size() < size {
                self.context.grow("", now.source.size(), size)?;
            }
            self.context.write("", &pieces)?;
        }
        Ok(())
    }

    /// New rows are zero. Those in a block that is there have some numbers already.
    fn extend(&self, _table: &Table, rows: Range<u64>, _shapes: &[Option<Vec<usize>>]) -> Result<Option<Edit>> {
        let Some(block) = rows.start.checked_div(self.block_rows as u64) else {
            // The first values decide how many rows a block has.
            return Ok(None);
        };
        let (first, start) = ((rows.start % self.block_rows as u64) as usize, self.end(block)?);
        let size = self.source.size();
        if first > 0 && start + self.block_bytes <= size {
            for column in &self.columns {
                let bytes = self.source.read_range(self.place(column, block)?)?;
                let (factors, numbers) = bytes.split_at(4 * column.factors);
                let mut factors = factors.to_vec();
                let mut numbers = self.unpack_all(column, numbers);
                numbers[first * column.channels * column.width()..].fill(column.zero());
                let own = match (&column.content, self.normalization) {
                    (Content::Weights, _) | (_, Normalization::Antennas) => factors.len(),
                    (_, Normalization::Rows) => 4 * column.polarizations * (column.channels + first),
                    (_, Normalization::WholeRows) => 4 * first,
                };
                factors[own..].fill(0);
                let bytes = [factors, self.pack_all(column, &mut numbers)].concat();
                self.context.write("", &[(self.place(column, block)?.start, &bytes)])?;
            }
        }
        let whole = self.end(rows.start.div_ceil(self.block_rows as u64))?.min(size);
        let size = self.end(rows.end.div_ceil(self.block_rows as u64))?;
        self.context.grow("", whole, size)?;
        Ok(None)
    }

    fn strings(&self, _table: &Table, _column: usize, _rows: &Rows) -> Result<Vec<Vec<String>>> {
        Err(unsupported!("DyscoStMan has no strings"))
    }

    fn rows_together(&self, _table: &Table, _column: usize) -> u64 {
        self.block_rows as u64
    }
}

/// Call `each` with every row of the pieces: which piece it is, its place there, and its numbers from the first channel
/// on that somebody wants.
fn each_row(
    column: &Column,
    (first, last): (usize, usize),
    bytes: &[u8],
    places: &[(&Piece, Place)],
    mut each: impl FnMut(usize, usize, &[u16]),
) {
    let row = column.channels * column.width();
    let mut unpacked = vec![0; ((last - first).div_ceil(GROUP) + 1) * GROUP];
    for (which, (piece, place)) in places.iter().enumerate() {
        for i in 0..piece.count {
            let start = (piece.row + i) * row + first;
            let from = place.numbers
                + match place.apart {
                    Some(apart) => i * apart,
                    None => (start / GROUP - piece.row * row / GROUP) * column.bits,
                };
            let inside = start % GROUP;
            let groups = (inside + last - first).div_ceil(GROUP);
            unpack(column.bits, &bytes[from..from + groups * column.bits], &mut unpacked);
            each(which, i, &unpacked[inside..inside + last - first]);
        }
    }
}

fn places_in(span: Span) -> impl Iterator<Item = usize> + Clone {
    (span.start..).step_by(span.step).take(span.count)
}

impl Blocks {
    #[allow(clippy::too_many_arguments)]
    fn visibilities(
        &self,
        table: &Table,
        column: &Column,
        values: &[f32],
        rows: &Rows,
        section: &Section,
        numbers: (usize, usize),
        bytes: &[u8],
        places: &[(&Piece, Place)],
        out: &mut [u8],
    ) -> Result<()> {
        let (channels, polarizations, width) = (section.spans[0], section.spans[1], column.width());
        let n = column.polarizations;
        let wanted = places_in(polarizations);
        // Products are made with 64 bits, and rounded once.
        let (mut of_channels, mut known) = (Vec::new(), None);
        let (mut of_antennas, mut of_row) = (Vec::new(), vec![0.0; polarizations.count]);
        let shares_channels = self.normalization != Normalization::WholeRows;
        let pairs = match (self.normalization, places.first(), places.last()) {
            (Normalization::Antennas, Some((first, _)), Some((last, _))) => {
                Some(self.pairs(table, &rows.part(first.to..last.to + last.count))?)
            }
            _ => None,
        };
        let first_row = places.first().map_or(0, |(piece, _)| piece.to);
        let row_bytes = section.len() * 8;
        each_row(column, numbers, bytes, places, |which, i, numbers| {
            let (piece, place) = &places[which];
            if known != Some(place.common) {
                known = Some(place.common);
                let common = &bytes[place.common..];
                of_channels.clear();
                if shares_channels {
                    let all: Vec<f64> = factors(common).take(column.channels * n).collect();
                    of_channels.extend(
                        places_in(channels)
                            .flat_map(|c| wanted.clone().map(move |p| c * n + p))
                            .map(|i| all[i]),
                    );
                }
                if pairs.is_some() {
                    of_antennas = factors(&common[4 * column.channels * n..])
                        .take(self.antennas * n)
                        .collect();
                }
            }
            match (&pairs, self.normalization) {
                (Some(pairs), _) => {
                    let [a, b] = pairs[piece.to + i - first_row];
                    for (factor, p) in of_row.iter_mut().zip(wanted.clone()) {
                        *factor = of_antennas[p * self.antennas + a] * of_antennas[p * self.antennas + b];
                    }
                }
                (_, Normalization::Rows) => {
                    let own: Vec<f64> = factors(&bytes[place.own + 4 * i * n..]).take(n).collect();
                    of_row
                        .iter_mut()
                        .zip(wanted.clone())
                        .for_each(|(factor, p)| *factor = own[p]);
                }
                _ => {
                    let own = factors(&bytes[place.own + 4 * i..]).next().unwrap_or(f64::NAN);
                    of_row.fill(own);
                }
            }
            let to = (piece.to + i) * row_bytes;
            let out = out[to..to + row_bytes].as_chunks_mut::<8>().0;
            let value = |number: u16, factor: f64| (f64::from(values[usize::from(number)]) * factor) as f32;
            let put = |out: &mut [u8; 8], pair: &[u16], factor: f64| {
                let (re, im) = out.split_at_mut(4);
                re.copy_from_slice(&value(pair[0], factor).to_ne_bytes());
                im.copy_from_slice(&value(pair[1], factor).to_ne_bytes());
            };
            let channels = numbers.chunks_exact(width).step_by(channels.step);
            for (c, (numbers, out)) in channels.zip(out.chunks_exact_mut(polarizations.count)).enumerate() {
                for (p, (out, place)) in out.iter_mut().zip(wanted.clone()).enumerate() {
                    let factor = match shares_channels {
                        true => of_channels[c * polarizations.count + p] * of_row[p],
                        false => of_row[p],
                    };
                    put(out, &numbers[2 * place..2 * place + 2], factor);
                }
            }
        });
        Ok(())
    }

    /// The first byte behind so many blocks.
    fn end(&self, blocks: u64) -> Result<u64> {
        let end = blocks
            .checked_mul(self.block_bytes)
            .and_then(|bytes| bytes.checked_add(self.start));
        end.ok_or_else(|| damaged!("there cannot be {blocks} blocks"))
    }

    /// The bytes of a column in a block.
    fn place(&self, column: &Column, block: u64) -> Result<Range<u64>> {
        let start = self.end(block)? + column.offset;
        Ok(start..start + self.bytes(column).unwrap_or_default())
    }

    /// All numbers in a block, and some behind them.
    fn unpack_all(&self, column: &Column, bytes: &[u8]) -> Vec<u16> {
        let groups = (self.block_rows * column.channels * column.width()).div_ceil(GROUP);
        let mut bytes = bytes.to_vec();
        bytes.resize(groups * column.bits, 0);
        let mut numbers = vec![0; groups * GROUP];
        unpack(column.bits, &bytes, &mut numbers);
        numbers
    }

    fn pack_all(&self, column: &Column, numbers: &mut [u16]) -> Vec<u8> {
        let count = self.block_rows * column.channels * column.width();
        numbers[count..].fill(0);
        let mut bytes = vec![0; numbers.len() / GROUP * column.bits];
        pack(column.bits, numbers, &mut bytes);
        bytes.truncate((count * column.bits).div_ceil(8));
        bytes
    }

    /// Everything of a column in a block with new values in some of its rows, and the place for it in the file. `rows` says
    /// which ones, and where their values are.
    fn block(
        &self,
        table: &Table,
        place: usize,
        block: u64,
        rows: &BTreeMap<usize, usize>,
        section: &Section,
        values: &[u8],
    ) -> Result<(u64, Vec<u8>)> {
        let column = &self.columns[place];
        let range = self.place(column, block)?;
        let (dtype, cell) = match column.content {
            Content::Visibilities(_) => (DType::Complex64, 2),
            Content::Weights => (DType::Float32, 1),
        };
        let first = block * self.block_rows as u64;
        let there = table.rows().saturating_sub(first).min(self.block_rows as u64);
        let all = Rows::Range(first..first + there);
        let is_whole = rows.len() as u64 == there && *section == Section::all(&section.shape);
        // Complex numbers are pairs here.
        let shape = [there as usize, column.channels, column.polarizations, cell];
        let mut whole = Array::new(DType::Float32, &shape)?;
        // Behind the end of the file, nobody has written anything.
        let old = match range.end <= self.source.size() && !is_whole {
            true => Some(self.source.read_range(range.clone())?),
            false => None,
        };
        match &old {
            Some(_) => self.read(
                table,
                place,
                &all,
                &Section::all(&section.shape),
                Goal::Read(whole.bytes_mut()),
            )?,
            None => whole.bytes_mut().fill(0),
        }
        let encoding = Encoding::Plain {
            size: dtype.size(),
            swapped: None,
        };
        let row_values = column.channels * column.polarizations;
        for (&row, &from) in rows {
            let to = section.block(0, (row * row_values) as u64, from * section.len(), 1);
            collect(values, &to, encoding, 0, whole.bytes_mut());
        }
        let values = whole.numbers::<f32>();
        let mut numbers = match &old {
            Some(old) => self.unpack_all(column, &old[4 * column.factors..]),
            None => self.unpack_all(column, &[]),
        };
        let row_numbers = column.channels * column.width();
        if old.is_none() {
            numbers.fill(column.zero());
        }
        let old_factors: Option<Vec<f32>> = old.map(|old| {
            let factors = old[..4 * column.factors].as_chunks().0.iter();
            factors.map(|&factor| f32::from_le_bytes(factor)).collect()
        });
        let every = (0..there as usize).collect::<Vec<_>>();
        let changed: Vec<usize> = rows.keys().copied().collect();
        let mut factors;
        match &column.content {
            Content::Visibilities(symbols) => {
                let pairs = match self.normalization {
                    Normalization::Antennas => self.pairs(table, &all)?,
                    _ => Vec::new(),
                };
                let all = Visibilities {
                    normalization: self.normalization,
                    channels: column.channels,
                    polarizations: column.polarizations,
                    values: &values[..cell * row_values * there as usize],
                    antennas: self.antennas,
                    pairs: &pairs,
                };
                factors = all.fit(symbols)?;
                factors.resize(column.factors, 0.0);
                if changed.len() < there as usize && all.are_lost(symbols, &factors, &changed)? {
                    let (n, first) = (self.block_rows, block * self.block_rows as u64);
                    return Err(argument!(
                        "row {} and others would lose most of their bits, because stronger ones have the same factors. \
                         Write all rows from {first} to {} at once, and in the same way every {n} rows",
                        first + changed[0] as u64,
                        first + there
                    ));
                }
                let kept = old_factors.and_then(|old| all.keep(symbols, &old, &factors, &changed));
                let to_do = if kept.is_some() { changed } else { every };
                factors = kept.unwrap_or(factors);
                for row in to_do {
                    let mut chance = Chance((first + row as u64) << 16 | place as u64);
                    let out = &mut numbers[row * row_numbers..][..row_numbers];
                    all.numbers(symbols, &factors, row, &mut chance, out);
                }
            }
            Content::Weights => {
                let weight = |channel: &[f32]| channel.iter().copied().fold(f32::INFINITY, f32::min);
                let weights: Vec<f32> = values.chunks_exact(column.polarizations).map(weight).collect();
                if let Some(wrong) = values.iter().find(|weight| !(weight.is_finite() && **weight >= 0.0)) {
                    return Err(argument!("DyscoStMan has no weight {wrong}, only numbers from 0 on"));
                }
                let largest = weights.iter().copied().fold(0.0, f32::max);
                // The others stay as they are, unless that makes the new ones less exact.
                let kept = old_factors
                    .map(|old| old[0])
                    .filter(|&old| largest <= old && old <= 2.0 * largest);
                let to_do = if kept.is_some() { changed } else { every };
                let factor = kept.unwrap_or(largest);
                let last = f64::from((1u32 << column.bits) - 1);
                for row in to_do {
                    let out = &mut numbers[row * row_numbers..][..row_numbers];
                    for (out, &weight) in out.iter_mut().zip(&weights[row * row_numbers..]) {
                        *out = (f64::from(weight) / f64::from(factor) * last).round() as u16;
                    }
                }
                factors = vec![factor];
            }
        }
        let factors = factors.iter().flat_map(|factor| factor.to_le_bytes());
        let mut bytes: Vec<u8> = factors.collect();
        bytes.extend(self.pack_all(column, &mut numbers));
        Ok((range.start, bytes))
    }

    /// The two antennas of these rows. They are in other columns of the table.
    fn pairs(&self, table: &Table, rows: &Rows) -> Result<Vec<[usize; 2]>> {
        let antennas = |name: &str| {
            let column = table.column(name)?;
            if column.dtype()? != bolide_base::DType::Int32 {
                return Err(damaged!("the column {name} has no numbers of antennas"));
            }
            let mut bytes = vec![0; rows.len() * 4];
            column.read_once(rows, &Section::all(&[]), &mut bytes, 1)?;
            let antenna = |&bytes: &[u8; 4]| {
                let antenna = i32::from_ne_bytes(bytes);
                let known = usize::try_from(antenna).ok().filter(|&antenna| antenna < self.antennas);
                known.ok_or_else(|| {
                    damaged!(
                        "DyscoStMan has {} antennas, and none with the number {antenna}",
                        self.antennas
                    )
                })
            };
            bytes.as_chunks().0.iter().map(antenna).collect::<Result<Vec<_>>>()
        };
        let (first, second) = (antennas("ANTENNA1")?, antennas("ANTENNA2")?);
        Ok(first.into_iter().zip(second).map(|(a, b)| [a, b]).collect())
    }
}

fn weights(
    column: &Column,
    section: &Section,
    numbers: (usize, usize),
    bytes: &[u8],
    places: &[(&Piece, Place)],
    out: &mut [u8],
) {
    let (channels, polarizations) = (section.spans[0], section.spans[1].count);
    let (row_bytes, largest) = (section.len() * 4, f64::from((1_u32 << column.bits) - 1));
    each_row(column, numbers, bytes, places, |which, i, numbers| {
        let (piece, place) = &places[which];
        let factor = factors(&bytes[place.common..]).next().unwrap_or(f64::NAN);
        let to = (piece.to + i) * row_bytes;
        let out = out[to..to + row_bytes].as_chunks_mut::<4>().0;
        for (&number, out) in numbers
            .iter()
            .step_by(channels.step)
            .zip(out.chunks_exact_mut(polarizations))
        {
            out.fill(((factor * f64::from(number) / largest) as f32).to_ne_bytes());
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_of_any_length() {
        for bits in [2, 3, 4, 6, 8, 10, 12, 16] {
            let numbers: Vec<u16> = (0..40_u32).map(|i| (i * 40_503 % (1 << bits)) as u16).collect();
            let mut bytes = vec![0_u8; 40 * bits / 8];
            for (i, number) in numbers.iter().enumerate() {
                for bit in (0..bits).filter(|bit| number >> bit & 1 == 1) {
                    bytes[(i * bits + bit) / 8] |= 1 << ((i * bits + bit) % 8);
                }
            }
            let mut found = vec![0; 40];
            unpack(bits, &bytes, &mut found);
            assert_eq!(found, numbers, "{bits} bits");
            let mut again = vec![0xff; bytes.len()];
            pack(bits, &numbers, &mut again);
            assert_eq!(again, bytes, "{bits} bits");
        }
    }
}
