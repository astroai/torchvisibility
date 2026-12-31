//! DyscoStMan: visibilities and weights that are rounded to a few bits, as LOFAR and MWA keep them.
//!
//! Rows are put together to blocks, which have all pairs of antennas at one time. A block has some factors for each
//! column, and then a number of a few bits for each value, which says which one it is of the [values of a
//! distribution](Distribution). The product of both is the visibility. docs/dysco.md has the format in words.

use std::collections::BTreeMap;
use std::sync::Arc;

use bolide_base::Result;
use bolide_gather::{Block, Encoding, Gather, Goal, Origin};

use crate::cells::{Rows, Section, Span, volume};
use crate::description::ColumnDescription;
use crate::distribution::Distribution;
use crate::error::{damaged, unsupported};
use crate::manager::{Context, StorageManager, other_shape};
use crate::record::DataType;
use crate::table::Table;

/// So many bytes of the file are read before they are unpacked, or a little more.
const TOGETHER: usize = 1 << 20;
/// Numbers are unpacked in groups. Such a group has as many bytes as a number has bits.
const GROUP: usize = 8;
/// If somebody wants a smaller part of the channels than this, only that part of a row is read.
const FEW: usize = 4;

/// What the factors of visibilities belong to.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Normalization {
    /// Each channel, and each of the two antennas.
    Antennas,
    /// Each channel, and each row.
    Rows,
    /// Each row, whatever the polarization is.
    WholeRows,
}

enum Content {
    /// The values that the numbers stand for.
    Visibilities(Vec<f32>),
    /// Numbers are parts of the largest weight in the block. All polarizations have the same.
    Weights,
}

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
}

pub(crate) struct Dysco {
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

/// Rows that follow each other in a block.
struct Piece {
    block: u64,
    /// Its first row, counted from the start of the block.
    row: usize,
    count: usize,
    /// The place of that row in the result.
    to: usize,
}

impl Dysco {
    pub fn open(context: Context, columns: &[Arc<ColumnDescription>]) -> Result<Dysco> {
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
        let mut dysco = Dysco {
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
        if !matches!(bits, 2 | 3 | 4 | 6 | 8 | 10 | 12 | 16) {
            return Err(damaged!("DyscoStMan has {bits} bits for a value"));
        }
        volume(&[channels, polarizations])?;
        let (content, factors) = match description.dtype {
            // The last number stands for all values that are not finite.
            DataType::Complex => {
                let mut values = distribution.values((1 << bits) - 1)?;
                values.push(f32::NAN);
                let factors = match self.normalization {
                    Normalization::Antennas => polarizations.saturating_mul(channels + self.antennas),
                    Normalization::Rows => polarizations.saturating_mul(channels + self.block_rows),
                    Normalization::WholeRows => self.block_rows,
                };
                (Content::Visibilities(values), factors)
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
    dysco: &'a Dysco,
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

impl StorageManager for Dysco {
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
                Content::Visibilities(values) => {
                    self.visibilities(table, column, values, rows, section, numbers, &bytes, &places, out)?;
                }
                Content::Weights => weights(column, section, numbers, &bytes, &places, out),
            }
        }
        Ok(())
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

impl Dysco {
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
        }
    }
}
