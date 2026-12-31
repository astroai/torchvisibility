//! SiscoStMan: visibilities that are packed without a loss, as casacore can write them since 2026.
//!
//! The mantissa of each number is written as the difference to what the numbers before it lead to, in frequency and at
//! the times before. That makes it small, so that deflate finds something to do. The price is that a row can only be read
//! after all others of the same pair of antennas. This keeps the last numbers of every pair, so that whoever reads the
//! rows in their order does not start again each time.

use std::collections::HashMap;
use std::sync::Arc;

use bolide_base::lock::Lock;
use bolide_base::{Array, DType, Result, pool};
use bolide_gather::{Goal, Origin};
use libdeflater::Decompressor;

use crate::cells::{Rows, Section};
use crate::description::ColumnDescription;
use crate::error::{damaged, unsupported};
use crate::manager::{Context, StorageManager, other_shape};
use crate::record::DataType;
use crate::table::Table;

/// The name, two versions, some room and the level come before the first chunk.
const HEADER: usize = 21;
/// So many unpacked bytes are in memory at a time, or one chunk.
const TOGETHER: usize = 1 << 24;
/// Deflate cannot make more of one byte than this.
const LARGEST_RATIO: u64 = 1100;
/// So many places in the file are remembered. Threads that read one batch each do not always ask in the right order.
const PLACES: usize = 4;

/// Which polarizations are in the file.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    All,
    /// The first and the last of four. The others are zero.
    Diagonal,
    /// One number for the first and the last of four.
    StokesI,
}

/// A float as a whole number and an exponent. While differences are made, the mantissa can have more or fewer bits than
/// that of a float, but never more than 32 besides its sign.
#[derive(Clone, Copy)]
struct Parts {
    mantissa: i64,
    exponent: i8,
}

/// Zeros, the smallest numbers, infinities and those that are none have an exponent that is not one.
fn is_plain(exponent: i8) -> bool {
    (exponent as u8).wrapping_add(127) != 0 && exponent != i8::MIN
}

/// What is left of a mantissa in 32 bits, without its sign. Whoever adds the difference again gets the same number.
fn wrap(mantissa: i64) -> i64 {
    let sign = mantissa >> 63;
    ((((mantissa ^ sign) - sign) & 0xffff_ffff) ^ sign) - sign
}

/// The float with these parts. Its sign is needed for zeros.
fn float(Parts { mantissa, exponent }: Parts, is_negative: bool) -> f32 {
    let mantissa = mantissa.unsigned_abs();
    let sign = u32::from(is_negative) << 31;
    let of = |mantissa: u64, exponent: i8| {
        let exponent = u32::from((exponent as u8).wrapping_add(127));
        f32::from_bits(mantissa as u32 & 0x7f_ffff | exponent << 23 | sign)
    };
    if !is_plain(exponent) {
        return of(mantissa, exponent);
    }
    if mantissa == 0 {
        return f32::from_bits(sign);
    }
    // The highest bit goes to the place where a float leaves it out.
    let bits = 64 - mantissa.leading_zeros();
    of(mantissa << 24 >> bits, exponent.wrapping_add((bits as i8) - 24))
}

impl Parts {
    const ZERO: Parts = Parts {
        mantissa: 0,
        exponent: 0,
    };

    fn of(float: f32) -> Parts {
        let bits = float.to_bits();
        let mantissa = i64::from(bits & 0x7f_ffff | 0x80_0000);
        let sign = -i64::from(bits >> 31);
        Parts {
            mantissa: (mantissa ^ sign) - sign,
            exponent: ((bits >> 23) as u8).wrapping_sub(127) as i8,
        }
    }

    /// Add a guess to a difference. Tells whether the sum is negative, which for zero is what it was before.
    fn add(&mut self, guess: i64, was_negative: bool) -> bool {
        self.mantissa += guess;
        if self.mantissa.unsigned_abs() >> 32 != 0 {
            self.mantissa = wrap(self.mantissa);
        }
        self.mantissa < 0 || self.mantissa == 0 && was_negative
    }

    /// By how many bits the mantissa has to go to the left for this exponent. More than 7 are too many.
    fn shift(self, exponent: i8) -> i32 {
        i32::from(self.exponent) - i32::from(exponent)
    }

    /// The mantissa of the same number with another exponent. What it loses to the right never makes it larger.
    fn matched(self, exponent: i8) -> i64 {
        let right = match 7 - self.shift(exponent) {
            right @ 0..32 => right,
            // By then, nothing is left.
            _ => 63,
        };
        let lost = i64::MAX >> (63 - right);
        let mantissa = self.mantissa << 7;
        (mantissa + (mantissa >> 63 & lost)) >> right
    }
}

/// How a number is guessed from those before it.
#[derive(Clone, Copy, PartialEq)]
enum Guess {
    /// The curve through the last ones, which is a constant, a line, a parabola or a cubic.
    Curve,
    /// The line or parabola that fits best to one more than it needs. For two numbers, that is their mean.
    Fit,
}

/// Guess the mantissa of the next number with this exponent from the last ones, the latest one first.
#[inline]
fn guess(how: Guess, last: &[Parts], exponent: i8) -> i64 {
    match last {
        &[a, b] => guess_from(how, [a, b], exponent),
        &[a, b, c] => guess_from(how, [a, b, c], exponent),
        &[a, b, c, d] => guess_from(how, [a, b, c, d], exponent),
        _ => guess_from_fewer(last, exponent),
    }
}

#[inline]
fn guess_from<const N: usize>(how: Guess, last: [Parts; N], exponent: i8) -> i64 {
    // The sums below have less than 32 bits if no number is larger. The highest factors are those of four.
    let most: i64 = if N < 4 { 1 << 29 } else { 1 << 27 };
    let (mut same, mut is_good, mut is_small) = ([0; 4], true, true);
    for (same, last) in same.iter_mut().zip(last) {
        is_good &= is_plain(last.exponent) & (last.shift(exponent) <= 7);
        *same = last.matched(exponent);
        is_small &= (*same + most) as u64 <= 2 * most as u64;
    }
    if !is_good {
        return guess_from_fewer(&last, exponent);
    }
    unless_large(match is_small {
        true => sum(how, N, same, |number| number),
        false => sum_in_32_bits(how, N, same),
    })
}

#[inline]
fn sum(how: Guess, n: usize, [a, b, c, d]: [i64; 4], step: impl Fn(i64) -> i64) -> i64 {
    match (how, n) {
        (Guess::Curve, 2) => step(step(2 * a) - b),
        (Guess::Fit, 2) => step(a + b) / 2,
        (Guess::Curve, 3) => step(step(step(3 * a) - step(3 * b)) + c),
        (Guess::Fit, 3) => step(step(step(4 * a) + b) - step(2 * c)) / 3,
        (Guess::Curve, _) => step(step(step(step(4 * a) - step(6 * b)) + step(4 * c)) - d),
        (Guess::Fit, _) => step(step(step(step(9 * a) - step(3 * b)) - step(5 * c)) + step(3 * d)) / 4,
    }
}

/// The writer has 32 bits for each step, and loses what is above.
#[cold]
fn sum_in_32_bits(how: Guess, n: usize, same: [i64; 4]) -> i64 {
    sum(how, n, same.map(wrap), wrap)
}

/// A guess that is much too large is worse than none.
fn unless_large(guess: i64) -> i64 {
    if guess.unsigned_abs() >> 25 == 0 { guess } else { 0 }
}

/// Some of the last numbers do not help, because they are no plain numbers, or much larger than the next one.
#[cold]
fn guess_from_fewer(last: &[Parts], exponent: i8) -> i64 {
    let curve = |last: &[Parts]| guess(Guess::Curve, last, exponent);
    let n = last.len();
    if n == 0 {
        return 0;
    }
    if n == 1 {
        let shift = last[0].shift(exponent);
        return match shift {
            _ if !is_plain(last[0].exponent) => 0,
            2.. => 0,
            1 => unless_large(wrap(last[0].matched(exponent))),
            _ => last[0].matched(exponent),
        };
    }
    // One that is no plain number is left out, or two.
    match last.iter().position(|last| !is_plain(last.exponent)) {
        Some(0) => return curve(&last[1..2]),
        Some(first) => return curve(&last[..first]),
        None => {}
    }
    let is_too_large = |i: usize| last[i].shift(exponent) > 7;
    match (2..n).rev().find(|&i| is_too_large(i)) {
        Some(oldest) => curve(&last[..oldest]),
        // With two of them, there is no guess if one does not fit.
        None if n == 2 => 0,
        None if is_too_large(1) => curve(&last[..1]),
        None => curve(&last[1..2]),
    }
}

/// How numbers are guessed, and from how many of the last ones: for the next channel, and for the next time.
#[derive(Clone, Copy)]
struct Level {
    how: Guess,
    channels: usize,
    times: usize,
}

impl Level {
    /// There is none for the level at which numbers are written as they are.
    fn new(level: i8) -> Result<Option<Level>> {
        let (how, channels, times) = match level {
            -1 => return Ok(None),
            0..=3 => (Guess::Curve, level as usize + 1, level as usize + 1),
            10..=12 => (Guess::Fit, level as usize - 8, level as usize - 8),
            21 => (Guess::Curve, 3, 2),
            _ => return Err(unsupported!("SiscoStMan has the level {level}")),
        };
        Ok(Some(Level { how, channels, times }))
    }

    /// As long as there are not enough numbers, a curve goes through those that are there.
    fn how(self, n: usize, wanted: usize) -> Guess {
        if n == wanted { self.how } else { Guess::Curve }
    }
}

/// What the file has for the real or imaginary parts of some numbers.
struct Packed<'a> {
    /// The bytes of the mantissas, the lowest one first. The highest bit is the sign.
    mantissas: [&'a [u8]; 4],
    exponents: &'a [u8],
}

impl Packed<'_> {
    /// A number, and whether it is negative, which zeros can be too.
    fn get(&self, i: usize) -> (Parts, bool) {
        let bits = u32::from_le_bytes(self.mantissas.map(|bytes| bytes[i]));
        let (mantissa, sign) = (i64::from(bits & 0x7fff_ffff), -i64::from(bits >> 31));
        let parts = Parts {
            mantissa: (mantissa ^ sign) - sign,
            exponent: self.exponents[i] as i8,
        };
        (parts, sign != 0)
    }
}

/// The last numbers of all channels, the latest time first.
#[derive(Clone, Default)]
struct Last {
    times: Vec<Vec<f32>>,
}

impl Last {
    /// The numbers of the next time.
    fn next(&mut self, level: Level, packed: &Packed) -> &[f32] {
        let n = packed.exponents.len();
        let mut new = if self.times.len() == level.times {
            self.times.pop().unwrap_or_default()
        } else {
            Vec::new()
        };
        // The oldest one is still needed, so `new` begins with it.
        let oldest = (!new.is_empty()).then(|| new.clone());
        new.resize(n, 0.0);
        let times: Vec<&[f32]> = self.times.iter().map(Vec::as_slice).chain(oldest.as_deref()).collect();
        // First comes the difference to the guess from other times, which is guessed itself from other channels.
        let mut channels = [Parts::ZERO; 4];
        let mut before = [Parts::ZERO; 4];
        let of_times = level.how(times.len(), level.times);
        for (i, new) in new.iter_mut().enumerate() {
            let (mut value, mut is_negative) = packed.get(i);
            let is_plain = is_plain(value.exponent);
            if is_plain {
                let n = i.min(level.channels);
                let guess = guess(level.how(n, level.channels), &channels[..n], value.exponent);
                is_negative = value.add(guess, is_negative);
            }
            channels = [value, channels[0], channels[1], channels[2]];
            if is_plain {
                for (before, time) in before.iter_mut().zip(&times) {
                    *before = Parts::of(time[i]);
                }
                let guess = guess(of_times, &before[..times.len()], value.exponent);
                is_negative = value.add(guess, is_negative);
            }
            *new = float(value, is_negative);
        }
        self.times.insert(0, new);
        &self.times[0]
    }
}

/// Unpacked numbers of many rows: first the mantissas, byte by byte, and then the exponents.
#[derive(Clone)]
struct Chunk {
    bytes: Arc<Vec<u8>>,
    /// So many bytes a mantissa has.
    width: usize,
}

impl Chunk {
    fn len(&self) -> usize {
        self.bytes.len() / (self.width + 1)
    }

    fn packed(&self, start: usize, n: usize) -> Packed<'_> {
        let part = |which: usize| &self.bytes[which * self.len() + start..][..n];
        Packed {
            // Without a fourth byte, `Direct` is what reads them.
            mantissas: [0, 1, 2, 3].map(|which| part(which.min(self.width - 1))),
            exponents: part(self.width),
        }
    }

    /// Numbers that are written as they are. The third byte has the sign where the highest bit would be, which is always
    /// set.
    fn plain(&self, start: usize, n: usize) -> impl Iterator<Item = f32> + '_ {
        let packed = self.packed(start, n);
        (0..n).map(move |i| {
            let [low, middle, high, _] = packed.mantissas.map(|bytes| bytes[i]);
            let parts = Parts {
                mantissa: u32::from_le_bytes([low, middle, high | 0x80, 0]).into(),
                exponent: packed.exponents[i] as i8,
            };
            float(parts, high & 0x80 != 0)
        })
    }
}

/// The antennas, the field and the kind of data of some rows. What comes later depends on the same ones before.
type Baseline = [i32; 4];

/// A place in the file, with what the next rows need.
#[derive(Clone)]
struct Place {
    /// The next row.
    row: u64,
    /// Where the next chunk starts, and its two lengths if they are known.
    at: u64,
    chunk: Option<Chunk>,
    /// So many numbers of the chunk are done.
    done: usize,
    baselines: HashMap<Baseline, Vec<[Last; 2]>>,
}

/// The numbers of one polarization in a row: which chunk they are in, and where.
struct Piece {
    chunk: usize,
    start: usize,
}

/// A row that has to be read, at least to know what comes after it.
struct Work<'a> {
    row: u64,
    channels: usize,
    pieces: Vec<Piece>,
    out: Option<&'a mut [u8]>,
}

/// The shapes of cells, if not all have the same.
enum Shapes {
    Same([usize; 2]),
    /// The first row of each run of the same shape. The last one has none.
    Runs(Vec<(u64, Option<[usize; 2]>)>),
}

pub(crate) struct Sisco {
    source: Arc<dyn Origin>,
    level: Option<Level>,
    mode: Mode,
    shapes: Shapes,
    places: Lock<Vec<Place>>,
}

fn inflate(packed: &[u8], length: usize) -> Result<Vec<u8>> {
    let mut bytes = vec![0; length];
    match Decompressor::new().deflate_decompress(packed, &mut bytes) {
        Ok(n) if n == length => Ok(bytes),
        _ => Err(damaged!("a chunk cannot be unpacked")),
    }
}

/// Whether deflate can have made so much of so little. A damaged file does not get memory before that is known.
fn check(length: u64, packed: u64) -> Result<usize> {
    let most = packed.saturating_mul(LARGEST_RATIO);
    let length = usize::try_from(length).ok().filter(|_| length <= most);
    length.ok_or_else(|| damaged!("a chunk of {packed} bytes cannot be that long"))
}

/// The shapes are in a file of their own: the number of axes and then their lengths, for each row, in chunks.
fn shapes(source: &dyn Origin) -> Result<Vec<(u64, Option<[usize; 2]>)>> {
    let word = |at: u64| {
        let bytes = source.read_range(at..at + 4)?;
        Ok(u64::from(u32::from_le_bytes(
            bytes.try_into().expect("it has four bytes"),
        )))
    };
    let (mut at, mut rows, mut runs) = (0, 0, Vec::new());
    // The axes of a shape can go on in the next chunk.
    let (mut shape, mut left) = (Vec::new(), None);
    while at < source.size() {
        let (length, packed) = (word(at)?, word(at + 4)?);
        let length = check(length, packed)?;
        let numbers = inflate(&source.read_range(at + 8..at + 8 + packed)?, length)?;
        at += 8 + packed;
        for &number in numbers.as_chunks::<8>().0 {
            let number = u64::from_le_bytes(number);
            match &mut left {
                None => left = Some(number),
                Some(left) => {
                    shape.push(usize::try_from(number).ok().filter(|&n| n <= i32::MAX as usize));
                    *left -= 1;
                }
            }
            if left != Some(0) {
                continue;
            }
            let found = match shape[..] {
                [] => None,
                [Some(polarizations), Some(channels)] => Some([channels, polarizations]),
                _ => return Err(damaged!("row {rows} has the shape {shape:?}")),
            };
            if runs.last().is_none_or(|&(_, last)| last != found) {
                runs.push((rows, found));
            }
            (rows, left) = (rows + 1, None);
            shape.clear();
        }
    }
    if left.is_some() {
        return Err(damaged!("the last shape is cut off"));
    }
    runs.push((rows, None));
    Ok(runs)
}

impl Sisco {
    pub fn open(context: Context, columns: &[Arc<ColumnDescription>]) -> Result<Sisco> {
        let column = match columns {
            [column] if column.dtype == DataType::Complex && column.is_array => column,
            _ => return Err(damaged!("SiscoStMan has other columns than one with visibilities")),
        };
        let source = context.open("")?;
        let header = source.read_range(0..HEADER as u64)?;
        if header[..8] != *b"Sisco\0\0\0" {
            return Err(damaged!("the file does not begin with Sisco"));
        }
        let version = u16::from_le_bytes([header[8], header[9]]);
        let mode = match version >> 14 {
            0 => Mode::All,
            1 => Mode::Diagonal,
            2 => Mode::StokesI,
            _ => return Err(damaged!("the file has two modes at once")),
        };
        if version & 0x3fff != 2 {
            return Err(unsupported!("SiscoStMan has the version {}", version & 0x3fff));
        }
        let shapes = match column.shape.as_deref() {
            Some(&[channels, polarizations]) => Shapes::Same([channels, polarizations]),
            Some(shape) => return Err(damaged!("the cells have the shape {shape:?}")),
            None => Shapes::Runs(shapes(&*context.open("-shapes")?)?),
        };
        Ok(Sisco {
            source,
            level: Level::new(header[20] as i8)?,
            mode,
            shapes,
            places: Lock::default(),
        })
    }

    fn shape(&self, row: u64) -> Option<[usize; 2]> {
        match &self.shapes {
            Shapes::Same(shape) => Some(*shape),
            Shapes::Runs(runs) => {
                let i = runs.partition_point(|&(first, _)| first <= row);
                i.checked_sub(1).and_then(|i| runs[i].1)
            }
        }
    }

    /// Which polarizations of a cell are in the file.
    fn written(&self, polarizations: usize) -> Result<&'static [usize]> {
        const FIRST: [usize; 4] = [0, 1, 2, 3];
        match (self.mode, polarizations) {
            (Mode::All, 0..=4) => Ok(&FIRST[..polarizations]),
            (Mode::Diagonal, 4) => Ok(&[0, 3]),
            (Mode::StokesI, 4) => Ok(&[0]),
            _ => Err(damaged!("a cell has {polarizations} polarizations")),
        }
    }

    /// A place at a row or before it, and as close as possible. Others keep theirs.
    fn place(&self, row: u64) -> Place {
        let mut places = self.places.lock();
        let best = (0..places.len()).filter(|&i| places[i].row <= row);
        match best.max_by_key(|&i| places[i].row) {
            // Somebody else may want the rows that are left out.
            Some(i) if places[i].row < row => places[i].clone(),
            Some(i) => places.remove(i),
            None => Place {
                row: 0,
                at: HEADER as u64,
                chunk: None,
                done: 0,
                baselines: HashMap::new(),
            },
        }
    }

    fn keep(&self, place: Place) {
        let mut places = self.places.lock();
        places.retain(|other| other.row != place.row);
        if places.len() == PLACES {
            places.remove(0);
        }
        places.push(place);
    }

    /// What these rows depend on.
    fn baselines(table: &Table, rows: &Rows) -> Result<Vec<Baseline>> {
        let mut baselines = vec![[0; 4]; rows.len()];
        for (i, name) in ["ANTENNA1", "ANTENNA2", "FIELD_ID", "DATA_DESC_ID"]
            .into_iter()
            .enumerate()
        {
            let column = table.column(name)?;
            if column.description().is_array || column.dtype()? != DType::Int32 {
                return Err(damaged!("the column {name} should have whole numbers"));
            }
            let mut numbers = Array::new(DType::Int32, &[rows.len()])?;
            column.read_once(rows, &Section::all(&[]), numbers.bytes_mut(), 1)?;
            let numbers = baselines.iter_mut().zip(numbers.numbers::<i32>());
            numbers.for_each(|(baseline, &number)| baseline[i] = number);
        }
        Ok(baselines)
    }

    /// Read rows from a place on, as many as fit into memory. For some of them, there is memory for the result.
    fn go_on<'a>(
        &self,
        table: &Table,
        place: &mut Place,
        last: u64,
        section: &Section,
        wanted: &mut std::iter::Peekable<impl Iterator<Item = (u64, &'a mut [u8])>>,
        threads: usize,
    ) -> Result<()> {
        /// Rows whose antennas are read at a time.
        const ROWS: u64 = 1 << 12;
        let width = if self.level.is_some() { 4 } else { 3 };
        let mut chunks: Vec<(usize, Vec<u8>)> = Vec::new();
        let first = usize::from(place.chunk.is_some());
        let (mut done, mut length) = (place.done, place.chunk.as_ref().map_or(0, Chunk::len));
        let (mut bytes, mut works) = (0, HashMap::<Baseline, Vec<Work>>::new());
        let mut known: Vec<Baseline> = Vec::new();
        let mut row = place.row;
        while row < last && bytes < TOGETHER {
            let inside = ((row - place.row) % ROWS) as usize;
            if inside == 0 {
                known = Sisco::baselines(table, &Rows::Range(row..last.min(row + ROWS)))?;
            }
            let out = wanted.next_if(|(next, _)| *next == row).map(|(_, out)| out);
            let shape = self.shape(row).filter(|shape| shape[0] > 0);
            let Some([channels, polarizations]) = shape else {
                if out.is_some() {
                    return Err(damaged!("row {row} has no value"));
                }
                row += 1;
                continue;
            };
            let mut pieces = Vec::with_capacity(4);
            for _ in self.written(polarizations)? {
                if done >= length {
                    if place.at >= self.source.size() {
                        return Err(damaged!("row {row} has no value"));
                    }
                    let head = self.source.read_range(place.at..place.at + 16)?;
                    let long = |at: usize| u64::from_le_bytes(head[at..][..8].try_into().expect("it has eight bytes"));
                    let (unpacked, packed) = (long(0), long(8));
                    let start = place.at + 16;
                    let end = start.saturating_add(packed);
                    if end > self.source.size() {
                        return Err(damaged!("a chunk of {packed} bytes is longer than its file"));
                    }
                    let unpacked = check(unpacked, packed)?;
                    if unpacked == 0 || unpacked % (width + 1) != 0 {
                        return Err(damaged!("a chunk has {unpacked} bytes"));
                    }
                    chunks.push((unpacked, self.source.read_range(start..end)?));
                    bytes += unpacked;
                    (done, length, place.at) = (0, unpacked / (width + 1), end);
                }
                if length - done < 2 * channels {
                    return Err(damaged!("the numbers of row {row} are cut off"));
                }
                pieces.push(Piece {
                    chunk: first + chunks.len() - 1,
                    start: done,
                });
                done += 2 * channels;
            }
            works.entry(known[inside]).or_default().push(Work {
                row,
                channels,
                pieces,
                out,
            });
            row += 1;
        }
        let unpacked = pool::map_each(chunks, threads, |(length, packed)| {
            let bytes = Arc::new(inflate(&packed, length)?);
            Ok(Chunk { bytes, width })
        })?;
        let chunks: Vec<Chunk> = place.chunk.take().into_iter().chain(unpacked).collect();
        let works = works.into_iter().map(|(baseline, works)| {
            let last = place.baselines.remove(&baseline).unwrap_or_default();
            (baseline, last, works)
        });
        let baselines = pool::map_each(works.collect(), threads, |(baseline, mut last, works)| {
            for work in works {
                self.unpack(&chunks, &mut last, work, section)?;
            }
            Ok((baseline, last))
        })?;
        // Without a level, nothing depends on what was before.
        if self.level.is_some() {
            place.baselines.extend(baselines);
        }
        (place.chunk, place.done, place.row) = (chunks.into_iter().last(), done, row);
        Ok(())
    }

    fn unpack(&self, chunks: &[Chunk], last: &mut Vec<[Last; 2]>, work: Work, section: &Section) -> Result<()> {
        let channels = work.channels;
        last.resize_with(work.pieces.len().max(last.len()), Default::default);
        let mut out = work.out;
        if let Some(out) = out.as_deref_mut() {
            out.fill(0);
        }
        let written = self.written(section.shape[1])?;
        for (&polarization, (piece, last)) in written.iter().zip(work.pieces.iter().zip(last)) {
            // Where its numbers go, which can be two places.
            let places = section.spans[1]
                .places()
                .enumerate()
                .filter(|&(_, wanted)| wanted == polarization || self.mode == Mode::StokesI && wanted == 3);
            let places: Vec<usize> = places.map(|(i, _)| i).collect();
            let chunk = &chunks[piece.chunk];
            for (part, last) in last.iter_mut().enumerate() {
                let start = piece.start + part * channels;
                let plain: Vec<f32>;
                let numbers = match self.level {
                    Some(level) => {
                        if last.times.first().is_some_and(|last| last.len() != channels) {
                            return Err(unsupported!(
                                "row {} has another number of channels than the last one of its antennas",
                                work.row
                            ));
                        }
                        last.next(level, &chunk.packed(start, channels))
                    }
                    None if out.is_none() => continue,
                    None => {
                        plain = chunk.plain(start, channels).collect();
                        &plain
                    }
                };
                let Some(out) = out.as_deref_mut() else { continue };
                let row = section.spans[1].count * 8;
                for &place in &places {
                    let out = out[place * 8 + part * 4..].chunks_mut(row);
                    for (channel, out) in section.spans[0].places().zip(out) {
                        out[..4].copy_from_slice(&numbers[channel].to_ne_bytes());
                    }
                }
            }
        }
        Ok(())
    }
}

impl StorageManager for Sisco {
    fn rows(&self) -> Option<u64> {
        None
    }

    fn shape(&self, _table: &Table, _column: usize, row: u64) -> Result<Option<Vec<usize>>> {
        Ok(self.shape(row).map(Vec::from))
    }

    fn read(&self, table: &Table, column: usize, rows: &Rows, section: &Section, goal: Goal) -> Result<()> {
        match goal.memory() {
            Some(out) => self.read_in_order(table, column, rows, section, out, 1),
            None => Ok(()),
        }
    }

    fn read_in_order(
        &self,
        table: &Table,
        _column: usize,
        rows: &Rows,
        section: &Section,
        out: &mut [u8],
        threads: usize,
    ) -> Result<()> {
        for i in 0..rows.len() {
            let shape = self.shape(rows.get(i));
            let shape = shape.ok_or_else(|| damaged!("row {} has no value", rows.get(i)))?;
            if *section.shape != shape {
                return Err(other_shape(rows.get(i), &shape, &section.shape));
            }
        }
        if out.is_empty() {
            return Ok(());
        }
        let row_bytes = out.len() / rows.len();
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_by_key(|&i| rows.get(i));
        // A row that somebody wants more than once is copied at the end.
        let mut copies = Vec::new();
        order.dedup_by(|&mut i, &mut before| {
            let is_same = rows.get(i) == rows.get(before);
            if is_same {
                copies.push((before, i));
            }
            is_same
        });
        let (first, last) = (rows.get(order[0]), rows.get(order[order.len() - 1]));
        let mut memory: Vec<Option<&mut [u8]>> = out.chunks_mut(row_bytes).map(Some).collect();
        let wanted: Vec<_> = order
            .iter()
            .filter_map(|&i| Some((rows.get(i), memory[i].take()?)))
            .collect();
        let mut wanted = wanted.into_iter().peekable();
        let mut place = self.place(first);
        while place.row <= last {
            self.go_on(table, &mut place, last + 1, section, &mut wanted, threads)?;
        }
        self.keep(place);
        for (from, to) in copies {
            out.copy_within(from * row_bytes..(from + 1) * row_bytes, to * row_bytes);
        }
        Ok(())
    }

    fn strings(&self, _table: &Table, _column: usize, _rows: &Rows) -> Result<Vec<Vec<String>>> {
        Err(unsupported!("SiscoStMan has no strings"))
    }

    fn rows_together(&self, _table: &Table, _column: usize) -> u64 {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_are_the_same_as_their_parts() {
        for number in [
            0.0,
            -0.0,
            1.0,
            -1.5,
            3.4e38,
            1e-38,
            -1e-42,
            f32::INFINITY,
            f32::NAN,
            16_777_217.0,
        ] {
            let same = float(Parts::of(number), number.is_sign_negative());
            assert_eq!(same.to_bits(), number.to_bits(), "{number}");
        }
    }

    #[test]
    fn guesses_of_a_line() {
        let numbers = [5.0, 4.0, 3.0, 2.0].map(Parts::of);
        let guess = |how, last: &[Parts]| {
            let mantissa = guess(how, last, 2);
            float(Parts { mantissa, exponent: 2 }, false)
        };
        for (how, n) in [
            (Guess::Curve, 2),
            (Guess::Curve, 3),
            (Guess::Curve, 4),
            (Guess::Fit, 3),
            (Guess::Fit, 4),
        ] {
            assert_eq!(guess(how, &numbers[..n]), 6.0, "{n} numbers");
        }
        assert_eq!(guess(Guess::Curve, &numbers[..1]), 5.0);
        assert_eq!(guess(Guess::Fit, &numbers[..2]), 4.5);
        // What is no plain number is left out.
        assert_eq!(guess(Guess::Curve, &[Parts::of(f32::NAN), Parts::of(4.0)]), 4.0);
    }
}
