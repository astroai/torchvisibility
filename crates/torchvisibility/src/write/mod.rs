//! New files in all formats, from any observation.

mod fits;
mod joined;
mod ms2;
mod ms4;
mod uvfits;
mod uvh5;

use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::Path;
use std::time::SystemTime;

use bolide_base::{Array, DType, Error, Result};
use casatable::{Dysco, Rows, Span};

use crate::error::{argument, unsupported};
use crate::motion::Motion;
use crate::observation::{Field, Format, Observation, Part, Quantity, Selection};

/// About so many bytes of visibilities are in memory at a time.
const PIECE: usize = 1 << 26;

/// How to write an observation.
#[derive(Clone, Copy, Debug)]
pub struct Writing {
    pub format: Format,
    /// Whether it takes the place of something that is there.
    pub replaces: bool,
    pub threads: usize,
    /// How to round visibilities, and weights, if somebody wants a smaller file.
    pub rounded: Option<[Dysco; 2]>,
}

impl Observation {
    /// Write it into a new file. It gets its name when everything is there.
    ///
    /// It has what [`Observation`] and [`Part`] tell. What some formats have besides, such as pointings and the weather,
    /// stays behind.
    pub fn write(&self, path: impl AsRef<Path>, how: Writing) -> Result<()> {
        if self.parts.is_empty() {
            return Err(argument!("an observation without any part is no file"));
        }
        if self.fields.get()?.is_empty() {
            return Err(argument!(
                "the observation has no field, and every file says where the phases are zero"
            ));
        }
        let path = path.as_ref();
        if how.rounded.is_some() && how.format != Format::MeasurementSet2 {
            return Err(unsupported!(
                "only a Measurement Set v2 can have its visibilities in Dysco, and this is to be {}",
                how.format.name()
            ));
        }
        match how.format {
            Format::MeasurementSet2 => ms2::write(self, path, how),
            Format::MeasurementSet4 => ms4::write(self, path, how),
            Format::Uvfits => {
                check_target(path, how.replaces, crate::uvfits::START)?;
                uvfits::write(self, path, how)
            }
            Format::Uvh5 => {
                check_target(path, how.replaces, crate::uvh5::START)?;
                uvh5::write(self, path, how)
            }
        }
    }
}

/// A new file only takes the place of one that begins as it does.
fn check_target(path: &Path, replaces: bool, start: &[u8]) -> Result<()> {
    if fs::symlink_metadata(path).is_err() {
        return Ok(());
    }
    if !replaces {
        return Err(Error::File(format!("{}: there is something already", path.display())));
    }
    let mut found = vec![0; start.len()];
    let read = fs::File::open(path).and_then(|mut file| file.read_exact(&mut found));
    if read.is_err() || found != start {
        return Err(argument!(
            "{}: this is something else than what is to be written, and stays as it is",
            path.display()
        ));
    }
    Ok(())
}

/// The numbers of the rows of a part, without those that are only there to fill a grid.
#[derive(Default)]
struct Small {
    /// Where the others are in the part.
    rows: Vec<u64>,
    time: Vec<f64>,
    /// Seconds.
    integration_time: Vec<f64>,
    antennas: [Vec<i32>; 2],
    /// As the observation counts them.
    field: Vec<i32>,
    /// All of it is the first one, if nobody says anything else.
    scan: Vec<i32>,
    uvw: Vec<f64>,
}

impl Small {
    fn read(part: &Part, fields: &[Field], threads: usize) -> Result<Small> {
        let quantities = [
            (Quantity::Time, DType::Float64),
            (Quantity::Uvw, DType::Float64),
            (Quantity::Antenna1, DType::Int32),
            (Quantity::Antenna2, DType::Int32),
            (Quantity::IntegrationTime, DType::Float64),
            (Quantity::Field, DType::Int32),
            (Quantity::Scan, DType::Int32),
        ];
        let is_there = |quantity: Quantity| part.has(quantity, 0);
        let is_single_dish = part.has(Quantity::Vis, 0) && is_real(part.dtype(Quantity::Vis, 0))?;
        for (quantity, _) in quantities {
            let is_known = match quantity {
                Quantity::Scan => true,
                // A single dish has no baselines.
                Quantity::Uvw => is_single_dish || is_there(quantity),
                Quantity::Field => is_there(quantity) || fields.len() == 1,
                _ => is_there(quantity),
            };
            if !is_known {
                return Err(argument!(
                    "a part has no {quantity}, which every new file has. `replace` gives it one"
                ));
            }
        }
        let selection = whole(part, Rows::Range(0..part.rows), 0);
        let mut arrays = Vec::new();
        for (quantity, dtype) in quantities {
            if part.has(quantity, 0) {
                arrays.push((quantity, Array::new(dtype, &part.shape(quantity, &selection))?));
            }
        }
        let outputs = arrays.iter_mut().map(|(quantity, array)| {
            let dtype = array.dtype();
            (*quantity, dtype, array.bytes_mut())
        });
        part.read(&selection, outputs.collect(), threads)?;
        let find = |wanted| {
            arrays
                .iter()
                .find(|(quantity, _)| *quantity == wanted)
                .map(|(_, array)| array)
        };
        let floats = |wanted| find(wanted).map_or(Vec::new(), |array| array.numbers::<f64>().to_vec());
        let whole = |wanted| find(wanted).map_or(Vec::new(), |array| array.numbers::<i32>().to_vec());
        let mut integration_time = floats(Quantity::IntegrationTime);
        let count = part.rows as usize;
        if count > 0 && integration_time.len() > count {
            // Some files have one for each channel and polarization, and others have room for a single one: the longest.
            let rows = integration_time.chunks(integration_time.len() / count);
            integration_time = rows.map(|row| row.iter().copied().fold(f64::NAN, f64::max)).collect();
        }
        let mut small = Small {
            rows: Vec::new(),
            time: floats(Quantity::Time),
            integration_time,
            antennas: [whole(Quantity::Antenna1), whole(Quantity::Antenna2)],
            field: whole(Quantity::Field),
            scan: whole(Quantity::Scan),
            uvw: floats(Quantity::Uvw),
        };
        small.field.resize(count, 0);
        small.scan.resize(count, 1);
        small.uvw.resize(3 * count, 0.0);
        if let Some(number) = small
            .field
            .iter()
            .find(|&&number| number < 0 || number as usize >= fields.len())
        {
            return Err(argument!(
                "a row has the field {number}, and there are {}",
                fields.len()
            ));
        }
        let is_there = |row: usize| !small.uvw[3 * row].is_nan() && !small.integration_time[row].is_nan();
        small.rows = (0..count).filter(|&row| is_there(row)).map(|row| row as u64).collect();
        if small.rows.len() < count {
            let rows = std::mem::take(&mut small.rows);
            small.keep(&rows);
            small.rows = rows;
        }
        Ok(small)
    }

    /// Only these, in this order.
    fn keep(&mut self, rows: &[u64]) {
        self.time = some(&self.time, 1, rows);
        self.integration_time = some(&self.integration_time, 1, rows);
        self.antennas = self.antennas.each_ref().map(|all| some(all, 1, rows));
        self.field = some(&self.field, 1, rows);
        self.scan = some(&self.scan, 1, rows);
        self.uvw = some(&self.uvw, 3, rows);
    }

    /// One more at the end, which is a row of others.
    fn push(&mut self, others: &Small, row: usize) {
        self.time.push(others.time[row]);
        self.integration_time.push(others.integration_time[row]);
        for (all, others) in self.antennas.iter_mut().zip(&others.antennas) {
            all.push(others[row]);
        }
        self.field.push(others.field[row]);
        self.scan.push(others.scan[row]);
        self.uvw.extend_from_slice(&others.uvw[3 * row..][..3]);
    }

    fn len(&self) -> usize {
        self.time.len()
    }
}

/// These rows of something that has `width` numbers for each.
fn some<T: Copy>(all: &[T], width: usize, rows: &[u64]) -> Vec<T> {
    let row = |&row: &u64| &all[row as usize * width..][..width];
    rows.iter().flat_map(row).copied().collect()
}

/// All channels and polarizations of these rows.
fn whole<'a>(part: &Part, rows: Rows<'a>, data: usize) -> Selection<'a> {
    Selection {
        rows,
        channels: Span::first(part.channels()),
        polarizations: Span::first(part.polarizations.len()),
        data,
    }
}

/// Rows in the shortest form.
fn rows(numbers: &[u64]) -> Rows<'_> {
    match numbers {
        [first, .., last] if last - first == numbers.len() as u64 - 1 && numbers.is_sorted() => {
            Rows::Range(*first..last + 1)
        }
        _ => Rows::List(numbers.into()),
    }
}

/// So many rows of a part are in memory at the same time.
fn rows_at_once(part: &Part) -> usize {
    (PIECE / (part.channels() * part.polarizations.len() * 8).max(1)).max(1)
}

/// What belongs to every visibility, for some rows of a part. A file without flags has none that are set, and one without
/// weights has the same for all. Weights have 32 or 64 bits.
struct Piece {
    vis: Array,
    flags: Array,
    weights: Array,
}

impl Piece {
    fn read(part: &Part, numbers: &[u64], data: usize, [vis, weights]: [DType; 2], threads: usize) -> Result<Piece> {
        let selection = whole(part, rows(numbers), data);
        let shape = part.shape(Quantity::Vis, &selection);
        let mut piece = Piece {
            vis: Array::new(vis, &shape)?,
            flags: Array::new(DType::Bool, &shape)?,
            weights: Array::new(weights, &shape)?,
        };
        let mut outputs = vec![(Quantity::Vis, vis, piece.vis.bytes_mut())];
        if part.has(Quantity::Flags, data) {
            outputs.push((Quantity::Flags, DType::Bool, piece.flags.bytes_mut()));
        } else {
            piece.flags.bytes_mut().fill(0);
        }
        if part.has(Quantity::Weights, data) {
            outputs.push((Quantity::Weights, weights, piece.weights.bytes_mut()));
        } else {
            let bytes = piece.weights.bytes_mut();
            match weights {
                DType::Float64 => bytes.as_chunks_mut().0.fill(1f64.to_ne_bytes()),
                _ => bytes.as_chunks_mut().0.fill(1f32.to_ne_bytes()),
            }
        }
        part.read(&selection, outputs, threads)?;
        Ok(piece)
    }

    /// Visibilities that are flagged can be so strong that others beside them are lost when they are rounded together. So
    /// they are not a number from here on.
    fn forget_flagged(&mut self) {
        let size = self.vis.dtype().size();
        let flags = self.flags.bytes().to_vec();
        for (values, flag) in self.vis.bytes_mut().chunks_mut(size).zip(flags) {
            if flag != 0 {
                values.as_chunks_mut().0.fill(f32::NAN.to_ne_bytes());
            }
        }
    }
}

/// Fields that stay where they are, for formats that have no others. Something that moves becomes one for each direction.
struct Still {
    /// The number of the field in the observation, and which one it is.
    fields: Vec<(i32, Field)>,
    /// By the number of a field and the bits of a time, if it moves.
    places: HashMap<(i32, u64), i32>,
    /// By the number of a field and the bits of a direction, because it can be at the same place for some time.
    same: HashMap<(i32, [u64; 2]), i32>,
    /// Whether a field that moves in a straight line stays one.
    keeps_rates: bool,
}

impl Still {
    fn new(keeps_rates: bool) -> Still {
        Still {
            fields: Vec::new(),
            places: HashMap::new(),
            same: HashMap::new(),
            keeps_rates,
        }
    }

    /// The number of the field of a row at a time.
    fn place(&mut self, all: &[Field], number: i32, time: f64) -> Result<i32> {
        let field = &all[number as usize];
        let moves = match &field.motion {
            None => false,
            Some(Motion::Rates { .. }) => !self.keeps_rates,
            Some(_) => true,
        };
        let key = (number, if moves { time.to_bits() } else { 0 });
        if let Some(&place) = self.places.get(&key) {
            return Ok(place);
        }
        let field = match moves {
            false => field.clone(),
            true => Field::new(field.name.clone(), field.direction_at(time)?, field.frame.clone()),
        };
        let place = *self
            .same
            .entry((number, field.direction.map(f64::to_bits)))
            .or_insert_with(|| {
                self.fields.push((number, field));
                self.fields.len() as i32 - 1
            });
        self.places.insert(key, place);
        Ok(place)
    }
}

/// The middle of all antennas with a known place, which is where the telescope is for those who ask. It is NaN if there are
/// none.
fn middle(positions: &[[f64; 3]]) -> [f64; 3] {
    let known = || {
        positions
            .iter()
            .filter(|position| position.iter().all(|x| x.is_finite()))
    };
    let count = known().count() as f64;
    std::array::from_fn(|axis| known().map(|position| position[axis]).sum::<f64>() / count)
}

/// Both receptors of each antenna, as its polarizations say.
fn receptor_types(observation: &Observation) -> Vec<[char; 2]> {
    let count = observation.antennas.names.len();
    let mut known = vec![None; count];
    for part in &observation.parts {
        let mut set = |antenna: usize, letters: [char; 2]| {
            if let Some(known @ None) = known.get_mut(antenna) {
                *known = Some(letters);
            }
        };
        if part.mixed_polarizations.is_empty()
            && let Some(own) = letters(&part.polarizations, 0)
        {
            (0..count).for_each(|antenna| set(antenna, own));
        }
        for (pair, names) in &part.mixed_polarizations {
            for (i, &antenna) in pair.iter().enumerate() {
                if let (Some(own), Ok(antenna)) = (letters(names, i), usize::try_from(antenna)) {
                    set(antenna, own);
                }
            }
        }
    }
    // Stokes parameters do not say it, and whoever uses them does not need it.
    known.into_iter().map(|own| own.unwrap_or(['X', 'Y'])).collect()
}

/// Both receptors of the first or second antenna, by the letters that begin or end the names.
fn letters(names: &[String], antenna: usize) -> Option<[char; 2]> {
    let mut found = None;
    for name in names {
        receptors(name)?;
        found = Some(match name.as_bytes()[antenna] {
            b'R' | b'L' => ['R', 'L'],
            b'X' | b'Y' => ['X', 'Y'],
            _ => return None,
        });
    }
    found
}

/// The codes that casacore and FITS have for polarizations begin with these letters for the two receptors.
fn receptors(name: &str) -> Option<[usize; 2]> {
    let place = |letter: u8| match letter {
        b'R' | b'X' | b'P' => Some(0),
        b'L' | b'Y' | b'Q' => Some(1),
        _ => None,
    };
    match name.as_bytes() {
        [first, second] => Some([place(*first)?, place(*second)?]),
        _ => None,
    }
}

/// The year, the month and the day of a Modified Julian Date.
fn date(day: i64) -> [i64; 3] {
    // Years that begin in March have their longest month at the end. 400 of them always have as many days.
    let days = day + 678_881;
    let (era, day) = (days.div_euclid(146_097), days.rem_euclid(146_097));
    let year = (day - day / 1460 + day / 36524 - day / 146_096) / 365;
    let day = day - (365 * year + year / 4 - year / 100);
    let month = (5 * day + 2) / 153;
    let year = year + era * 400 + i64::from(month >= 10);
    [year, (month + 2) % 12 + 1, day - (153 * month + 2) / 5 + 1]
}

/// This moment, as in the standard ISO 8601.
fn now() -> String {
    let since = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default();
    let (seconds, millis) = (since.as_secs(), since.subsec_millis());
    let [year, month, day] = date((seconds / 86400) as i64 + 40587);
    let [hour, minute, second] = [seconds / 3600 % 24, seconds / 60 % 60, seconds % 60];
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}")
}

/// Visibilities are complex, or real for a single dish.
fn is_real(dtype: DType) -> Result<bool> {
    match dtype {
        DType::Float16 | DType::Float32 | DType::Float64 => Ok(true),
        DType::Complex64 | DType::Complex128 => Ok(false),
        _ => Err(unsupported!("visibilities of the type {}", dtype.name())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn days_have_their_dates() {
        let known = [
            (0, [1858, 11, 17]),
            (40587, [1970, 1, 1]),
            (51603, [2000, 2, 29]),
            (51604, [2000, 3, 1]),
            (60309, [2023, 12, 31]),
            (88127, [2100, 2, 28]),
            (88128, [2100, 3, 1]),
            (-1, [1858, 11, 16]),
        ];
        for (day, wanted) in known {
            assert_eq!(date(day), wanted, "{day}");
        }
    }
}
