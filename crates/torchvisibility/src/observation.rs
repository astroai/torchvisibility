//! What all formats have in common.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bolide_base::lock::Once;
use bolide_base::{Array, DType, File, Result, Source, steady};
use bolide_far::Store;
use casatable::{Rows, Span};
use torchzarr::Group;

use crate::convert::convert;
use crate::error::{argument, damaged, unsupported};
use crate::motion::Motion;
use crate::{ms2, ms4, uvfits, uvh5};

/// How to open an observation.
#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    /// Also open a file in UVH5 that another program has open to write, or that it has never closed. What this program
    /// has not written yet is missing in it. The other formats say nothing about this.
    pub while_written: bool,
    /// Open it to change it with [`Part::write`] as well.
    pub to_change: bool,
}

/// A file with visibilities, or a folder of files.
pub struct Observation {
    pub path: PathBuf,
    /// Such as `Measurement Set v2`.
    pub format: &'static str,
    pub telescope: String,
    pub antennas: Antennas,
    /// The directions in the sky that the telescope looked at. A survey has many thousands.
    pub fields: Arc<Later<Vec<Field>>>,
    /// If scans have names that are no numbers, all of these, in the order in which the scans are counted.
    pub scan_names: Vec<String>,
    /// How the clock runs that all times are from, such as `UTC` or `TAI`.
    pub time_scale: String,
    pub parts: Vec<Arc<Part>>,
}

/// Something that some formats read from a file only when it is needed. Then it stays.
pub struct Later<T> {
    known: Once<T>,
    read: Option<Box<dyn Fn() -> Result<T> + Send + Sync>>,
}

impl<T> Later<T> {
    pub(crate) fn new(read: impl Fn() -> Result<T> + Send + Sync + 'static) -> Later<T> {
        Later {
            known: Once::new(),
            read: Some(Box::new(read)),
        }
    }

    pub fn get(&self) -> Result<&T> {
        if let (None, Some(read)) = (self.known.get(), &self.read) {
            let value = read()?;
            return Ok(self.known.get_or_init(|| value));
        }
        Ok(self
            .known
            .get()
            .expect("without a way to read it, it is there from the start"))
    }
}

impl<T> From<T> for Later<T> {
    fn from(value: T) -> Later<T> {
        Later {
            known: Once::from(value),
            read: None,
        }
    }
}

impl<T: Default> Default for Later<T> {
    fn default() -> Later<T> {
        T::default().into()
    }
}

/// The antennas in the order in which `antenna1` and `antenna2` count them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Antennas {
    pub names: Vec<String>,
    /// Metres from the centre of the Earth, for every antenna: x, y and z.
    pub positions: Vec<f64>,
    /// Metres. Not every file has them.
    pub diameters: Vec<f64>,
    /// How they stand and turn, by the names of casacore, such as `ALT-AZ` or `EQUATORIAL`. Each of them is empty if the
    /// file does not say, and there are none if it says nothing about any of them.
    pub mounts: Vec<String>,
}

/// Nothing at all if nobody knows how any of the antennas stands.
pub(crate) fn mounts(names: impl IntoIterator<Item = impl AsRef<str>>) -> Vec<String> {
    let known = |name: String| if name == "OTHER" { String::new() } else { name };
    let names = names.into_iter().map(|name| known(name.as_ref().trim().to_uppercase()));
    let names: Vec<_> = names.collect();
    match names.iter().all(String::is_empty) {
        true => Vec::new(),
        false => names,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub name: String,
    /// Two angles in radians: where the phases are zero. For something that moves, that is where it was at first, or NaN
    /// if the file does not say.
    pub direction: [f64; 2],
    /// What the angles are, such as `ICRS` or `J2000`. Empty if the file does not say.
    pub frame: String,
    pub(crate) motion: Option<Motion>,
}

impl Field {
    /// The direction at a time, in seconds since the Modified Julian Date 0 on the clock of the observation.
    pub fn direction_at(&self, time: f64) -> Result<[f64; 2]> {
        match &self.motion {
            None => Ok(self.direction),
            Some(motion) => {
                let direction = motion.at(self.direction, time);
                direction.map_err(|error| error.at(format!("the field {}", self.name)))
            }
        }
    }
}

/// The name that casacore has for a frame. Others call J2000 the frame FK5 at the epoch 2000.
pub(crate) fn frame(name: &str, epoch: Option<f64>) -> String {
    match (name.to_uppercase().as_str(), epoch) {
        ("FK5", None | Some(2000.0)) => "J2000".to_owned(),
        ("FK4", None | Some(1950.0)) => "B1950".to_owned(),
        (name @ ("FK4" | "FK5"), Some(epoch)) => format!("{name} at {epoch}"),
        ("ALTAZ", _) => "AZEL".to_owned(),
        (name, _) => name.to_owned(),
    }
}

/// The name that casacore has for a frame of frequencies. FITS and Astropy have others.
pub(crate) fn frequency_frame(name: &str) -> String {
    let name = name.to_uppercase();
    let same = match name.as_str() {
        "TOPOCENT" => "TOPO",
        "GEOCENTR" | "GCRS" => "GEO",
        "BARYCENT" => "BARY",
        "GALACTOC" => "GALACTO",
        "LOCALGRP" => "LGROUP",
        "CMBDIPOL" => "CMB",
        "SOURCE" => "REST",
        "UNDEFINED" => "",
        name => name,
    };
    same.to_owned()
}

/// Rows with the same frequencies and polarizations. Every row is one pair of antennas at one time.
pub struct Part {
    /// Where the file has it. In a Measurement Set v4 that is the group of this part, which also has what lies beside the
    /// visibilities, such as pointings and the weather. In all other formats it is the file.
    pub path: PathBuf,
    /// Hertz, for every channel.
    pub frequencies: Vec<f64>,
    pub channel_widths: Vec<f64>,
    /// For whom these are right, by the names of casacore, such as `TOPO` or `LSRK`: somebody at the telescope, or
    /// somebody who moves with the stars around us. Empty if the file does not say.
    pub frequency_frame: String,
    /// Such as `XX` or `RL`.
    pub polarizations: Vec<String>,
    /// The true names for each pair of antennas, if those have different ones. Then `polarizations` has `PP`, `PQ`, `QP`
    /// and `QQ`.
    pub mixed_polarizations: Vec<([i32; 2], Vec<String>)>,
    /// Which visibilities there are, such as `DATA` and `CORRECTED_DATA`. One gets the first without asking for others.
    pub data: Vec<String>,
    pub rows: u64,
    /// Those of the observation.
    pub(crate) fields: Arc<Later<Vec<Field>>>,
    pub(crate) reader: Arc<dyn Reader>,
}

/// What can be read of every row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Quantity {
    /// Visibilities: rows, channels, polarizations.
    Vis,
    /// Where a visibility should not be used, in the same shape.
    Flags,
    /// How much a visibility counts, in the same shape.
    Weights,
    /// Metres between the two antennas, as the source sees them: rows, 3.
    Uvw,
    /// Seconds since the Modified Julian Date 0, in the middle of the measurement.
    Time,
    /// Seconds. Some files of Measurement Sets v4 have them in the shape of the visibilities.
    IntegrationTime,
    Antenna1,
    Antenna2,
    /// The place in [`Observation::fields`].
    Field,
    Scan,
    /// Two angles in radians: where the phases are zero at this time, also for something that moves: rows, 2.
    Direction,
}

impl Quantity {
    pub const ALL: [Quantity; 11] = [
        Quantity::Vis,
        Quantity::Flags,
        Quantity::Weights,
        Quantity::Uvw,
        Quantity::Time,
        Quantity::IntegrationTime,
        Quantity::Antenna1,
        Quantity::Antenna2,
        Quantity::Field,
        Quantity::Scan,
        Quantity::Direction,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Quantity::Vis => "vis",
            Quantity::Flags => "flags",
            Quantity::Weights => "weights",
            Quantity::Uvw => "uvw",
            Quantity::Time => "time",
            Quantity::IntegrationTime => "integration_time",
            Quantity::Antenna1 => "antenna1",
            Quantity::Antenna2 => "antenna2",
            Quantity::Field => "field",
            Quantity::Scan => "scan",
            Quantity::Direction => "direction",
        }
    }

    /// Whether there is one for each channel and polarization.
    pub(crate) fn is_spectral(self) -> bool {
        matches!(self, Quantity::Vis | Quantity::Flags | Quantity::Weights)
    }
}

impl fmt::Display for Quantity {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Which part of a [`Part`] to read.
#[derive(Clone, Debug)]
pub struct Selection<'a> {
    pub rows: Rows<'a>,
    pub channels: Span,
    pub polarizations: Span,
    /// Which visibilities, by their place in [`Part::data`]. In some formats each has its own flags, weights and uvw.
    pub data: usize,
}

/// How a format reads the rows of a part.
pub(crate) trait Reader: Send + Sync {
    /// Whether the file has this for these visibilities. Some have no weights, for example.
    fn has(&self, quantity: Quantity, data: usize) -> bool;

    /// Whether this file has one for each channel and polarization.
    fn is_spectral(&self, quantity: Quantity) -> bool {
        quantity.is_spectral()
    }

    /// Whether the weights can be others for each channel.
    fn has_channel_weights(&self) -> bool {
        true
    }

    /// Whether two of the visibilities have the same of this.
    fn shares(&self, _quantity: Quantity, _data: usize, _other: usize) -> bool {
        true
    }

    /// The type in which the file has this, or the closest one that tensors have.
    fn dtype(&self, quantity: Quantity, data: usize) -> DType;

    /// Fill each of these with the selected numbers, in the type that `dtype` says. Everything is asked at once,
    /// because in some formats visibilities, flags and weights are in the same place.
    fn read(&self, selection: &Selection, outputs: Vec<(Quantity, &mut [u8])>, threads: usize) -> Result<()>;

    /// Put these numbers in the place of the selected ones. They have the types that `dtype` says.
    fn write(&self, _selection: &Selection, _inputs: Vec<(Quantity, &[u8])>, _threads: usize) -> Result<()> {
        Err(unsupported!(
            "files of this format do not change. `Observation::write` makes new ones"
        ))
    }
}

/// What a try of [`steady`](bolide_base::steady) returns that has filled these.
pub(crate) fn filled(outputs: &[(Quantity, &mut [u8])]) -> Option<Vec<u64>> {
    outputs.iter().map(|(_, out)| steady::filled(out)).collect()
}

impl Observation {
    /// Open a file or folder in any format that this library knows.
    pub fn open(path: impl AsRef<Path>) -> Result<Observation> {
        Self::open_with(path, Options::default())
    }

    pub fn open_with(path: impl AsRef<Path>, options: Options) -> Result<Observation> {
        let path = path.as_ref();
        if path.join("table.dat").exists() {
            return ms2::open(path);
        }
        if Group::is_at(path) {
            return ms4::open(&Group::open(path)?);
        }
        let mut start = [0; 80];
        if !path.is_dir() {
            let file = File::open(path)?;
            let n = file.size().min(80) as usize;
            file.read_at(&mut start[..n], 0)?;
        }
        if start.starts_with(uvfits::START) {
            return uvfits::open(path);
        }
        if start.starts_with(uvh5::START) {
            return uvh5::open(path, options);
        }
        Err(unknown(path))
    }

    /// Open what is not on a disk of this machine. It has to stay as it is for as long as it is open. `name` says where
    /// it is.
    pub fn open_from(store: Arc<dyn Store>, name: impl Into<PathBuf>, options: Options) -> Result<Observation> {
        let name = name.into();
        // Every question takes a while, so begin with what the name says.
        let likely = Format::of_name(&name);
        let others = [
            Format::MeasurementSet4,
            Format::MeasurementSet2,
            Format::Uvh5,
            Format::Uvfits,
        ];
        let mut problem = None;
        for format in likely
            .into_iter()
            .chain(others.into_iter().filter(|&other| Some(other) != likely))
        {
            let found = match format {
                Format::MeasurementSet2 => ms2::open_from(store.clone(), &name)?,
                Format::Uvh5 => uvh5::open_from(store.clone(), &name, options)?,
                Format::Uvfits => uvfits::open_from(store.clone(), &name)?,
                Format::MeasurementSet4 => match Group::find_from(store.clone(), &name) {
                    Ok(group) => group.map(|group| ms4::open(&group)).transpose()?,
                    // Some servers say that nobody may read what is not there, so this can still be one file.
                    Err(error) => {
                        problem = Some(error);
                        None
                    }
                },
            };
            if let Some(observation) = found {
                return Ok(observation);
            }
        }
        Err(problem.unwrap_or_else(|| unknown(&name)))
    }
}

/// What an observation can be on a disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// The tables of casacore and CASA.
    MeasurementSet2,
    /// A folder of Zarr, as XRADIO has it.
    MeasurementSet4,
    Uvfits,
    Uvh5,
}

impl Format {
    pub const ALL: [Format; 4] = [
        Format::MeasurementSet2,
        Format::MeasurementSet4,
        Format::Uvfits,
        Format::Uvh5,
    ];

    /// What [`Observation::format`] says.
    pub fn name(self) -> &'static str {
        match self {
            Format::MeasurementSet2 => "Measurement Set v2",
            Format::MeasurementSet4 => "Measurement Set v4",
            Format::Uvfits => "UVFITS",
            Format::Uvh5 => "UVH5",
        }
    }

    /// What a name most likely is.
    pub fn of_name(name: &Path) -> Option<Format> {
        // A signature can be behind the address of something on a server.
        let ending = name.extension()?.to_str()?.split('?').next()?;
        match ending.to_lowercase().as_str() {
            "ms" => Some(Format::MeasurementSet2),
            "zarr" | "ps" => Some(Format::MeasurementSet4),
            "uvfits" | "uvf" | "fits" => Some(Format::Uvfits),
            "uvh5" | "h5" | "hdf5" => Some(Format::Uvh5),
            _ => None,
        }
    }
}

fn unknown(path: &Path) -> bolide_base::Error {
    unsupported!(
        "{}: this is no format of visibilities that we know, or not one that we read from there",
        path.display()
    )
}

impl Part {
    pub fn channels(&self) -> usize {
        self.frequencies.len()
    }

    /// Whether there is this for the visibilities with the place `data` in [`Part::data`].
    pub fn has(&self, quantity: Quantity, data: usize) -> bool {
        // Some files have everything but visibilities.
        let is_there = data < self.data.len() || data == 0 && quantity != Quantity::Vis;
        is_there
            && match quantity {
                Quantity::Direction => self.reader.has(Quantity::Field, data),
                _ => self.reader.has(quantity, data),
            }
    }

    /// Whether two of the visibilities have the same flags, for example.
    pub(crate) fn shares(&self, quantity: Quantity, data: usize, other: usize) -> bool {
        data == other || self.reader.shares(quantity, data, other)
    }

    /// Whether the weights can be others for each channel.
    pub(crate) fn has_channel_weights(&self) -> bool {
        self.has(Quantity::Weights, 0) && self.reader.has_channel_weights()
    }

    /// The type in which this is read, if nobody asks for another one.
    pub fn dtype(&self, quantity: Quantity, data: usize) -> DType {
        match quantity {
            Quantity::Direction => DType::Float64,
            _ => self.reader.dtype(quantity, data),
        }
    }

    /// The shape of what a selection reads.
    pub fn shape(&self, quantity: Quantity, selection: &Selection) -> Vec<usize> {
        let mut shape = vec![selection.rows.len()];
        if self.reader.is_spectral(quantity) {
            shape.extend([selection.channels.count, selection.polarizations.count]);
        } else if quantity == Quantity::Uvw {
            shape.push(3);
        } else if quantity == Quantity::Direction {
            shape.push(2);
        }
        shape
    }

    /// The direction of each of these fields at its time.
    fn directions(&self, fields: &[i32], times: &[f64], out: &mut [u8]) -> Result<()> {
        let (all, mut last) = (self.fields.get()?, None);
        for ((&number, &time), out) in fields.iter().zip(times).zip(out.as_chunks_mut::<16>().0) {
            // Rows with the same time mostly follow each other.
            let key = (number, time.to_bits());
            let [first, second] = match last {
                Some((other, direction)) if other == key => direction,
                _ => {
                    let field = usize::try_from(number).ok().and_then(|i| all.get(i));
                    let field = field.ok_or_else(|| damaged!("there is no field {number}"))?;
                    field.direction_at(time)?
                }
            };
            last = Some((key, [first, second]));
            let (longitude, latitude) = out.split_at_mut(8);
            longitude.copy_from_slice(&first.to_ne_bytes());
            latitude.copy_from_slice(&second.to_ne_bytes());
        }
        Ok(())
    }

    /// Whether everything that is selected is there.
    pub(crate) fn check(&self, selection: &Selection) -> Result<()> {
        selection.rows.check(self.rows)?;
        let axes = [
            ("channel", &selection.channels, self.channels()),
            ("polarization", &selection.polarizations, self.polarizations.len()),
        ];
        for (name, span, length) in axes {
            let last = span
                .count
                .saturating_sub(1)
                .saturating_mul(span.step)
                .saturating_add(span.start);
            if span.step == 0 || span.count > 0 && last >= length {
                return Err(argument!("{span:?} is not inside of the {length} {name}s"));
            }
        }
        Ok(())
    }

    /// Put numbers in the place of those in the file, each with the shape that [`Part::shape`] says, in the types of
    /// [`Part::dtype`]. The file has to be open with [`Options::to_change`].
    pub fn write(&self, selection: &Selection, inputs: Vec<(Quantity, &[u8])>, threads: usize) -> Result<()> {
        self.check(selection)?;
        for (i, &(quantity, bytes)) in inputs.iter().enumerate() {
            if quantity == Quantity::Direction || !self.has(quantity, selection.data) {
                return Err(argument!("there is no {quantity} for this part that could change"));
            }
            if inputs[..i].iter().any(|&(other, _)| other == quantity) {
                return Err(argument!("{quantity} is there twice"));
            }
            let (dtype, shape) = (self.dtype(quantity, selection.data), self.shape(quantity, selection));
            let wanted = bolide_base::array::bytes_for(dtype, &shape)?;
            if bytes.len() != wanted {
                let found = bytes.len();
                return Err(argument!("{quantity} needs {wanted} bytes, and there are {found}"));
            }
        }
        if selection.rows.is_empty() || selection.channels.count == 0 || selection.polarizations.count == 0 {
            return Ok(());
        }
        self.reader.write(selection, inputs, threads)
    }

    /// Read everything into tensors, each with the shape that [`Part::shape`] says. Their type can be another one than
    /// that of the file.
    pub fn read(
        &self,
        selection: &Selection,
        outputs: Vec<(Quantity, DType, &mut [u8])>,
        threads: usize,
    ) -> Result<()> {
        self.check(selection)?;
        let mut direct = Vec::new();
        let mut converted = Vec::new();
        for (quantity, dtype, out) in outputs {
            if !self.has(quantity, selection.data) {
                return Err(argument!("the file has no {quantity} for this part"));
            }
            let (native, shape) = (self.dtype(quantity, selection.data), self.shape(quantity, selection));
            let wanted = bolide_base::array::bytes_for(dtype, &shape)?;
            if out.len() != wanted {
                return Err(argument!(
                    "{quantity} needs {wanted} bytes, and there are {}",
                    out.len()
                ));
            }
            if dtype == native {
                direct.push((quantity, out));
            } else {
                converted.push((quantity, Array::new(native, &shape)?, dtype, out));
            }
        }
        for (quantity, array, ..) in &mut converted {
            direct.push((*quantity, array.bytes_mut()));
        }
        // No format has the directions in its rows, but all of them have what tells which one it is.
        let (directions, mut direct): (Vec<_>, Vec<_>) = direct
            .into_iter()
            .partition(|(quantity, _)| *quantity == Quantity::Direction);
        let count = if directions.is_empty() { 0 } else { selection.rows.len() };
        let mut time = Array::new(DType::Float64, &[count])?;
        let mut field = Array::new(DType::Int32, &[count])?;
        if count > 0 {
            direct.push((Quantity::Time, time.bytes_mut()));
            direct.push((Quantity::Field, field.bytes_mut()));
        }
        if !selection.rows.is_empty() {
            self.reader.read(selection, direct, threads)?;
        }
        for (_, out) in directions {
            self.directions(field.numbers(), time.numbers(), out)?;
        }
        for (_, array, dtype, out) in converted {
            convert(array.bytes(), array.dtype(), out, dtype, threads)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows of a file in memory: every time is the number of its row, all fields are 1, and nothing else is there.
    struct Rowwise;

    impl Reader for Rowwise {
        fn has(&self, quantity: Quantity, _data: usize) -> bool {
            matches!(quantity, Quantity::Vis | Quantity::Time | Quantity::Field)
        }

        fn dtype(&self, quantity: Quantity, _data: usize) -> DType {
            match quantity {
                Quantity::Vis => DType::Complex64,
                Quantity::Time => DType::Float64,
                _ => DType::Int32,
            }
        }

        fn read(&self, selection: &Selection, outputs: Vec<(Quantity, &mut [u8])>, _threads: usize) -> Result<()> {
            for (quantity, out) in outputs {
                let size = out.len() / selection.rows.len();
                for (i, out) in out.chunks_mut(size).enumerate() {
                    match quantity {
                        Quantity::Time => out.copy_from_slice(&(selection.rows.get(i) as f64).to_ne_bytes()),
                        Quantity::Field => out.copy_from_slice(&1i32.to_ne_bytes()),
                        _ => out.fill(0),
                    }
                }
            }
            Ok(())
        }
    }

    fn part() -> Part {
        let field = |direction| Field::new("A".to_owned(), direction, "ICRS".to_owned());
        Part {
            path: PathBuf::new(),
            frequencies: vec![1e9, 2e9, 3e9],
            channel_widths: vec![1e9; 3],
            frequency_frame: String::new(),
            polarizations: vec!["XX".to_owned(), "YY".to_owned()],
            mixed_polarizations: vec![],
            data: vec!["DATA".to_owned()],
            rows: 10,
            fields: Arc::new(vec![field([1.0, 2.0]), field([3.0, 4.0])].into()),
            reader: Arc::new(Rowwise),
        }
    }

    fn all(count: usize) -> Span {
        Span {
            start: 0,
            count,
            step: 1,
        }
    }

    fn some(channels: Span) -> Selection<'static> {
        Selection {
            rows: Rows::Range(2..5),
            channels,
            polarizations: all(2),
            data: 0,
        }
    }

    #[test]
    fn what_no_file_has_is_an_error_and_not_a_number() {
        let (part, whole) = (part(), some(all(3)));
        let read = |selection: &Selection, quantity, dtype, bytes: usize| {
            let mut out = vec![0; bytes];
            part.read(selection, vec![(quantity, dtype, &mut out)], 1).map(|()| out)
        };
        assert_eq!(part.shape(Quantity::Vis, &whole), [3, 3, 2]);
        assert!(read(&whole, Quantity::Vis, DType::Complex64, 3 * 3 * 2 * 8).is_ok());
        // Another size, something that is not there, and other visibilities than there are.
        assert!(read(&whole, Quantity::Vis, DType::Complex64, 3 * 3 * 2 * 8 - 8).is_err());
        assert!(!part.has(Quantity::Uvw, 0) && read(&whole, Quantity::Uvw, DType::Float64, 3 * 3 * 8).is_err());
        let other = Selection {
            data: 1,
            ..whole.clone()
        };
        assert!(read(&other, Quantity::Time, DType::Float64, 3 * 8).is_err());
        // Rows and channels that there are not.
        let rows = Rows::Range(8..11);
        assert!(read(&Selection { rows, ..whole }, Quantity::Time, DType::Float64, 3 * 8).is_err());
        for (start, count, step) in [(0, 4, 1), (3, 1, 1), (1, 2, 2), (0, 2, 0), (1, 2, usize::MAX)] {
            let channels = some(Span { start, count, step });
            let bytes = 3 * count * 2 * 8;
            let error = read(&channels, Quantity::Vis, DType::Complex64, bytes).unwrap_err();
            assert!(error.to_string().contains("not inside of the 3 channels"), "{error}");
        }
    }

    #[test]
    fn directions_come_from_the_fields_in_any_type() {
        let (part, whole) = (part(), some(all(3)));
        let (mut directions, mut times) = (vec![0; 3 * 2 * 4], vec![0; 3 * 4]);
        let outputs = vec![
            (Quantity::Direction, DType::Float32, &mut *directions),
            (Quantity::Time, DType::Float32, &mut *times),
        ];
        part.read(&whole, outputs, 1).unwrap();
        let numbers = |bytes: &[u8]| -> Vec<f32> {
            let each = bytes.as_chunks().0.iter();
            each.map(|&bytes| f32::from_ne_bytes(bytes)).collect()
        };
        assert_eq!(numbers(&directions), [3.0, 4.0, 3.0, 4.0, 3.0, 4.0]);
        assert_eq!(numbers(&times), [2.0, 3.0, 4.0]);
    }
}
