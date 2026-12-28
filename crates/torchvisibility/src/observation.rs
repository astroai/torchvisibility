//! What all formats have in common.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use bolide_base::{Array, DType, File, Result, Source, steady};
use casatable::{Rows, Span};
use zarray::Group;
use zarray::far::{Far, Store};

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
    known: OnceLock<T>,
    read: Option<Box<dyn Fn() -> Result<T> + Send + Sync>>,
}

impl<T> Later<T> {
    pub(crate) fn new(read: impl Fn() -> Result<T> + Send + Sync + 'static) -> Later<T> {
        Later {
            known: OnceLock::new(),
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
            known: OnceLock::from(value),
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
    /// Metres. Not every format has them.
    pub diameters: Vec<f64>,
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
    pub(crate) reader: Box<dyn Reader>,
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
    /// Whether there is one for each channel and polarization.
    pub(crate) fn is_spectral(self) -> bool {
        matches!(self, Quantity::Vis | Quantity::Flags | Quantity::Weights)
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

    /// The type in which the file has this, or the closest one that tensors have.
    fn dtype(&self, quantity: Quantity, data: usize) -> DType;

    /// Fill each of these with the selected numbers, in the type that `dtype` says. Everything is asked at once,
    /// because in some formats visibilities, flags and weights are in the same place.
    fn read(&self, selection: &Selection, outputs: Vec<(Quantity, &mut [u8])>, threads: usize) -> Result<()>;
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
        if start.starts_with(b"SIMPLE  =") {
            return uvfits::open(path);
        }
        if start.starts_with(uvh5::START) {
            return uvh5::open(path, options);
        }
        Err(unknown(path))
    }

    /// Open what is not on a disk of this machine: a Measurement Set v4, or a file in UVH5. It has to stay as it is for as
    /// long as it is open. `name` says where it is.
    pub fn open_from(store: Arc<dyn Store>, name: impl Into<PathBuf>, options: Options) -> Result<Observation> {
        let name = name.into();
        let group = Far::open(store.clone(), &name).and_then(|far| Group::of(&far));
        if let Ok(Some(group)) = &group {
            return ms4::open(group);
        }
        // Some servers say that nobody may read what is not there, so an error can also mean that this is one file.
        let file = uvh5::open_from(Far::new(store, &name), options)?;
        match (file, group) {
            (Some(observation), _) => Ok(observation),
            (None, Err(error)) => Err(error),
            (None, Ok(_)) => Err(unknown(&name)),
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

    /// Read everything into tensors, each with the shape that [`Part::shape`] says. Their type can be another one than
    /// that of the file.
    pub fn read(
        &self,
        selection: &Selection,
        outputs: Vec<(Quantity, DType, &mut [u8])>,
        threads: usize,
    ) -> Result<()> {
        selection.rows.check(self.rows)?;
        let axes = [
            ("channel", &selection.channels, self.channels()),
            ("polarization", &selection.polarizations, self.polarizations.len()),
        ];
        for (name, span, length) in axes {
            if span.count > 0 && (span.count - 1).saturating_mul(span.step).saturating_add(span.start) >= length {
                return Err(argument!("{span:?} is not inside of the {length} {name}s"));
            }
        }
        let mut direct = Vec::new();
        let mut converted = Vec::new();
        for (quantity, dtype, out) in outputs {
            if !self.has(quantity, selection.data) {
                return Err(argument!("the file has no {quantity:?} for this part"));
            }
            let (native, shape) = (self.dtype(quantity, selection.data), self.shape(quantity, selection));
            let wanted = bolide_base::array::bytes_for(dtype, &shape)?;
            if out.len() != wanted {
                return Err(argument!(
                    "{quantity:?} needs {wanted} bytes, and there are {}",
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
