//! Parts that are no files: some rows and channels of others, others with some numbers of their own, and numbers in memory
//! alone.

use std::sync::Arc;

use bolide_base::{Array, DType, Error, Result, pool};
use casatable::{Rows, Span};

use crate::error::argument;
use crate::observation::{Antennas, Field, Later, Observation, Part, Quantity, Reader, Selection};

/// So many bytes of a result are the work of one thread at a time.
const PART: usize = 1 << 20;

/// What a [`Part`] is about, without its numbers.
#[derive(Clone, Debug, Default)]
pub struct Setup {
    /// Hertz, for every channel.
    pub frequencies: Vec<f64>,
    pub channel_widths: Vec<f64>,
    /// For whom these are right, by the names of casacore, such as `TOPO`.
    pub frequency_frame: String,
    /// Such as `XX` or `RL`.
    pub polarizations: Vec<String>,
    /// The true names for each pair of antennas, if those have different ones. See [`Part::mixed_polarizations`].
    pub mixed_polarizations: Vec<([i32; 2], Vec<String>)>,
}

/// Numbers in memory for a quantity. Visibilities have a name, because there can be several.
pub type Values = Vec<(Quantity, Option<String>, Array)>;

impl Part {
    /// A part with numbers from memory alone.
    pub fn from_arrays(setup: Setup, values: Values) -> Result<Part> {
        if setup.channel_widths.len() != setup.frequencies.len() {
            return Err(argument!(
                "there are {} channels, and {} of them have a width",
                setup.frequencies.len(),
                setup.channel_widths.len()
            ));
        }
        let names = values.iter().filter_map(|(_, name, _)| name.clone());
        let mut part = Part {
            path: Default::default(),
            frequencies: setup.frequencies,
            channel_widths: setup.channel_widths,
            frequency_frame: setup.frequency_frame,
            polarizations: setup.polarizations,
            mixed_polarizations: setup.mixed_polarizations,
            data: names.collect(),
            rows: values
                .first()
                .map_or(0, |(.., array)| array.shape().first().copied().unwrap_or(0) as u64),
            fields: Arc::default(),
            reader: Arc::new(Memory::default()),
        };
        part.reader = Arc::new(Memory::new(&part, values)?);
        Ok(part)
    }

    /// The same part with these numbers in the place of its own, or besides them. Nothing happens to the file, and what
    /// nobody replaces still comes from there. New visibilities take the place of all others.
    pub fn replaced(&self, values: Values) -> Result<Part> {
        let mut part = self.again(self.reader.clone());
        let names: Vec<_> = values.iter().filter_map(|(_, name, _)| name.clone()).collect();
        if !names.is_empty() {
            part.data = names;
        }
        let own = Memory::new(&part, values)?;
        part.reader = Arc::new(Layers {
            own,
            other: self.reader.clone(),
        });
        Ok(part)
    }

    /// Some rows, channels and polarizations of this part, and all of its visibilities, or only those that the selection
    /// names.
    pub fn selected(&self, selection: &Selection, has_all_data: bool) -> Result<Part> {
        self.check(selection)?;
        let data: Vec<_> = match has_all_data {
            true => (0..self.data.len().max(1)).collect(),
            false => vec![selection.data],
        };
        let some = |all: &[f64], span: Span| span.places().filter_map(|i| all.get(i).copied()).collect();
        let names = |all: &[String]| selection.polarizations.places().map(|i| all[i].clone()).collect();
        let (rows, channels) = (&selection.rows, selection.channels);
        let mixed = self.mixed_polarizations.iter();
        Ok(Part {
            frequencies: some(&self.frequencies, channels),
            channel_widths: some(&self.channel_widths, channels),
            polarizations: names(&self.polarizations),
            mixed_polarizations: mixed.map(|(pair, all)| (*pair, names(all))).collect(),
            data: data.iter().filter_map(|&i| self.data.get(i).cloned()).collect(),
            rows: rows.len() as u64,
            ..self.again(Arc::new(Window {
                other: self.reader.clone(),
                rows: match rows {
                    Rows::Range(range) => Rows::Range(range.clone()),
                    Rows::List(rows) => Rows::List(rows.to_vec().into()),
                },
                channels,
                polarizations: selection.polarizations,
                data,
            }))
        })
    }

    /// The same with another reader.
    fn again(&self, reader: Arc<dyn Reader>) -> Part {
        Part {
            path: self.path.clone(),
            frequencies: self.frequencies.clone(),
            channel_widths: self.channel_widths.clone(),
            frequency_frame: self.frequency_frame.clone(),
            polarizations: self.polarizations.clone(),
            mixed_polarizations: self.mixed_polarizations.clone(),
            data: self.data.clone(),
            rows: self.rows,
            fields: self.fields.clone(),
            reader,
        }
    }
}

/// What an [`Observation`] says about all of its parts.
#[derive(Clone, Debug, Default)]
pub struct About {
    pub telescope: String,
    pub antennas: Antennas,
    pub scan_names: Vec<String>,
    /// Such as `UTC`.
    pub time_scale: String,
}

impl Observation {
    /// An observation of these parts, whose rows count the antennas and fields that are here.
    pub fn from_parts(about: About, fields: Arc<Later<Vec<Field>>>, parts: &[Arc<Part>]) -> Result<Observation> {
        let Antennas {
            names,
            positions,
            diameters,
            mounts,
        } = &about.antennas;
        let count = names.len();
        let is_right = |n: usize| n == 0 || n == count;
        if positions.len() != 3 * count || !is_right(diameters.len()) || !is_right(mounts.len()) {
            return Err(argument!(
                "not all of the {count} antennas have a position, a diameter and a mount"
            ));
        }
        let part = |part: &Arc<Part>| {
            Arc::new(Part {
                fields: fields.clone(),
                ..part.again(part.reader.clone())
            })
        };
        Ok(Observation {
            path: Default::default(),
            format: "tensors",
            telescope: about.telescope,
            antennas: about.antennas,
            scan_names: about.scan_names,
            time_scale: about.time_scale,
            parts: parts.iter().map(part).collect(),
            fields,
        })
    }
}

impl Observation {
    /// The same with only these visibilities, which every part has to have.
    pub fn with_data(&self, name: &str) -> Result<Observation> {
        let only = |part: &Arc<Part>| {
            let data = part.data.iter().position(|other| other == name);
            let data = data.ok_or_else(|| argument!("there are no visibilities {name}, but {:?}", part.data))?;
            let selection = Selection {
                rows: Rows::Range(0..part.rows),
                channels: Span::first(part.channels()),
                polarizations: Span::first(part.polarizations.len()),
                data,
            };
            Ok(Arc::new(part.selected(&selection, false)?))
        };
        Ok(Observation {
            path: self.path.clone(),
            format: self.format,
            telescope: self.telescope.clone(),
            antennas: self.antennas.clone(),
            scan_names: self.scan_names.clone(),
            time_scale: self.time_scale.clone(),
            parts: self.parts.iter().map(only).collect::<Result<_>>()?,
            fields: self.fields.clone(),
        })
    }
}

impl Field {
    /// A field that stays where it is.
    pub fn new(name: String, direction: [f64; 2], frame: String) -> Field {
        Field {
            name,
            direction,
            frame,
            motion: None,
        }
    }
}

/// Numbers in memory.
#[derive(Default)]
struct Memory(Vec<(Quantity, usize, Array)>);

impl Memory {
    /// If all of them have the shapes that they should have in this part.
    fn new(part: &Part, values: Values) -> Result<Memory> {
        let (rows, channels, polarizations) = (part.rows as usize, part.channels(), part.polarizations.len());
        let mut kept: Vec<(Quantity, usize, Array)> = Vec::new();
        let mut names = 0;
        for (quantity, name, array) in values {
            let data = if name.is_some() { names } else { 0 };
            names += usize::from(name.is_some());
            let wanted = match quantity {
                Quantity::Vis | Quantity::Flags | Quantity::Weights => vec![rows, channels, polarizations],
                Quantity::Uvw => vec![rows, 3],
                Quantity::Direction => {
                    return Err(argument!("directions belong to the fields of an observation"));
                }
                _ => vec![rows],
            };
            use DType::*;
            let is_right = match quantity {
                Quantity::Vis => matches!(array.dtype(), Complex64 | Complex128 | Float32 | Float64),
                Quantity::Flags => array.dtype() == Bool,
                Quantity::Weights => matches!(array.dtype(), Float32 | Float64),
                Quantity::Uvw | Quantity::Time | Quantity::IntegrationTime => array.dtype() == Float64,
                _ => array.dtype() == Int32,
            };
            if !is_right || array.shape() != wanted {
                return Err(argument!(
                    "{quantity} is {} in the shape {:?}, and has to have the shape {wanted:?}",
                    array.dtype().name(),
                    array.shape()
                ));
            }
            if kept
                .iter()
                .any(|(other, place, _)| (*other, *place) == (quantity, data))
            {
                return Err(argument!("{quantity} is there twice"));
            }
            kept.push((quantity, data, array));
        }
        Ok(Memory(kept))
    }

    fn get(&self, quantity: Quantity, data: usize) -> Option<&Array> {
        let data = if quantity == Quantity::Vis { data } else { 0 };
        let found = self
            .0
            .iter()
            .find(|(other, place, _)| (*other, *place) == (quantity, data));
        found.map(|(.., array)| array)
    }

    fn has_any(&self, quantity: Quantity) -> bool {
        self.0.iter().any(|(other, ..)| *other == quantity)
    }
}

impl Reader for Memory {
    fn has(&self, quantity: Quantity, data: usize) -> bool {
        self.get(quantity, data).is_some()
    }

    fn dtype(&self, quantity: Quantity, data: usize) -> DType {
        self.get(quantity, data).map_or(DType::Float64, Array::dtype)
    }

    fn has_channel_weights(&self) -> bool {
        let Some(weights) = self.get(Quantity::Weights, 0) else {
            return false;
        };
        let [rows, channels, polarizations] = weights.shape() else {
            return true;
        };
        let size = polarizations * weights.dtype().size();
        let mut all = weights.bytes().chunks((size * channels).max(1)).take(*rows);
        all.any(|row| row.chunks(size.max(1)).any(|channel| channel != &row[..size]))
    }

    fn read(&self, selection: &Selection, outputs: Vec<(Quantity, &mut [u8])>, threads: usize) -> Result<()> {
        for (quantity, out) in outputs {
            let array = self
                .get(quantity, selection.data)
                .ok_or_else(|| argument!("there is no {quantity}"))?;
            let size = array.dtype().size();
            // The places of a row, as runs of bytes that follow each other.
            let mut runs: Vec<(usize, usize)> = Vec::new();
            let mut add = |from: usize, bytes: usize| match runs.last_mut() {
                Some((start, length)) if *start + *length == from => *length += bytes,
                _ => runs.push((from, bytes)),
            };
            if let [_, _, width] = *array.shape() {
                for channel in selection.channels.places() {
                    for polarization in selection.polarizations.places() {
                        add((channel * width + polarization) * size, size);
                    }
                }
            } else {
                add(0, array.shape()[1..].iter().product::<usize>() * size);
            }
            let row = array.shape()[1..].iter().product::<usize>() * size;
            let width: usize = runs.iter().map(|(_, length)| length).sum();
            if width == 0 {
                continue;
            }
            let step = (PART / width).max(1);
            let parts = out.chunks_mut(step * width).enumerate().collect();
            pool::run_each(parts, threads, |(i, out): (usize, &mut [u8])| {
                for (j, mut out) in out.chunks_mut(width).enumerate() {
                    let from = &array.bytes()[selection.rows.get(i * step + j) as usize * row..][..row];
                    for &(start, length) in &runs {
                        let (here, rest) = out.split_at_mut(length);
                        here.copy_from_slice(&from[start..start + length]);
                        out = rest;
                    }
                }
                Ok::<_, Error>(())
            })?;
        }
        Ok(())
    }
}

/// Numbers in memory over those of something else.
struct Layers {
    own: Memory,
    other: Arc<dyn Reader>,
}

impl Layers {
    /// Visibilities in memory take the place of all others, which had other names.
    fn is_own(&self, quantity: Quantity) -> bool {
        self.own.has_any(quantity)
    }

    /// The place of what belongs to these visibilities.
    fn place(&self, data: usize) -> usize {
        if self.is_own(Quantity::Vis) { 0 } else { data }
    }
}

impl Reader for Layers {
    fn has(&self, quantity: Quantity, data: usize) -> bool {
        match self.is_own(quantity) {
            true => self.own.has(quantity, data),
            false => self.other.has(quantity, self.place(data)),
        }
    }

    fn is_spectral(&self, quantity: Quantity) -> bool {
        match self.is_own(quantity) {
            true => quantity.is_spectral(),
            false => self.other.is_spectral(quantity),
        }
    }

    fn dtype(&self, quantity: Quantity, data: usize) -> DType {
        match self.is_own(quantity) {
            true => self.own.dtype(quantity, data),
            false => self.other.dtype(quantity, self.place(data)),
        }
    }

    fn has_channel_weights(&self) -> bool {
        match self.is_own(Quantity::Weights) {
            true => self.own.has_channel_weights(),
            false => self.other.has_channel_weights(),
        }
    }

    fn shares(&self, quantity: Quantity, data: usize, other: usize) -> bool {
        self.is_own(quantity) || self.other.shares(quantity, self.place(data), self.place(other))
    }

    fn read(&self, selection: &Selection, outputs: Vec<(Quantity, &mut [u8])>, threads: usize) -> Result<()> {
        let (own, others): (Vec<_>, Vec<_>) = outputs.into_iter().partition(|(quantity, _)| self.is_own(*quantity));
        self.own.read(selection, own, threads)?;
        if others.is_empty() {
            return Ok(());
        }
        let selection = Selection {
            data: self.place(selection.data),
            ..selection.clone()
        };
        self.other.read(&selection, others, threads)
    }
}

/// Some rows, channels and polarizations of something else.
struct Window {
    other: Arc<dyn Reader>,
    rows: Rows<'static>,
    channels: Span,
    polarizations: Span,
    data: Vec<usize>,
}

impl Window {
    fn there<'a>(&'a self, selection: &Selection) -> Selection<'a> {
        Selection {
            rows: selection.rows.among(&self.rows),
            channels: selection.channels.among(self.channels),
            polarizations: selection.polarizations.among(self.polarizations),
            data: self.data[selection.data],
        }
    }
}

impl Reader for Window {
    fn has(&self, quantity: Quantity, data: usize) -> bool {
        self.other.has(quantity, self.data[data])
    }

    fn is_spectral(&self, quantity: Quantity) -> bool {
        self.other.is_spectral(quantity)
    }

    fn dtype(&self, quantity: Quantity, data: usize) -> DType {
        self.other.dtype(quantity, self.data[data])
    }

    fn has_channel_weights(&self) -> bool {
        self.other.has_channel_weights()
    }

    fn shares(&self, quantity: Quantity, data: usize, other: usize) -> bool {
        self.other.shares(quantity, self.data[data], self.data[other])
    }

    fn read(&self, selection: &Selection, outputs: Vec<(Quantity, &mut [u8])>, threads: usize) -> Result<()> {
        self.other.read(&self.there(selection), outputs, threads)
    }

    fn write(&self, selection: &Selection, inputs: Vec<(Quantity, &[u8])>, threads: usize) -> Result<()> {
        self.other.write(&self.there(selection), inputs, threads)
    }
}
