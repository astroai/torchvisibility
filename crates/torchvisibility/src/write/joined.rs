//! Rows that have the visibilities of all parts, for formats in which every spectral window has the same ones.

use std::collections::HashMap;
use std::ops::Range;

use bolide_base::{Array, DType, Error, Result, pool};

use super::{Piece, Small, is_real};
use crate::error::{argument, unsupported};
use crate::observation::{Observation, Part, Quantity};

/// A row of a part that is not there.
const NOTHING: u64 = u64::MAX;
/// Two rows can have the same antennas at the same time. They are the same row of two spectral windows if their
/// distances differ by less than this, in metres, and their integration times by less than this part of them.
const SAME: f64 = 1e-5;
/// So many bytes are the work of one thread at a time.
const PART: usize = 1 << 18;

pub struct Joined<'a> {
    parts: Vec<Joining<'a>>,
    /// Of the rows, in their order. Its `rows` say nothing.
    pub small: Small,
    /// Those of all parts.
    pub polarizations: Vec<String>,
    pub channels: usize,
    /// The type of the visibilities.
    pub dtype: DType,
}

/// How a part fits into the rows.
struct Joining<'a> {
    part: &'a Part,
    /// Its rows in the order of all of them, or [`NOTHING`].
    rows: Vec<u64>,
    /// The place of its first channel.
    channel: usize,
    /// The places of its polarizations.
    polarizations: Vec<usize>,
}

impl<'a> Joined<'a> {
    /// All parts, with their first visibilities.
    pub fn new(observation: &'a Observation, threads: usize) -> Result<Joined<'a>> {
        let fields = observation.fields.get()?;
        let mut joined = Joined {
            parts: Vec::new(),
            small: Small::default(),
            polarizations: Vec::new(),
            channels: 0,
            dtype: DType::Complex64,
        };
        // The rows by their times, antennas and fields.
        let mut known: HashMap<_, Vec<usize>> = HashMap::new();
        for part in &observation.parts {
            if !part.mixed_polarizations.is_empty() {
                return Err(unsupported!(
                    "the antennas have different polarizations, which only new Measurement Sets can have"
                ));
            }
            if part.channel_widths.len() != part.channels() || part.channels() == 0 || part.polarizations.is_empty() {
                return Err(argument!(
                    "a part has no channels, no widths of them, or no polarizations"
                ));
            }
            if part.dtype(Quantity::Vis, 0).size() > 8 {
                joined.dtype = DType::Complex128;
            }
            let own = Small::read(part, fields, threads)?;
            let mut rows = vec![NOTHING; joined.small.len()];
            for (i, &row) in own.rows.iter().enumerate() {
                let key = (
                    own.time[i].to_bits(),
                    own.antennas[0][i],
                    own.antennas[1][i],
                    own.field[i],
                );
                let same = known.entry(key).or_default();
                let place = same
                    .iter()
                    .find(|&&place| rows[place] == NOTHING && are_same(&joined.small, place, &own, i));
                let place = place.copied().unwrap_or_else(|| {
                    joined.small.push(&own, i);
                    rows.push(NOTHING);
                    same.push(rows.len() - 1);
                    rows.len() - 1
                });
                rows[place] = row;
            }
            let all = &mut joined.polarizations;
            let places = part.polarizations.iter().map(|name| {
                all.iter().position(|other| other == name).unwrap_or_else(|| {
                    all.push(name.clone());
                    all.len() - 1
                })
            });
            let polarizations: Vec<_> = places.collect();
            if (1..polarizations.len()).any(|i| polarizations[..i].contains(&polarizations[i])) {
                return Err(argument!("a part has the polarizations {:?}", part.polarizations));
            }
            joined.parts.push(Joining {
                part,
                rows,
                channel: joined.channels,
                polarizations,
            });
            joined.channels += part.channels();
        }
        let count = joined.small.len();
        let has_more = joined.parts.iter().any(|part| part.rows.len() < count);
        joined
            .parts
            .iter_mut()
            .for_each(|part| part.rows.resize(count, NOTHING));
        if has_more {
            // A part had rows that the ones before it did not have, and they came behind all others.
            let mut order: Vec<_> = (0..count as u64).collect();
            order.sort_by(|&a, &b| joined.small.time[a as usize].total_cmp(&joined.small.time[b as usize]));
            joined.small.keep(&order);
            for part in &mut joined.parts {
                part.rows = super::some(&part.rows, 1, &order);
            }
        }
        Ok(joined)
    }

    /// Give the polarizations another order. Some of them can be new.
    pub fn arrange(&mut self, polarizations: Vec<String>) {
        for part in &mut self.parts {
            for place in &mut part.polarizations {
                let name = &self.polarizations[*place];
                *place = polarizations.iter().position(|other| other == name).unwrap_or(*place);
            }
        }
        self.polarizations = polarizations;
    }

    pub fn parts(&self) -> impl Iterator<Item = &Part> {
        self.parts.iter().map(|joining| joining.part)
    }

    /// What the visibilities are numbers of, as the names of the Measurement Set say it.
    pub fn unit(&self) -> &'static str {
        let is_measured = |name: &String| name.contains("CORRECTED") || name.contains("MODEL");
        match self.parts().all(|part| part.data.first().is_some_and(is_measured)) {
            true => "Jy",
            false => "uncalib",
        }
    }

    /// For whom the frequencies are right, by the name that FITS has for it. These formats have one for all of them.
    pub fn frequency_frame(&self) -> Result<Option<&str>> {
        let mut frames = self.parts().map(|part| part.frequency_frame.as_str());
        let first = frames.next().unwrap_or_default();
        if let Some(other) = frames.find(|&frame| frame != first) {
            return Err(unsupported!(
                "the parts have frequencies in the frames {first:?} and {other:?}, which only Measurement Sets can have"
            ));
        }
        Ok(match first {
            "" => None,
            "TOPO" => Some("TOPOCENT"),
            "GEO" => Some("GEOCENTR"),
            "BARY" => Some("BARYCENT"),
            "GALACTO" => Some("GALACTOC"),
            "LGROUP" => Some("LOCALGRP"),
            "CMB" => Some("CMBDIPOL"),
            "REST" => Some("SOURCE"),
            name => Some(name),
        })
    }

    /// So many rows are in memory at the same time.
    pub fn rows_at_once(&self) -> usize {
        (super::PIECE / (self.channels * self.polarizations.len() * 8).max(1)).max(1)
    }

    /// All visibilities of some rows: rows, channels of one part after the other, polarizations. What no part has is
    /// zero, with a flag and without any weight.
    pub fn read(&self, range: Range<usize>, threads: usize) -> Result<Piece> {
        let shape = [range.len(), self.channels, self.polarizations.len()];
        let mut all = Piece {
            vis: Array::zeros(self.dtype, &shape)?,
            flags: Array::new(DType::Bool, &shape)?,
            weights: Array::zeros(DType::Float32, &shape)?,
        };
        all.flags.bytes_mut().fill(1);
        let mut pieces = Vec::new();
        for joining in &self.parts {
            let numbers = &joining.rows[range.clone()];
            let there: Vec<_> = numbers.iter().copied().filter(|&row| row != NOTHING).collect();
            if there.is_empty() {
                continue;
            }
            let is_real = is_real(joining.part.dtype(Quantity::Vis, 0))?;
            let dtype = match (is_real, self.dtype) {
                (false, dtype) => dtype,
                (true, DType::Complex128) => DType::Float64,
                (true, _) => DType::Float32,
            };
            let piece = Piece::read(joining.part, &there, 0, [dtype, DType::Float32], threads)?;
            // Where each row is in the piece.
            let mut count = 0;
            let places = numbers.iter().map(|&row| {
                let place = (row != NOTHING).then_some(count);
                count += usize::from(row != NOTHING);
                place
            });
            pieces.push((joining, piece, places.collect::<Vec<_>>()));
        }
        // Every thread takes some rows of all three.
        let count = self.polarizations.len();
        let row = self.channels * count;
        let together = (PART / (row * 8)).max(1);
        let [vis, flags, weights] = [&mut all.vis, &mut all.flags, &mut all.weights].map(|array| {
            let size = array.dtype().size() * row;
            array.bytes_mut().chunks_mut(size * together)
        });
        let parts = vis.zip(flags).zip(weights).enumerate().collect();
        pool::run_each(parts, threads, |(part, ((vis, flags), weights))| {
            let size = self.dtype.size();
            let rows = vis.chunks_mut(size * row).zip(flags.chunks_mut(row));
            for (i, ((vis, flags), weights)) in rows.zip(weights.chunks_mut(4 * row)).enumerate() {
                for (joining, piece, places) in &pieces {
                    let Some(place) = places[part * together + i] else {
                        continue;
                    };
                    joining.put(count, place, &piece.vis, vis, size);
                    joining.put(count, place, &piece.flags, flags, 1);
                    joining.put(count, place, &piece.weights, weights, 4);
                }
            }
            Ok::<_, Error>(())
        })?;
        Ok(all)
    }
}

impl Joining<'_> {
    /// Bring a row of this part to its place among all channels and `count` polarizations, each a number of `size` bytes.
    /// Real numbers become the first half of complex ones, whose other half stays zero.
    fn put(&self, count: usize, row: usize, from: &Array, to: &mut [u8], size: usize) {
        let (channels, own, width) = (self.part.channels(), self.polarizations.len(), from.dtype().size());
        let from = &from.bytes()[row * channels * own * width..][..channels * own * width];
        let to = &mut to[self.channel * count * size..][..channels * count * size];
        if width == size && self.polarizations.iter().copied().eq(0..count) {
            return to.copy_from_slice(from);
        }
        let channels = from
            .chunks_exact((own * width).max(1))
            .zip(to.chunks_exact_mut((count * size).max(1)));
        for (from, to) in channels {
            for (from, place) in from.chunks_exact(width).zip(&self.polarizations) {
                to[place * size..][..width].copy_from_slice(from);
            }
        }
    }
}

/// Whether a row of another part is one that is there already.
fn are_same(all: &Small, place: usize, own: &Small, row: usize) -> bool {
    let (a, b) = (&all.uvw[3 * place..][..3], &own.uvw[3 * row..][..3]);
    let (time, other) = (all.integration_time[place], own.integration_time[row]);
    a.iter().zip(b).all(|(a, b)| (a - b).abs() < SAME) && (time - other).abs() <= SAME * time.abs()
}
