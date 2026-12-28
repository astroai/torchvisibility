//! What is in an observation: `cargo run --release --example summary -- observation.ms`

use std::error::Error;

use casatable::Rows;
use torchvisibility::{Observation, Part, Quantity, Selection, Span};

/// Rows of one read, so that observations of any size fit into memory.
const TOGETHER: u64 = 1 << 14;

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args().nth(1).ok_or("it needs the path of an observation")?;
    let observation = Observation::open(path)?;
    println!("{} of {}", observation.format, observation.telescope);
    println!(
        "{} antennas: {}",
        observation.antennas.names.len(),
        observation.antennas.names.join(" ")
    );
    for (i, field) in observation.fields.get()?.iter().enumerate() {
        let [longitude, latitude] = field.direction.map(f64::to_degrees);
        println!(
            "field {i}: {} at {longitude:.6} {latitude:.6} {}",
            field.name, field.frame
        );
    }
    for (i, part) in observation.parts.iter().enumerate() {
        let megahertz = |frequency: Option<&f64>| frequency.map_or(f64::NAN, |frequency| frequency / 1e6);
        println!(
            "part {i}: {} rows, {} channels from {:.3} to {:.3} MHz, {}, {:.1} hours, {:.1}% flagged",
            part.rows,
            part.channels(),
            megahertz(part.frequencies.first()),
            megahertz(part.frequencies.last()),
            part.polarizations.join(" "),
            hours(part)?,
            100.0 * flagged(part)?
        );
    }
    Ok(())
}

/// All channels and polarizations of some rows.
fn whole(part: &Part, rows: std::ops::Range<u64>) -> Selection<'static> {
    let all = |count| Span {
        start: 0,
        count,
        step: 1,
    };
    Selection {
        rows: Rows::Range(rows),
        channels: all(part.channels()),
        polarizations: all(part.polarizations.len()),
        data: 0,
    }
}

/// From the first measurement to the last one.
fn hours(part: &Part) -> Result<f64, Box<dyn Error>> {
    let mut bytes = vec![0; 8 * part.rows as usize];
    let dtype = part.dtype(Quantity::Time, 0);
    part.read(&whole(part, 0..part.rows), vec![(Quantity::Time, dtype, &mut bytes)], 1)?;
    let times = bytes.as_chunks().0.iter().map(|&bytes| f64::from_ne_bytes(bytes));
    let (first, last) = times.fold((f64::INFINITY, f64::NEG_INFINITY), |(first, last), time| {
        (first.min(time), last.max(time))
    });
    Ok((last - first).max(0.0) / 3600.0)
}

/// The part of all visibilities that nobody should use.
fn flagged(part: &Part) -> Result<f64, Box<dyn Error>> {
    if !part.has(Quantity::Flags, 0) {
        return Ok(0.0);
    }
    let threads = std::thread::available_parallelism()?.get();
    let (mut flags, mut count) = (Vec::new(), 0);
    for start in (0..part.rows).step_by(TOGETHER as usize) {
        let selection = whole(part, start..part.rows.min(start + TOGETHER));
        flags.resize(part.shape(Quantity::Flags, &selection).iter().product(), 0);
        let dtype = part.dtype(Quantity::Flags, 0);
        part.read(&selection, vec![(Quantity::Flags, dtype, &mut flags)], threads)?;
        count += flags.iter().filter(|&&flag| flag != 0).count();
    }
    let all = part.rows * (part.channels() * part.polarizations.len()) as u64;
    Ok(count as f64 / all.max(1) as f64)
}
