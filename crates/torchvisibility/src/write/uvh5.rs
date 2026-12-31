//! New files of the format UVH5, in the form in which pyuvdata writes them.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;

use bolide_base::{Array, DType, Element, Result};
use torchhdf5::{Codec, Data, Packing, Split, Writer};

use super::joined::Joined;
use super::sky::{B1950, Sky, geodetic};
use super::{Small, Writing, middle};
use crate::error::unsupported;
use crate::observation::{Antennas, Field, Observation};
use crate::uvfits::polarization_code;
use crate::uvh5::{DAY, JULIAN, conjugate};

/// The version of the standard that this follows.
const VERSION: &str = "1.2";
/// A chunk has about so many bytes.
const CHUNK: usize = 1 << 20;
/// The names of pyuvdata for how antennas stand and turn. It takes no others.
const MOUNTS: [&str; 8] = [
    "alt-az",
    "equatorial",
    "orbiting",
    "x-y",
    "alt-az+nasmyth-r",
    "alt-az+nasmyth-l",
    "phased",
    "fixed",
];

pub fn write(observation: &Observation, path: &Path, how: Writing) -> Result<()> {
    let joined = Joined::new(observation, how.threads)?;
    let mut header = Header {
        writer: Writer::create(path, how.replaces, Some(how.threads))?,
        path: "Header".to_owned(),
    };
    header.text("version", VERSION)?;
    header.text("history", "Written by torchvisibility.")?;
    let place = telescope(&mut header, observation)?;
    rows(&mut header, &joined.small)?;
    channels(&mut header, &joined)?;
    header.text("timesys", &observation.time_scale)?;
    // pyuvdata does the same with what it finds in UVFITS.
    if let Some(frame) = joined.frequency_frame()? {
        header.text("extra_keywords/SPECSYS", frame)?;
    }
    directions(&mut header, observation.fields.get()?, &joined.small, place)?;
    visibilities(&mut header.writer, &joined, how.threads)?;
    header.writer.finish()
}

struct Header {
    writer: Writer,
    path: String,
}

impl Header {
    fn put(&mut self, name: &str, data: Data<'_>, shape: &[usize]) -> Result<()> {
        self.writer
            .write(&format!("{}/{name}", self.path), data, shape, &Packing::default())
    }

    fn text(&mut self, name: &str, text: &str) -> Result<()> {
        self.put(name, Data::Texts(&[text]), &[])
    }

    fn texts(&mut self, name: &str, texts: &[impl AsRef<str>]) -> Result<()> {
        let texts: Vec<_> = texts.iter().map(AsRef::as_ref).collect();
        self.put(name, Data::Texts(&texts), &[texts.len()])
    }

    fn number(&mut self, name: &str, number: f64) -> Result<()> {
        self.put(name, Data::Numbers(DType::Float64, &number.to_ne_bytes()), &[])
    }

    fn count(&mut self, name: &str, number: usize) -> Result<()> {
        self.put(name, Data::Numbers(DType::Int64, &(number as i64).to_ne_bytes()), &[])
    }

    fn numbers<T: Element>(&mut self, name: &str, numbers: &[T], width: usize) -> Result<()> {
        let shape = [numbers.len() / width, width];
        let shape = if width == 1 { &shape[..1] } else { &shape };
        let array = Array::of(numbers, shape)?;
        self.put(name, Data::Numbers(T::DTYPE, array.bytes()), shape)
    }
}

/// The antennas, and where the telescope is: in the middle of them.
fn telescope(header: &mut Header, observation: &Observation) -> Result<[f64; 3]> {
    let Antennas {
        names,
        positions,
        diameters,
        mounts,
    } = &observation.antennas;
    let all = positions.as_chunks::<3>().0;
    let place = middle(all);
    let [latitude, longitude, altitude] = geodetic(place);
    header.text("telescope_frame", "itrs")?;
    header.text("telescope_name", &observation.telescope)?;
    header.text("instrument", &observation.telescope)?;
    header.number("latitude", latitude.to_degrees())?;
    header.number("longitude", longitude.to_degrees())?;
    header.number("altitude", altitude)?;
    header.count("Nants_telescope", names.len())?;
    header.texts("antenna_names", names)?;
    header.numbers("antenna_numbers", &(0..names.len() as i64).collect::<Vec<_>>(), 1)?;
    let positions = all
        .iter()
        .flat_map(|antenna| (0..3).map(|axis| antenna[axis] - place[axis]));
    header.numbers("antenna_positions", &positions.collect::<Vec<_>>(), 3)?;
    if !diameters.is_empty() {
        header.numbers("antenna_diameters", diameters, 1)?;
    }
    if !mounts.is_empty() {
        let known = mounts.iter().map(|name| {
            let name = name.to_lowercase();
            MOUNTS.into_iter().find(|&known| known == name).unwrap_or("other")
        });
        header.texts("mount_type", &known.collect::<Vec<_>>())?;
    }
    Ok(place)
}

fn rows(header: &mut Header, small: &Small) -> Result<()> {
    let [first, second] = &small.antennas;
    let pairs: HashSet<_> = first.iter().zip(second).collect();
    let antennas: HashSet<_> = first.iter().chain(second).collect();
    let times: HashSet<_> = small.time.iter().map(|time| time.to_bits()).collect();
    header.count("Nblts", small.len())?;
    header.count("Nbls", pairs.len())?;
    header.count("Ntimes", times.len())?;
    header.count("Nants_data", antennas.len())?;
    let whole = |all: &[i32]| all.iter().copied().map(i64::from).collect::<Vec<_>>();
    header.numbers("ant_1_array", &whole(first), 1)?;
    header.numbers("ant_2_array", &whole(second), 1)?;
    header.numbers("phase_center_id_array", &whole(&small.field), 1)?;
    header.numbers(
        "time_array",
        &small.time.iter().map(|&time| days(time)).collect::<Vec<_>>(),
        1,
    )?;
    header.numbers("integration_time", &small.integration_time, 1)?;
    // These files count from the first antenna to the second one.
    header.numbers(
        "uvw_array",
        &small.uvw.iter().map(|metres| -metres).collect::<Vec<_>>(),
        3,
    )
}

/// The Julian Date of a time.
fn days(time: f64) -> f64 {
    time / DAY + JULIAN
}

fn channels(header: &mut Header, joined: &Joined<'_>) -> Result<()> {
    let count = joined.parts().count();
    let frequencies: Vec<_> = joined.parts().flat_map(|part| &part.frequencies).copied().collect();
    let widths = joined.parts().flat_map(|part| &part.channel_widths);
    let windows = joined
        .parts()
        .zip(0i64..)
        .flat_map(|(part, i)| std::iter::repeat_n(i, part.channels()));
    header.count("Nfreqs", joined.channels)?;
    header.count("Nspws", count)?;
    header.count("Npols", joined.polarizations.len())?;
    header.numbers("freq_array", &frequencies, 1)?;
    header.numbers("channel_width", &widths.map(|width| width.abs()).collect::<Vec<_>>(), 1)?;
    header.numbers("spw_array", &(0..count as i64).collect::<Vec<_>>(), 1)?;
    header.numbers("flex_spw_id_array", &windows.collect::<Vec<_>>(), 1)?;
    let codes = joined.polarizations.iter().map(|name| polarization_code(name));
    header.numbers("polarization_array", &codes.collect::<Result<Vec<_>>>()?, 1)?;
    header.text("vis_units", joined.unit())
}

/// Where the phases are zero.
fn directions(header: &mut Header, fields: &[Field], small: &Small, place: [f64; 3]) -> Result<()> {
    let used: BTreeSet<_> = small.field.iter().copied().collect();
    let mut skies = HashMap::new();
    let mut apparent = HashMap::new();
    header.count("Nphase", used.len())?;
    for number in used {
        let field = &fields[number as usize];
        let times = small
            .time
            .iter()
            .zip(&small.field)
            .filter(|&(_, &other)| other == number);
        let mut times: Vec<_> = times.map(|(&time, _)| time).collect();
        times.sort_by(f64::total_cmp);
        times.dedup();
        let frame = match field.frame.as_str() {
            "ICRS" => "icrs",
            "J2000" => "fk5",
            B1950 => "fk4",
            "AZEL" if field.motion.is_none() => "altaz",
            frame => {
                return Err(unsupported!(
                    "the field {} has a direction in the frame {frame:?}, which new files of UVH5 cannot have",
                    field.name
                ));
            }
        };
        let is_up = frame == "altaz" && field.direction[1] == std::f64::consts::FRAC_PI_2;
        header.path = format!("Header/phase_center_catalog/{number}");
        header.text("cat_name", &field.name)?;
        header.text("cat_frame", frame)?;
        header.text("info_source", "file")?;
        match frame {
            "fk5" => header.number("cat_epoch", 2000.0)?,
            "fk4" => header.number("cat_epoch", 1950.0)?,
            _ => {}
        }
        let directions = times.iter().map(|&time| field.direction_at(time));
        let directions = directions.collect::<Result<Vec<_>>>()?;
        if field.motion.is_some() {
            header.text("cat_type", "ephem")?;
            header.numbers(
                "cat_times",
                &times.iter().map(|&time| days(time)).collect::<Vec<_>>(),
                1,
            )?;
            for (axis, name) in ["cat_lon", "cat_lat"].into_iter().enumerate() {
                let angles: Vec<_> = directions.iter().map(|direction| direction[axis]).collect();
                header.numbers(name, &angles, 1)?;
            }
        } else {
            let kind = match (frame, is_up) {
                ("altaz", true) => "unprojected",
                ("altaz", false) => "driftscan",
                _ => "sidereal",
            };
            header.text("cat_type", kind)?;
            header.number("cat_lon", field.direction[0])?;
            header.number("cat_lat", field.direction[1])?;
        }
        header.path = "Header".to_owned();
        for (&time, direction) in times.iter().zip(directions) {
            let sky = skies.entry(time.to_bits()).or_insert_with(|| Sky::new(time, place));
            let seen = match frame {
                "altaz" => (above(sky, place, direction), 0.0),
                _ => sky.apparent(direction, &field.frame),
            };
            apparent.insert((number, time.to_bits()), seen);
        }
    }
    let rows = small.field.iter().zip(&small.time);
    let of_rows: Vec<_> = rows.map(|(&field, time)| apparent[&(field, time.to_bits())]).collect();
    let column = |one: fn(&([f64; 2], f64)) -> f64| of_rows.iter().map(one).collect::<Vec<_>>();
    header.numbers("phase_center_app_ra", &column(|seen| seen.0[0]), 1)?;
    header.numbers("phase_center_app_dec", &column(|seen| seen.0[1]), 1)?;
    header.numbers("phase_center_frame_pa", &column(|seen| seen.1), 1)
}

/// The angles from the equinox and the equator of what stays above a place on the Earth: `direction` is the angle from the
/// north to the east, and the height.
fn above(sky: &Sky, place: [f64; 3], [azimuth, height]: [f64; 2]) -> [f64; 2] {
    let [latitude, longitude, _] = geodetic(place);
    let (east, north, up) = (azimuth.sin() * height.cos(), azimuth.cos() * height.cos(), height.sin());
    let to_pole = north * latitude.cos() + up * latitude.sin();
    let to_equator = up * latitude.cos() - north * latitude.sin();
    let angle = sky.sidereal + longitude + east.atan2(to_equator);
    [
        angle.rem_euclid(std::f64::consts::TAU),
        to_pole.atan2(to_equator.hypot(east)),
    ]
}

fn visibilities(writer: &mut Writer, joined: &Joined<'_>, threads: usize) -> Result<()> {
    let (rows, channels, polarizations) = (joined.small.len(), joined.channels, joined.polarizations.len());
    let packing = |size: usize, codec: Option<Codec>| {
        let chunk = (CHUNK / (channels * polarizations * size)).clamp(1, rows.max(1));
        Packing {
            // pyuvdata does not pack the visibilities either. They hardly get smaller.
            shuffle: Some(false),
            split: Split::Into(vec![chunk, channels, polarizations]),
            most: Some(
                [rows, channels, polarizations]
                    .map(|length| Some(length as u64))
                    .to_vec(),
            ),
            codec,
            ..Default::default()
        }
    };
    let plain = packing(joined.dtype.size(), None);
    let [flags, weights] = [1, 4].map(|size| packing(size, Some(Codec::Lzf)));
    let at_once = joined.rows_at_once();
    // Without any rows, there is still a dataset for each.
    for start in (0..rows.max(1)).step_by(at_once) {
        let end = (start + at_once).min(rows);
        let mut piece = joined.read(start..end, threads)?;
        conjugate(piece.vis.bytes_mut(), joined.dtype, threads)?;
        let shape = [end - start, channels, polarizations];
        for (name, array, packing) in [
            ("visdata", &piece.vis, &plain),
            ("flags", &piece.flags, &flags),
            ("nsamples", &piece.weights, &weights),
        ] {
            let data = Data::Numbers(array.dtype(), array.bytes());
            writer.append(&format!("Data/{name}"), data, &shape, packing)?;
        }
    }
    Ok(())
}
