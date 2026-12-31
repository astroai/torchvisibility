//! New files of the format UVFITS, with everything that [AIPS Memo 117](http://www.aips.nrao.edu/aipsmemo.html) demands.

use std::io::Write;
use std::path::Path;

use bolide_base::publish::Draft;
use bolide_base::{DType, Error, Result, pool};

use super::fits::{Header, Table};
use super::joined::Joined;
use super::{Small, Still, Writing, date, receptor_types};
use crate::error::unsupported;
use crate::observation::{Antennas, Field, Observation, Part};
use crate::sky::{B1950, Sky, geodetic};
use crate::uvfits::{BLOCK, MOUNTS, SPEED_OF_LIGHT, polarization, polarization_code};
use crate::uvh5::{DAY, JULIAN};

/// A parameter for the pair of antennas has room for so many of them.
const MOST_ANTENNAS: usize = 255;
/// So much may the frequencies of channels be away from where equal steps lead, as a part of such a step.
const UNEVEN: f64 = 1e-3;
/// So many bytes are the work of one thread at a time.
const PIECE: usize = 1 << 18;

pub fn write(observation: &Observation, path: &Path, how: Writing) -> Result<()> {
    let mut joined = Joined::new(observation, how.threads)?;
    // These files have no longer numbers.
    joined.dtype = DType::Complex64;
    let step = polarizations(&mut joined)?;
    let mut fields = Still::new(false);
    let small = &mut joined.small;
    let all = observation.fields.get()?;
    for (field, &time) in small.field.iter_mut().zip(&small.time) {
        *field = fields.place(all, *field, time)?;
    }
    let bands = joined.parts().map(Band::new).collect::<Result<Vec<_>>>()?;
    if let Some(band) = bands.iter().find(|band| band.channels != bands[0].channels) {
        return Err(unsupported!(
            "one part has {} channels and another one {}, and UVFITS has the same number for all. Write fewer parts",
            bands[0].channels,
            band.channels
        ));
    }
    let fields: Vec<_> = fields.fields.into_iter().map(|(_, field)| field).collect();
    let first = joined.small.time.iter().copied().reduce(f64::min).unwrap_or(0.0);
    let new = New {
        observation,
        joined: &joined,
        bands,
        fields,
        day: (first / DAY).floor(),
    };
    // Everything that can be wrong is found before there is a file.
    let (header, tables) = (new.header(step)?, new.tables()?);
    let failed = |error: std::io::Error| Error::File(format!("{}: {error}", path.display()));
    let lasts = path.exists();
    let (draft, mut file) = Draft::new(path, how.replaces, ".part").map_err(failed)?;
    file.write_all(&header).map_err(failed)?;
    let (rows, at_once) = (joined.small.len(), joined.rows_at_once());
    let mut size = 0;
    for start in (0..rows).step_by(at_once) {
        let groups = new.groups(start..rows.min(start + at_once), how.threads)?;
        file.write_all(&groups).map_err(failed)?;
        size += groups.len();
    }
    file.write_all(&vec![0; size.next_multiple_of(BLOCK as usize) - size])
        .and_then(|()| file.write_all(&tables))
        .and_then(|()| draft.publish(file, lasts))
        .map_err(failed)
}

/// Bring the polarizations in the order of their numbers, which have to go in equal steps. The answer is this step.
fn polarizations(joined: &mut Joined<'_>) -> Result<i64> {
    let codes = joined.polarizations.iter().map(|name| polarization_code(name));
    let mut codes = codes.collect::<Result<Vec<_>>>()?;
    codes.sort_by_key(|code| code.abs());
    let sign = codes[0].signum();
    if codes.iter().any(|code| code.signum() != sign) {
        return Err(unsupported!(
            "UVFITS cannot have the polarizations {:?} together",
            joined.polarizations
        ));
    }
    let step = codes.get(1).map_or(sign, |second| second - codes[0]);
    let is_even = codes.windows(2).all(|two| two[1] - two[0] == step);
    let step = if is_even { step } else { sign };
    if !is_even {
        // Those in between are there as well, without any visibility.
        let (first, last) = (codes[0].abs(), codes[codes.len() - 1].abs());
        codes = (first..=last).map(|code| sign * code).collect();
    }
    let names = codes.iter().map(|&code| polarization(code as f64));
    joined.arrange(names.collect::<Result<_>>()?);
    Ok(step)
}

/// The frequencies of a part.
struct Band {
    channels: usize,
    first: f64,
    /// Negative if the frequencies go down.
    step: f64,
}

impl Band {
    fn new(part: &Part) -> Result<Band> {
        let (frequencies, widths) = (&part.frequencies, &part.channel_widths);
        let first = frequencies[0];
        let step = match frequencies.len() {
            1 => widths[0],
            count => (frequencies[count - 1] - first) / (count - 1) as f64,
        };
        let most = UNEVEN * step.abs();
        let is_away = |(i, &frequency): (usize, &f64)| (frequency - first - i as f64 * step).abs() > most;
        if frequencies.iter().enumerate().any(is_away) {
            return Err(unsupported!(
                "the channels of a part are not at equal steps, which UVFITS demands"
            ));
        }
        if widths.iter().any(|width| (width.abs() - step.abs()).abs() > most) {
            return Err(unsupported!(
                "the channels of a part are not as wide as the steps between them, which UVFITS demands"
            ));
        }
        Ok(Band {
            channels: frequencies.len(),
            first,
            step,
        })
    }
}

struct New<'a> {
    observation: &'a Observation,
    joined: &'a Joined<'a>,
    bands: Vec<Band>,
    /// The rows of `joined` count these.
    fields: Vec<Field>,
    /// The Modified Julian Date on which everything begins.
    day: f64,
}

impl New<'_> {
    /// The names of the numbers in front of the visibilities of each row. What is there twice is added up, because one
    /// number of 32 bits is too short for it.
    fn parameters(&self) -> Vec<&'static str> {
        let mut names = vec!["UU", "VV", "WW", "DATE", "UU", "VV", "WW", "DATE"];
        if self.has_baseline() {
            names.push("BASELINE");
        }
        names.extend(["SOURCE", "ANTENNA1", "ANTENNA2", "SUBARRAY", "INTTIM"]);
        names
    }

    fn has_baseline(&self) -> bool {
        self.observation.antennas.names.len() <= MOST_ANTENNAS
    }

    fn date(&self) -> String {
        let [year, month, day] = date(self.day as i64);
        format!("{year:04}-{month:02}-{day:02}")
    }

    fn header(&self, polarization_step: i64) -> Result<Vec<u8>> {
        let (joined, first) = (self.joined, &self.bands[0]);
        let field = match &*self.fields {
            [one] => Some(one),
            _ => None,
        };
        let angle = |axis: usize| field.map_or(0.0, |field| field.direction[axis].to_degrees());
        let first_polarization = polarization_code(&joined.polarizations[0])?;
        let axes = [
            ("COMPLEX", 3, 1.0, 1.0),
            (
                "STOKES",
                joined.polarizations.len(),
                first_polarization as f64,
                polarization_step as f64,
            ),
            ("FREQ", first.channels, first.first, first.step),
            ("IF", self.bands.len(), 1.0, 1.0),
            ("RA", 1, angle(0), 1.0),
            ("DEC", 1, angle(1), 1.0),
        ];
        let mut header = Header::default();
        header.is("SIMPLE", true);
        header.card("BITPIX", "-32");
        header.count("NAXIS", axes.len() + 1);
        header.count("NAXIS1", 0);
        for ((_, length, ..), i) in axes.iter().zip(2..) {
            header.count(&format!("NAXIS{i}"), *length);
        }
        let parameters = self.parameters();
        header.is("EXTEND", true);
        header.is("GROUPS", true);
        header.count("PCOUNT", parameters.len());
        header.count("GCOUNT", joined.small.len());
        for ((name, _, value, step), i) in axes.iter().zip(2..) {
            header.text(&format!("CTYPE{i}"), name)?;
            header.number(&format!("CRVAL{i}"), *value);
            header.number(&format!("CDELT{i}"), *step);
            header.number(&format!("CRPIX{i}"), 1.0);
            header.number(&format!("CROTA{i}"), 0.0);
        }
        for (i, name) in parameters.iter().enumerate() {
            let is_first_date = *name == "DATE" && !parameters[..i].contains(name);
            header.text(&format!("PTYPE{}", i + 1), name)?;
            header.number(&format!("PSCAL{}", i + 1), 1.0);
            let zero = if is_first_date { self.day + JULIAN } else { 0.0 };
            header.number(&format!("PZERO{}", i + 1), zero);
        }
        header.number("BSCALE", 1.0);
        header.number("BZERO", 0.0);
        header.text("BUNIT", &joined.unit().to_uppercase())?;
        header.text("OBJECT", field.map_or("MULTI", |field| &field.name))?;
        header.text("TELESCOP", &self.observation.telescope)?;
        header.text("INSTRUME", &self.observation.telescope)?;
        header.text("DATE-OBS", &self.date())?;
        let (frame, epoch) = self.frame()?;
        header.text("RADESYS", frame)?;
        header.number("EPOCH", epoch);
        if let Some(frame) = joined.frequency_frame()? {
            header.text("SPECSYS", frame)?;
        }
        header.text("ORIGIN", "torchvisibility")?;
        Ok(header.end())
    }

    /// The name of the frame of all directions, and its year.
    fn frame(&self) -> Result<(&'static str, f64)> {
        let mut frames = self.fields.iter().map(|field| &*field.frame);
        let first = frames.next().unwrap_or("ICRS");
        if let Some(other) = frames.find(|frame| *frame != first) {
            return Err(unsupported!(
                "the directions are in the frames {first} and {other}, and UVFITS has one for all of them"
            ));
        }
        match first {
            // The standard has capital letters, but pyuvdata writes these and cannot read others.
            "ICRS" => Ok(("icrs", 2000.0)),
            "J2000" => Ok(("fk5", 2000.0)),
            B1950 => Ok(("fk4", 1950.0)),
            frame => Err(unsupported!(
                "new files of UVFITS cannot have directions in the frame {frame:?}"
            )),
        }
    }

    /// The antennas, the frequencies and the fields.
    fn tables(&self) -> Result<Vec<u8>> {
        let bands = &self.bands;
        let Antennas {
            names,
            positions,
            diameters,
            mounts,
        } = &self.observation.antennas;
        let positions = positions.as_chunks::<3>().0;
        let middle = super::middle(positions);
        let sky = Sky::new(self.day * DAY, middle);
        // Between several continents it is deep in the Earth, where other programs believe in no telescope. Files of such
        // arrays count from the centre of the Earth, and so do those that do not know where any antenna is.
        let is_a_place = geodetic(middle)[2] >= -1e4;
        let place = if is_a_place { middle } else { [0.0; 3] };
        let mut header = Header::default();
        header.text("EXTNAME", "AIPS AN")?;
        header.count("EXTVER", 1);
        for (name, value) in ["ARRAYX", "ARRAYY", "ARRAYZ"].into_iter().zip(place) {
            header.number(name, value);
        }
        header.text("FRAME", "ITRF")?;
        header.text("XYZHAND", "RIGHT")?;
        header.text("ARRNAM", &self.observation.telescope)?;
        header.text("RDATE", &self.date())?;
        header.number("GSTIA0", sky.sidereal.rem_euclid(std::f64::consts::TAU).to_degrees());
        header.number("DEGPDY", 360.985_644_973_3);
        header.number("FREQ", bands[0].first);
        // Nobody can tell these without tables of measurements.
        for name in ["POLARX", "POLARY", "UT1UTC"] {
            header.number(name, 0.0);
        }
        let (scale, ahead) = match &*self.observation.time_scale {
            "UTC" => ("UTC", 0.0),
            "TAI" => ("IAT", 37.0),
            scale => return Err(unsupported!("UVFITS counts the time as UTC or TAI, and not as {scale}")),
        };
        header.text("TIMESYS", scale)?;
        header.number("DATUTC", ahead);
        header.number("IATUTC", 37.0);
        header.count("NUMORB", 0);
        header.count("NO_IF", bands.len());
        header.count("NOPCAL", 0);
        header.text("POLTYPE", "")?;
        header.count("FREQID", 1);
        header.is("HASMNT", !mounts.is_empty());
        let count = names.len();
        let mut antennas = Table::new(header, count);
        antennas.texts("ANNAME", 8, names)?;
        // The first axis points to the meridian of the telescope.
        let (sin, cos) = place[1].atan2(place[0]).sin_cos();
        let turned = positions.iter().flat_map(|position| {
            let [x, y, z]: [f64; 3] = std::array::from_fn(|axis| position[axis] - place[axis]);
            [cos * x + sin * y, cos * y - sin * x, z]
        });
        antennas.doubles("STABXYZ", "METERS", turned);
        antennas.nothing("ORBPARM", 'D');
        antennas.whole("NOSTA", 1..=count as i32);
        let mount = |i: usize| {
            let name = mounts.get(i)?;
            MOUNTS.iter().position(|mount| mount == name)
        };
        // The standard has no number for what nobody knows. pyuvdata takes this one.
        let unknown = if mounts.is_empty() { 0 } else { 8 };
        antennas.whole(
            "MNTSTA",
            (0..count).map(|i| mount(i).map_or(unknown, |place| place as i32)),
        );
        antennas.singles("STAXOF", "METERS", vec![0.0; count]);
        if diameters.len() == count {
            antennas.singles("DIAMETER", "METERS", diameters.iter().copied());
        }
        let receptors = receptor_types(self.observation);
        for (i, [kind, angle, terms]) in [["POLTYA", "POLAA", "POLCALA"], ["POLTYB", "POLAB", "POLCALB"]]
            .into_iter()
            .enumerate()
        {
            let letters: Vec<_> = receptors.iter().map(|both| both[i].to_string()).collect();
            antennas.texts(kind, 1, &letters)?;
            antennas.singles(angle, "DEGREES", vec![0.0; count]);
            antennas.nothing(terms, 'E');
        }

        let mut header = Header::default();
        header.text("EXTNAME", "AIPS FQ")?;
        header.count("EXTVER", 1);
        header.count("NO_IF", bands.len());
        let mut frequencies = Table::new(header, 1);
        frequencies.whole("FRQSEL", [1]);
        frequencies.doubles("IF FREQ", "HZ", bands.iter().map(|band| band.first - bands[0].first));
        frequencies.singles("CH WIDTH", "HZ", bands.iter().map(|band| band.step));
        let whole = |band: &Band| band.step.abs() * band.channels as f64;
        frequencies.singles("TOTAL BANDWIDTH", "HZ", bands.iter().map(whole));
        frequencies.whole("SIDEBAND", bands.iter().map(|band| band.step.signum() as i32));

        let mut header = Header::default();
        header.text("EXTNAME", "AIPS SU")?;
        header.count("EXTVER", 1);
        header.count("NO_IF", bands.len());
        header.count("FREQID", 1);
        header.text("VELTYP", "LSR")?;
        header.text("VELDEF", "RADIO")?;
        let (fields, epoch) = (&self.fields, self.frame()?.1);
        let mut sources = Table::new(header, fields.len());
        let nothing = || vec![0.0; fields.len()];
        let of_bands = || vec![0.0; fields.len() * bands.len()];
        sources.whole("ID. NO.", 1..=fields.len() as i32);
        sources.texts(
            "SOURCE",
            16,
            &fields.iter().map(|field| &*field.name).collect::<Vec<_>>(),
        )?;
        sources.whole("QUAL", vec![0; fields.len()]);
        sources.texts("CALCODE", 4, &vec![""; fields.len()])?;
        for name in ["IFLUX", "QFLUX", "UFLUX", "VFLUX"] {
            sources.singles(name, "JY", of_bands());
        }
        sources.doubles("FREQOFF", "HZ", of_bands());
        sources.doubles("BANDWIDTH", "HZ", nothing());
        sources.doubles(
            "RAEPO",
            "DEGREES",
            fields.iter().map(|field| field.direction[0].to_degrees()),
        );
        sources.doubles(
            "DECEPO",
            "DEGREES",
            fields.iter().map(|field| field.direction[1].to_degrees()),
        );
        sources.doubles("EPOCH", "YEARS", vec![epoch; fields.len()]);
        let seen: Vec<_> = fields
            .iter()
            .map(|field| sky.apparent(field.direction, &field.frame).0)
            .collect();
        sources.doubles("RAAPP", "DEGREES", seen.iter().map(|seen| seen[0].to_degrees()));
        sources.doubles("DECAPP", "DEGREES", seen.iter().map(|seen| seen[1].to_degrees()));
        sources.doubles("LSRVEL", "M/SEC", of_bands());
        sources.doubles("RESTFREQ", "HZ", of_bands());
        sources.doubles("PMRA", "DEG/DAY", nothing());
        sources.doubles("PMDEC", "DEG/DAY", nothing());
        Ok([antennas.end()?, frequencies.end()?, sources.end()?].concat())
    }

    /// The bytes of some rows.
    fn groups(&self, range: std::ops::Range<usize>, threads: usize) -> Result<Vec<u8>> {
        let (joined, small) = (self.joined, &self.joined.small);
        let piece = joined.read(range.clone(), threads)?;
        let count = joined.channels * joined.polarizations.len();
        let size = 4 * self.parameters().len() + 12 * count;
        let mut groups = vec![0; range.len() * size];
        let together = (PIECE / size).max(1);
        let parts = groups.chunks_mut(together * size).enumerate().collect();
        pool::run_each(parts, threads, |(part, groups): (usize, &mut [u8])| {
            for (i, group) in groups.chunks_mut(size).enumerate() {
                let row = part * together + i;
                let (parameters, visibilities) = group.split_at_mut(size - 12 * count);
                let numbers = self.numbers(small, range.start + row);
                for (number, out) in numbers.into_iter().zip(parameters.as_chunks_mut::<4>().0) {
                    *out = number.to_be_bytes();
                }
                let own = row * count..(row + 1) * count;
                let vis = &piece.vis.bytes().as_chunks::<8>().0[own.clone()];
                let weights = &piece.weights.bytes().as_chunks::<4>().0[own.clone()];
                let flags = &piece.flags.bytes()[own];
                let out = visibilities.as_chunks_mut::<12>().0;
                for (((out, vis), weight), flag) in out.iter_mut().zip(vis).zip(weights).zip(flags) {
                    let [a, b, c, d, e, f, g, h] = *vis;
                    let [real, imaginary] = [[a, b, c, d], [e, f, g, h]].map(f32::from_ne_bytes);
                    let weight = f32::from_ne_bytes(*weight);
                    // Nobody should use what has a negative weight.
                    let weight = if *flag == 0 { weight } else { -weight.abs() };
                    for (out, number) in out.as_chunks_mut::<4>().0.iter_mut().zip([real, imaginary, weight]) {
                        *out = number.to_be_bytes();
                    }
                }
            }
            Ok::<_, Error>(())
        })?;
        Ok(groups)
    }

    /// The parameters of a row.
    fn numbers(&self, small: &Small, row: usize) -> Vec<f32> {
        let uvw = [0, 1, 2].map(|axis| small.uvw[3 * row + axis] / SPEED_OF_LIGHT);
        let [u, v, w] = uvw;
        let twice = [u, v, w, (small.time[row] - self.day * DAY) / DAY];
        let mut numbers: Vec<_> = twice.iter().map(|&number| number as f32).collect();
        numbers.extend(twice.iter().map(|&number| (number - f64::from(number as f32)) as f32));
        let [first, second] = small.antennas.each_ref().map(|all| all[row] + 1);
        if self.has_baseline() {
            numbers.push((256 * first + second) as f32);
        }
        numbers.extend([small.field[row] + 1, first, second, 1].map(|number| number as f32));
        numbers.push(small.integration_time[row] as f32);
        numbers
    }
}
