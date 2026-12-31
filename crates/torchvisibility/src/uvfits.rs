//! UVFITS: the random groups of FITS, as [AIPS Memo 117](http://www.aips.nrao.edu/aipsmemo.html) uses them.
//!
//! Every group is one row. It starts with some parameters, such as the time and the pair of antennas. Then come its
//! visibilities, and each of them has three numbers: the real part, the imaginary part and the weight.

use std::collections::{BTreeSet, HashMap};
use std::hash::Hash;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::slice;
use std::sync::Arc;

use bolide_base::direct::{LEAST, Loaded};
use bolide_base::slow::{self, Timed};
use bolide_base::{Array, DType, Error, Result, Source, Version, steady};
use bolide_far::{FarFile, Store};
use bolide_gather::{Disk, Kept, Origin};
use casatable::{Rows, Span};
use torchfits::{Fits, Hdu, about};

use crate::error::{damaged, unsupported};
use crate::fits::{Table, count, number, text};
use crate::observation::{
    Antennas, Field, Format, Later, Observation, Part, Quantity, Reader, Selection, filled, frequency_frame, mounts,
};
use crate::sky::Sky;

pub(crate) const SPEED_OF_LIGHT: f64 = 299_792_458.0;
/// The Modified Julian Date 0 as a Julian Date, in which UVFITS counts.
const MJD: f64 = 2_400_000.5;
const DAY: f64 = 86400.0;
/// Bytes of a number, of a visibility with its weight, and of the longest read. Shorter gaps than this are read too.
const NUMBER: usize = 4;
const TRIPLE: usize = 3 * NUMBER;
const LONGEST: usize = 1 << 19;
const GAP: usize = 1 << 14;
/// So many bytes of the file are the work of one thread at a time.
const PART: usize = 1 << 21;
/// The name of a keyword such as PTYPE1 has room for no higher number.
const MOST_PARAMETERS: usize = 999;
/// From here on, the numbers of 32 bits are further apart than a hundredth.
const MOST_WITH_ARRAY: f64 = 131_072.0;
/// The number of an array that is the only one, whatever the file says.
const ONLY: i64 = 1;
/// What we need of each table.
const ANTENNAS: [&str; 5] = ["NOSTA", "ANNAME", "STABXYZ", "DIAMETER", "MNTSTA"];
/// What the numbers in MNTSTA mean. pyuvdata has added the last two.
pub(crate) const MOUNTS: [&str; 8] = [
    "ALT-AZ",
    "EQUATORIAL",
    "ORBITING",
    "X-Y",
    "ALT-AZ+NASMYTH-R",
    "ALT-AZ+NASMYTH-L",
    "PHASED",
    "FIXED",
];
const FREQUENCIES: [&str; 4] = ["FRQSEL", "IF FREQ", "CH WIDTH", "SIDEBAND"];
const SOURCES: [&str; 5] = ["ID. NO.", "SOURCE", "RAEPO", "DECEPO", "EPOCH"];

pub fn open(path: &Path) -> Result<Observation> {
    let once = || {
        let fits = Fits::open_path(path)?;
        fits.make(|fits| {
            // The visibilities are not read from the memory in which a packed file is.
            let file = fits.file().filter(|_| !fits.is_packed());
            let file = file.ok_or_else(|| unsupported!("this file is packed as a whole. Unpack it first"))?;
            let main = fits.hdu(0, "")?;
            read(path, &main, fits, Place::near(Disk::from(file.clone()), &main)?)
        })
        .map_err(|error| error.at(path.display()))
    };
    Ok(steady::steady_by(once, |(_, print)| *print)?.0)
}

/// Every FITS file consists of blocks with so many bytes, and those of a header have cards with so many.
pub(crate) const BLOCK: u64 = 2880;
pub(crate) const CARD: usize = 80;
/// So much of a far file comes with its size, and so much of what follows the visibilities.
const FIRST: u64 = 1 << 16;
const REST: u64 = 1 << 20;
/// No header has so many bytes.
const LONGEST_HEADER: usize = 1 << 24;

/// Open what a store has, if that is a file in FITS.
pub fn open_from(store: Arc<dyn Store>, name: &Path) -> Result<Option<Observation>> {
    // Whoever cannot read this has something else, or nothing.
    let Ok(file) = FarFile::open_with(store, FIRST) else {
        return Ok(None);
    };
    let mut start = [0; START.len()];
    if file.size() < BLOCK || file.read_at(&mut start, 0).is_err() || start != *START {
        return Ok(None);
    }
    let read = || {
        let main = Fits::from_bytes(Arc::new(header(&file, 0)?))?.0.hdu(0, "")?;
        let tables = tables(&file, main.data.end)?;
        read(name, &main, &tables, Place::Far(Arc::new(Timed(file))))
    };
    read()
        .map(|(observation, _)| Some(observation))
        .map_err(|error| error.at(name.display()))
}

/// How every file in FITS begins.
pub const START: &[u8; 9] = b"SIMPLE  =";

/// The blocks of the header that begins at this byte.
fn header(file: &FarFile, start: u64) -> Result<Vec<u8>> {
    let mut header = Vec::new();
    while header.len() < LONGEST_HEADER {
        let at = header.len();
        header.resize(at + BLOCK as usize, 0);
        file.read_at(&mut header[at..], start + at as u64)?;
        if header[at..].chunks(CARD).any(|card| card.trim_ascii_end() == b"END") {
            return Ok(header);
        }
    }
    Err(damaged!("the header at byte {start} has no end"))
}

/// A file in memory with nothing but the tables that we need, behind an empty first part.
fn tables(file: &FarFile, mut start: u64) -> Result<Fits> {
    let cards = [
        "SIMPLE  =                    T",
        "BITPIX  =                    8",
        "NAXIS   =                    0",
        "EXTEND  =                    T",
        "END",
    ];
    let empty = cards.iter().map(|card| format!("{card:CARD$}")).collect::<String>();
    let empty = format!("{empty:0$}", BLOCK as usize).into_bytes();
    let mut all = empty.clone();
    file.prepare(start..start.saturating_add(REST).min(file.size()));
    while start < file.size() {
        let header = header(file, start)?;
        let table = Fits::from_bytes(Arc::new([&empty[..], &header].concat()))?
            .0
            .hdu(1, "")?;
        let end = table.data.end - table.data.start + start + header.len() as u64;
        if end > file.size() {
            return Err(damaged!("the table at byte {start} is cut off"));
        }
        if matches!(
            text(&table, "EXTNAME").as_deref(),
            Some("AIPS AN" | "AIPS FQ" | "AIPS SU")
        ) {
            all.extend(header.iter());
            all.extend(file.read_range(start + header.len() as u64..end)?);
        }
        start = end;
    }
    Ok(Fits::from_bytes(Arc::new(all))?.0)
}

/// Read everything but the visibilities, and make a number of it for [`steady`](steady::steady_by). `fits` has the
/// tables.
fn read(path: &Path, main: &Hdu, fits: &Fits, file: Place) -> Result<(Observation, u64)> {
    if about::kind(main) != "RANDOM_GROUPS" {
        return Err(unsupported!("this FITS file has no random groups, so it is no UVFITS"));
    }
    let groups = Groups::new(file, main)?;
    let (mut antennas, mut frequencies, mut sources) = (Vec::new(), None, None);
    for i in 1..fits.count()? as i64 {
        let hdu = fits.hdu(i, "")?;
        match text(&hdu, "EXTNAME").as_deref() {
            Some("AIPS AN") => antennas.push((Table::read(fits, i, &ANTENNAS)?, hdu)),
            Some("AIPS FQ") => frequencies = Some(Table::read(fits, i, &FREQUENCIES)?),
            Some("AIPS SU") => sources = Some(Table::read(fits, i, &SOURCES)?),
            _ => {}
        }
    }
    let header = antennas.first().map(|(_, header)| &**header);
    let time_scale = |header| text(header, "TIMESYS").or(text(header, "TIMSYS"));
    if (antennas.iter()).any(|(_, other)| Some(time_scale(other)) != header.map(time_scale)) {
        return Err(unsupported!("the arrays of antennas have different time scales"));
    }
    let has_any = |names: [&str; 2]| names.iter().any(|name| groups.parameter(name).is_some());
    if antennas.len() > 1 && !has_any(["SUBARRAY", "BASELINE"]) {
        return Err(damaged!("rows do not say which array of antennas they have"));
    }
    let fields = fields(main, sources.as_ref())?;
    let places = |numbers: &[f64]| (numbers.iter().map(|&number| number as i64).zip(0..)).collect();
    let print = steady::print(&(groups.file.print(), &antennas, &frequencies, &sources));
    let (all, numbers) = match antennas.len() {
        0 if !groups.is_alone => return Err(damaged!("there is no table AIPS AN with the antennas")),
        0 if !has_any(["ANTENNA1", "BASELINE"]) => return Err(damaged!("nothing says which antennas there are")),
        0 => antennas_of_rows(&groups)?,
        _ => all_antennas(&antennas, false)?,
    };
    // Before SPECSYS there was a number for the velocities: 3 for the observer, and 256 more for one of two formulas. The
    // others say nothing about frequencies, which are often still those of the observer.
    let is_of_observer = || Ok::<_, Error>(number(main, "VELREF")?.is_some_and(|number| number % 256.0 == 3.0));
    let frame_name = match text(main, "SPECSYS") {
        None if is_of_observer()? => "TOPOCENT".to_owned(),
        name => name.unwrap_or_default(),
    };
    let common = Arc::new(Common {
        antennas: numbers,
        has_arrays: antennas.len() > 1,
        sources: match &sources {
            Some(table) => places(&table.expect("ID. NO.", 1)?),
            None => HashMap::new(),
        },
        fields: Arc::new(fields.into()),
        path: path.to_owned(),
        frequency_frame: frequency_frame(&frame_name),
        groups,
    });
    let mut observation = Observation {
        path: path.to_owned(),
        format: Format::Uvfits.name(),
        telescope: text(main, "TELESCOP")
            .or(header.and_then(|header| text(header, "ARRNAM")))
            .unwrap_or_default(),
        antennas: all,
        fields: common.fields.clone(),
        scan_names: Vec::new(),
        time_scale: match header.and_then(time_scale).or(time_scale(main)).as_deref() {
            Some("IAT" | "TAI") => "TAI",
            Some(scale) => scale,
            None => "UTC",
        }
        .to_owned(),
        parts: parts(frequencies.as_ref(), &common)?,
    };
    let is_silent =
        |(_, header): &(_, Arc<Hdu>)| Ok::<_, Error>(text(header, "XYZHAND").is_none() && centre(header)? == [0.0; 3]);
    let are_silent = antennas.iter().map(is_silent).collect::<Result<Vec<_>>>()?;
    if !are_silent.is_empty() && are_silent.iter().all(|&is_silent| is_silent) && is_mirrored(&observation)? {
        (observation.antennas, _) = all_antennas(&antennas, true)?;
    }
    Ok((observation, print))
}

/// The places of antennas in our list, by the numbers that the file has for their array and for themselves.
type Numbers = HashMap<(i64, i64), i32>;

/// The antennas of all arrays in one list, and their places there. Positions can be `mirrored` in a file that does not say
/// so.
fn all_antennas(tables: &[(Table, Arc<Hdu>)], mirrored: bool) -> Result<(Antennas, Numbers)> {
    let (mut all, mut known, mut places) = (Vec::new(), HashMap::<_, Vec<i32>>::new(), Numbers::new());
    for (i, (table, header)) in tables.iter().enumerate() {
        let array = match tables {
            [_] => ONLY,
            _ => number(header, "EXTVER")?.map_or(i as i64 + 1, |number| number as i64),
        };
        let (names, positions, mounts) = (
            table.texts("ANNAME")?,
            positions(header, table, mirrored)?,
            mounts_of(header, table)?,
        );
        let diameters = table.numbers("DIAMETER")?.filter(|(_, count)| *count == 1);
        let diameters = diameters.map(|(numbers, _)| numbers).unwrap_or_default();
        // Most antennas are in several arrays, and are only once in the list. If an array has two that are the same in
        // everything, so has the list.
        let mut mine = HashMap::<_, usize>::new();
        let antennas = names.into_iter().zip(positions.as_chunks::<3>().0).enumerate();
        for ((i, (name, position)), number) in antennas.zip(table.expect("NOSTA", 1)?) {
            let (diameter, mount) = (diameters.get(i).copied(), mounts.get(i).cloned());
            let same = (
                name.clone(),
                position.map(f64::to_bits),
                diameter.map(f64::to_bits),
                mount.clone(),
            );
            let count = mine.entry(same.clone()).or_default();
            let same = known.entry(same).or_default();
            if *count == same.len() {
                same.push(i32::try_from(all.len()).map_err(|_| damaged!("there are too many antennas"))?);
                all.push((name, *position, diameter, mount.unwrap_or_default()));
            }
            if places.insert((array, number as i64), same[*count]).is_some() && tables.len() > 1 {
                return Err(damaged!("the array {array} has the antenna {number} twice"));
            }
            *count += 1;
        }
    }
    // Some arrays may not say how large their antennas are.
    let diameters: Option<Vec<_>> = all.iter().map(|antenna| antenna.2).collect();
    let antennas = Antennas {
        positions: all.iter().flat_map(|antenna| antenna.1).collect(),
        diameters: diameters.unwrap_or_default(),
        mounts: mounts(all.iter().map(|antenna| &antenna.3)),
        names: all.into_iter().map(|antenna| antenna.0).collect(),
    };
    Ok((antennas, places))
}

/// GILDAS writes files without any tables. Then nobody knows more about the antennas than their numbers in the rows.
fn antennas_of_rows(groups: &Groups) -> Result<(Antennas, Numbers)> {
    let numbers = groups.file.steady(|file| {
        let mut numbers = BTreeSet::new();
        let (rows, bytes) = (Rows::Range(0..groups.count), 0..groups.parameters.len() * NUMBER);
        let read = groups.visit(file, &rows, bytes, &mut [].iter(), |_, group| {
            let (first, second) = groups.pair(group);
            numbers.extend([first, second]);
            Ok(())
        });
        file.check()?;
        read.map(|()| numbers)
    })?;
    let antennas = Antennas {
        names: numbers.iter().map(i64::to_string).collect(),
        positions: vec![f64::NAN; 3 * numbers.len()],
        ..Antennas::default()
    };
    Ok((
        antennas,
        numbers.into_iter().map(|number| (ONLY, number)).zip(0..).collect(),
    ))
}

/// So many rows say whether the positions of antennas are mirrored: some next to each other, at a few times.
const WITNESSES: u64 = 8;
const TIMES: u64 = 4;

/// Old files of VLBI count the second axis of positions to the west, and do not say so. But uvw is the difference of two
/// positions as the source sees it, so it fits only one of both ways. If it fits neither, the positions stay as they are.
fn is_mirrored(observation: &Observation) -> Result<bool> {
    let fields = observation.fields.get()?;
    let Some(part) = observation.parts.first().filter(|part| part.rows > 0) else {
        return Ok(false);
    };
    // In a short file, some of them are the same.
    let rows = (0..TIMES).flat_map(|i| (0..WITNESSES).map(move |next| i * part.rows / TIMES + next));
    let rows: Vec<u64> = rows.filter(|&row| row < part.rows).collect();
    let selection = Selection {
        rows: Rows::List(rows.into()),
        channels: Span::first(1),
        polarizations: Span::first(1),
        data: 0,
    };
    let quantities = [
        (Quantity::Uvw, DType::Float64),
        (Quantity::Time, DType::Float64),
        (Quantity::Antenna1, DType::Int32),
        (Quantity::Antenna2, DType::Int32),
        (Quantity::Field, DType::Int32),
    ];
    if !quantities.iter().all(|(quantity, _)| part.has(*quantity, 0)) {
        return Ok(false);
    }
    let arrays = quantities.map(|(quantity, dtype)| Array::new(dtype, &part.shape(quantity, &selection)));
    let mut arrays = arrays.into_iter().collect::<Result<Vec<_>>>()?;
    let outputs = quantities.iter().zip(&mut arrays);
    let outputs = outputs.map(|((quantity, dtype), array)| (*quantity, *dtype, array.bytes_mut()));
    part.read(&selection, outputs.collect(), 1)?;
    let [uvw, times, first, second, field] = &arrays[..] else {
        unreachable!("there are as many as quantities")
    };
    let positions = observation.antennas.positions.as_chunks::<3>().0;
    let (uvw, times) = (uvw.numbers::<f64>().as_chunks::<3>().0, times.numbers::<f64>());
    // Files do not agree from which antenna to which one uvw goes, so there are two signs for both ways.
    let (mut length, mut errors) = (0.0, [[0.0; 2]; 2]);
    for (i, (&[u, v, _], &time)) in uvw.iter().zip(times).enumerate() {
        let [first, second, field] = [first, second, field].map(|all| all.numbers::<i32>()[i] as usize);
        let (Some(a), Some(b), Some(field)) = (positions.get(first), positions.get(second), fields.get(field)) else {
            return Ok(false);
        };
        let sky = Sky::new(time, [0.0; 3]);
        let ([longitude, latitude], _) = sky.apparent(field.direction, &field.frame);
        let ((sin, cos), (up, along)) = ((sky.sidereal - longitude).sin_cos(), latitude.sin_cos());
        length += u * u + v * v;
        for (errors, hand) in errors.iter_mut().zip([1.0, -1.0]) {
            let [x, y, z] = [a[0] - b[0], hand * (a[1] - b[1]), a[2] - b[2]];
            let (east, north) = (sin * x + cos * y, up * (sin * y - cos * x) + along * z);
            for (error, sign) in errors.iter_mut().zip([1.0, -1.0]) {
                *error += (sign * east - u).powi(2) + (sign * north - v).powi(2);
            }
        }
    }
    let [as_it_is, mirrored] = errors.map(|[one, other]| f64::min(one, other));
    Ok(mirrored < length / 25.0 && mirrored < as_it_is / 25.0)
}

/// From where a table counts the positions of its antennas.
fn centre(header: &Hdu) -> Result<[f64; 3]> {
    let mut centre = [0.0; 3];
    for (value, name) in centre.iter_mut().zip(["ARRAYX", "ARRAYY", "ARRAYZ"]) {
        *value = number(header, name)?.unwrap_or(0.0);
    }
    Ok(centre)
}

/// Metres from the centre of the Earth.
fn positions(header: &Hdu, table: &Table, mirrored: bool) -> Result<Vec<f64>> {
    let mut positions = table.expect("STABXYZ", 3)?;
    let centre = centre(header)?;
    let is_left = text(header, "XYZHAND").as_deref() == Some("LEFT");
    if is_left && centre != [0.0; 3] {
        return Err(unsupported!(
            "the positions of the antennas are left-handed, around a centre of their own"
        ));
    }
    if is_left || mirrored {
        positions
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .for_each(|[_, y, _]| *y = -*y);
    }
    let [x, y, z] = centre;
    if centre == [0.0; 3] {
        return Ok(positions);
    }
    // They count from the centre of the array, and the first axis points to the meridian there.
    let (sin, cos) = y.atan2(x).sin_cos();
    let turn = |&[a, b, c]: &[f64; 3]| [x + cos * a - sin * b, y + sin * a + cos * b, z + c];
    Ok(positions.as_chunks().0.iter().flat_map(turn).collect())
}

fn mounts_of(header: &Hdu, table: &Table) -> Result<Vec<String>> {
    // pyuvdata writes a zero for what it does not know, and says so here.
    let is_known = header.value(b"HASMNT").is_none_or(|value| value.trim_ascii() != b"F");
    let numbers = table.numbers("MNTSTA")?.filter(|(_, count)| is_known && *count == 1);
    let name = |&number: &f64| MOUNTS.iter().zip(0..).find(|(_, i)| f64::from(*i) == number);
    let numbers = numbers.map(|(numbers, _)| numbers).unwrap_or_default();
    Ok(mounts(
        numbers.iter().map(|number| name(number).map_or("", |(name, _)| name)),
    ))
}

fn fields(main: &Hdu, sources: Option<&Table>) -> Result<Vec<Field>> {
    let name = text(main, "RADESYS").or(text(main, "RADECSYS"));
    // Without a name, the FITS standard goes by the year, and takes ICRS for files that do not say anything.
    let frame = |epoch: Option<f64>| match (name.as_deref(), epoch) {
        (Some(name), epoch) => crate::observation::frame(name, epoch),
        (None, None) => "ICRS".to_owned(),
        (None, Some(..=0.0)) => String::new(),
        (None, Some(..1984.0)) => crate::observation::frame("FK4", epoch),
        (None, Some(_)) => crate::observation::frame("FK5", epoch),
    };
    if let Some(table) = sources {
        let (names, epochs) = (table.texts("SOURCE")?, table.numbers("EPOCH")?);
        let (longitudes, latitudes) = (table.expect("RAEPO", 1)?, table.expect("DECEPO", 1)?);
        let field = |(i, name): (usize, String)| Field {
            name,
            direction: [longitudes[i].to_radians(), latitudes[i].to_radians()],
            frame: frame(epochs.as_ref().and_then(|(epochs, _)| epochs.get(i).copied())),
            motion: None,
        };
        return Ok(names.into_iter().enumerate().map(field).collect());
    }
    let angle = |name| {
        let axis = (1..=main.axes.len()).find(|i| text(main, &format!("CTYPE{i}")).as_deref() == Some(name));
        let axis = axis.ok_or_else(|| damaged!("there is no axis {name}"))?;
        Ok::<_, Error>(number(main, &format!("CRVAL{axis}"))?.unwrap_or(0.0).to_radians())
    };
    Ok(vec![Field {
        name: text(main, "OBJECT").unwrap_or_default(),
        direction: [angle("RA")?, angle("DEC")?],
        frame: frame(number(main, "EPOCH")?.or(number(main, "EQUINOX")?)),
        motion: None,
    }])
}

/// One part for each band, which UVFITS calls an IF, and for each setup of frequencies.
fn parts(table: Option<&Table>, common: &Arc<Common>) -> Result<Vec<Arc<Part>>> {
    let groups = &common.groups;
    let (channels, bands) = (&groups.channels, &groups.bands);
    let stokes = (0..groups.polarizations.length).map(|i| polarization(groups.polarizations.value(i)));
    let polarizations = stokes.collect::<Result<Vec<_>>>()?;
    let part = |rows, band: usize, offset, width| {
        Arc::new(Part {
            path: common.path.clone(),
            frequency_frame: common.frequency_frame.clone(),
            frequencies: (0..channels.length).map(|i| channels.at(i, width) + offset).collect(),
            channel_widths: vec![width; channels.length],
            polarizations: polarizations.clone(),
            mixed_polarizations: Vec::new(),
            data: vec!["DATA".to_owned()],
            rows: Rows::len(&rows) as u64,
            fields: common.fields.clone(),
            reader: Arc::new(Band {
                common: common.clone(),
                rows,
                start: band * bands.step,
            }),
        })
    };
    let all = Rows::Range(0..groups.count);
    let Some(table) = table else {
        if bands.length > 1 {
            return Err(damaged!(
                "there is no table AIPS FQ with the frequencies of the {} bands",
                bands.length
            ));
        }
        return Ok(vec![part(all, 0, 0.0, channels.width)]);
    };
    let (offsets, widths) = (
        table.expect("IF FREQ", bands.length)?,
        table.expect("CH WIDTH", bands.length)?,
    );
    if let Some((sides, _)) = table.numbers("SIDEBAND")?
        && sides
            .iter()
            .zip(&widths)
            .any(|(&side, &width)| side < 0.0 && width > 0.0)
    {
        return Err(unsupported!(
            "the frequencies of a lower sideband can be read in two ways"
        ));
    }
    let setups = table.expect("FRQSEL", 1)?;
    let mut parts = Vec::new();
    for (i, setup) in setups.iter().enumerate() {
        let rows = match groups.parameter("FREQSEL") {
            Some(_) if setups.len() > 1 => groups.rows_where("FREQSEL", *setup)?,
            None if setups.len() > 1 => return Err(damaged!("rows do not say which frequencies they have")),
            _ => all.clone(),
        };
        if rows.is_empty() && groups.count > 0 {
            continue;
        }
        for band in 0..bands.length {
            let (offset, width) = (offsets[i * bands.length + band], widths[i * bands.length + band]);
            // The table has the width with fewer digits than the header.
            let is_same = width as f32 == channels.width as f32;
            let width = if is_same { channels.width } else { width };
            parts.push(part(rows.clone(), band, offset, width));
        }
    }
    Ok(parts)
}

/// By the numbers 1 to 4, and then -1 to -8.
const POLARIZATIONS: [&str; 12] = ["I", "Q", "U", "V", "RR", "LL", "RL", "LR", "XX", "YY", "XY", "YX"];

pub fn polarization(code: f64) -> Result<String> {
    let place = match code as i64 {
        code @ 1..=4 => code - 1,
        code @ -8..=-1 => 3 - code,
        _ => return Err(unsupported!("there is no polarization with the number {code}")),
    };
    Ok(POLARIZATIONS[place as usize].to_owned())
}

/// The number of a polarization.
pub fn polarization_code(name: &str) -> Result<i64> {
    match POLARIZATIONS.iter().position(|known| *known == name) {
        Some(place @ 0..4) => Ok(place as i64 + 1),
        Some(place) => Ok(3 - place as i64),
        None => Err(unsupported!("only Measurement Sets have the polarization {name}")),
    }
}

/// What all parts of a file share.
struct Common {
    path: PathBuf,
    fields: Arc<Later<Vec<Field>>>,
    groups: Groups,
    frequency_frame: String,
    antennas: Numbers,
    /// Whether there are several arrays. Otherwise nobody asks which one a row has.
    has_arrays: bool,
    /// The places of the sources, by their numbers.
    sources: HashMap<i64, i32>,
}

/// An axis of the visibilities in a group.
struct Axis {
    length: usize,
    /// Bytes from one place to the next.
    step: usize,
    /// The number of the place, counted from 1, that has this value.
    reference: f64,
    value: f64,
    width: f64,
}

impl Axis {
    fn at(&self, i: usize, width: f64) -> f64 {
        self.value + (i as f64 + 1.0 - self.reference) * width
    }

    fn value(&self, i: usize) -> f64 {
        self.at(i, self.width)
    }
}

/// A parameter in front of the visibilities: its value is `zero + scale * x`.
struct Parameter {
    name: String,
    scale: f64,
    zero: f64,
}

/// The file with the visibilities.
enum Place {
    Near {
        file: Kept,
        size: u64,
        /// Where the header ends, and a number for it.
        start: u64,
        header: u64,
        /// The version of the file in which everything was found, if the next change gives it another one.
        version: Option<Version>,
    },
    /// It stays as it is for as long as it is open.
    Far(Arc<Timed<FarFile>>),
}

impl Place {
    fn near(file: Disk, main: &Hdu) -> Result<Place> {
        let start = main.data.start;
        Ok(Place::Near {
            version: (!file.file().is_fresh()).then(|| file.file().opened()),
            header: steady::print(&file.read_range(0..start)?),
            start,
            size: file.size(),
            file: Kept::new(file),
        })
    }

    /// A number for the header.
    fn print(&self) -> u64 {
        match self {
            Place::Near { header, .. } => *header,
            Place::Far(_) => 0,
        }
    }

    fn size(&self) -> u64 {
        match self {
            Place::Near { size, .. } => *size,
            Place::Far(file) => file.size(),
        }
    }

    /// Make something of the file, and make it again if another program writes to the file meanwhile. The last thing
    /// that `work` does with it is to [`check`](Origin::check) it.
    fn steady<T: Hash>(&self, mut work: impl FnMut(&dyn Origin) -> Result<T>) -> Result<T> {
        match self {
            Place::Near { file, .. } => file.steady(|file| {
                self.check(file)?;
                work(&**file)
            }),
            Place::Far(file) => {
                // Then whatever reads asks for its next parts as well.
                slow::expect_very_slow();
                work(&**file)
            }
        }
    }

    /// Whether the groups of a later version of the file are what they were.
    fn check(&self, file: &Disk) -> Result<()> {
        match self {
            Place::Near { version, .. } if *version == Some(file.file().opened()) => Ok(()),
            Place::Near { start, header, .. } if steady::print(&file.read_range(0..*start)?) != *header => {
                Err(Error::File(
                    "another program has written other things to the file since it was opened. Open it again".into(),
                ))
            }
            _ => Ok(()),
        }
    }
}

struct Groups {
    file: Place,
    start: u64,
    count: u64,
    /// Bytes of a group.
    size: usize,
    parameters: Vec<Parameter>,
    channels: Axis,
    polarizations: Axis,
    bands: Axis,
    /// Whether the file ends with them. One that is cut off somewhere in its tables does not.
    is_alone: bool,
}

impl Groups {
    fn new(file: Place, main: &Hdu) -> Result<Groups> {
        if main.bitpix != -32 {
            return Err(unsupported!(
                "the visibilities are not written as numbers of 32 bits with a decimal point"
            ));
        }
        if number(main, "BSCALE")?.is_some_and(|scale| scale != 1.0) || number(main, "BZERO")?.unwrap_or(0.0) != 0.0 {
            return Err(unsupported!("the visibilities are scaled"));
        }
        let (mut parameters, there) = (Vec::new(), count(main, "PCOUNT")?);
        if there > MOST_PARAMETERS {
            return Err(damaged!("a group cannot have {there} parameters"));
        }
        for i in 1..=there {
            let name = text(main, &format!("PTYPE{i}")).unwrap_or_default();
            parameters.push(Parameter {
                // Some writers mark a name that is there for the second time.
                name: name.trim_start_matches('_').to_owned(),
                scale: number(main, &format!("PSCAL{i}"))?.unwrap_or(1.0),
                zero: number(main, &format!("PZERO{i}"))?.unwrap_or(0.0),
            });
        }
        let too_large = || damaged!("the header claims more data than any file has");
        let (mut found, mut step) = (HashMap::new(), NUMBER);
        for (i, &length) in main.axes.iter().enumerate().skip(1) {
            let length = usize::try_from(length).map_err(|_| too_large())?;
            if length == 0 {
                return Err(damaged!("there are no visibilities, because axis {} is empty", i + 1));
            }
            let number = |name| number(main, &format!("{name}{}", i + 1));
            let name = text(main, &format!("CTYPE{}", i + 1)).unwrap_or_default();
            let axis = Axis {
                length,
                step,
                reference: number("CRPIX")?.unwrap_or(1.0),
                value: number("CRVAL")?.unwrap_or(0.0),
                width: number("CDELT")?.unwrap_or(1.0),
            };
            match &*name {
                "COMPLEX" if length != 3 || step != NUMBER => {
                    return Err(unsupported!(
                        "the parts and the weight of a visibility are not next to each other"
                    ));
                }
                "COMPLEX" | "STOKES" | "FREQ" | "IF" => _ = found.insert(name, axis),
                _ if length > 1 => return Err(unsupported!("there is an axis {name:?} with {length} values")),
                _ => {}
            }
            step = step.checked_mul(length).ok_or_else(too_large)?;
        }
        let (start, count) = (main.data.start, count(main, "GCOUNT")? as u64);
        let size = step.checked_add(parameters.len() * NUMBER).ok_or_else(too_large)?;
        let end = (size as u64)
            .checked_mul(count)
            .and_then(|size| size.checked_add(start));
        let end = end.ok_or_else(too_large)?;
        if end > file.size() {
            return Err(damaged!("the data after byte {start} are cut off"));
        }
        let mut axis = |name: &str| found.remove(name).ok_or_else(|| damaged!("there is no axis {name}"));
        axis("COMPLEX")?;
        let one = Axis {
            length: 1,
            step: 0,
            reference: 1.0,
            value: 1.0,
            width: 1.0,
        };
        Ok(Groups {
            start,
            count,
            size,
            parameters,
            channels: axis("FREQ")?,
            polarizations: axis("STOKES")?,
            bands: axis("IF").unwrap_or(one),
            is_alone: end.checked_next_multiple_of(BLOCK) == Some(file.size()),
            file,
        })
    }

    /// The place of a parameter. Some names have an ending that names a projection.
    fn parameter(&self, name: &str) -> Option<usize> {
        self.parameters.iter().position(|parameter| parameter.name == name)
    }

    /// The value of a parameter in one group. What is there several times is added up, because one number of 32 bits is
    /// too short for a time.
    fn value(&self, group: &[u8], name: &str) -> f64 {
        let numbers = group.as_chunks().0.iter().zip(&self.parameters);
        let same = numbers.filter(|(_, parameter)| parameter.name == name);
        // The large numbers go first, so that no digits of the small ones get lost.
        let zero = if name == "DATE" { -MJD } else { 0.0 };
        let zero = self
            .parameters
            .iter()
            .filter(|other| other.name == name)
            .fold(zero, |sum, other| sum + other.zero);
        same.fold(zero, |sum, (&bytes, parameter)| {
            sum + parameter.scale * f64::from(f32::from_be_bytes(bytes))
        })
    }

    /// The numbers of the two antennas.
    fn pair(&self, group: &[u8]) -> (i64, i64) {
        if self.parameter("ANTENNA1").is_some() && self.parameter("ANTENNA2").is_some() {
            let number = |name| self.value(group, name) as i64;
            return (number("ANTENNA1"), number("ANTENNA2"));
        }
        let pair = self.value(group, "BASELINE") as i64;
        // The second way is for more than 255 antennas, and comes from MIRIAD.
        match pair.checked_sub(1 << 16) {
            Some(pair) if pair >= 0 => (pair / 2048, pair % 2048),
            _ => (pair / 256, pair % 256),
        }
    }

    /// The rows in which a parameter has this value.
    fn rows_where(&self, name: &str, wanted: f64) -> Result<Rows<'static>> {
        let rows = self.file.steady(|file| {
            let (mut rows, bytes) = (Vec::new(), 0..self.parameters.len() * NUMBER);
            let read = self.visit(
                file,
                &Rows::Range(0..self.count),
                bytes,
                &mut [].iter(),
                |row, group| {
                    if self.value(group, name) == wanted {
                        rows.push(row as u64);
                    }
                    Ok(())
                },
            );
            file.check()?;
            read.map(|()| rows)
        })?;
        Ok(Rows::List(rows.into()))
    }

    /// Ask the system for the groups of these rows.
    fn ask(&self, file: &dyn Origin, rows: &Rows) {
        for (first, n) in rows.runs() {
            let start = self.start + first * self.size as u64;
            file.prepare(start..start + (n * self.size) as u64);
        }
    }

    /// The reads for these bytes of the groups of some rows. Each brings one group or many, with what is between them.
    fn reads(&self, rows: &Rows, bytes: Range<usize>) -> impl Iterator<Item = Range<u64>> {
        let length = bytes.len();
        // It takes less time to read a short gap than to go to its other end.
        let together = if self.size - length <= GAP {
            (LONGEST / self.size).max(1)
        } else {
            1
        };
        rows.runs().flat_map(move |(first, n)| {
            (0..n).step_by(together).map(move |done| {
                let start = self.start + (first + done as u64) * self.size as u64 + bytes.start as u64;
                start..start + ((together.min(n - done) - 1) * self.size + length) as u64
            })
        })
    }

    /// Call `work` for every row, with its place in `rows` and with these bytes of its group. They come from the first
    /// ones that are `loaded`, or else from the file, which somebody has to [`check`](Origin::check) then.
    fn visit(
        &self,
        file: &dyn Origin,
        rows: &Rows,
        bytes: Range<usize>,
        loaded: &mut slice::Iter<Loaded>,
        mut work: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let (length, mut place, mut buffer) = (bytes.len(), 0, Vec::new());
        for range in self.reads(rows, bytes) {
            let bytes = match loaded.next() {
                Some(loaded) => loaded.bytes(),
                None => {
                    buffer.resize((range.end - range.start) as usize, 0);
                    file.read_once(&mut buffer, range.start)?;
                    &buffer
                }
            };
            for group in bytes.chunks(self.size) {
                work(place, &group[..length])?;
                place += 1;
            }
        }
        Ok(())
    }
}

/// The rows and the band of a part.
struct Band {
    common: Arc<Common>,
    rows: Rows<'static>,
    /// Bytes from the first visibility of a group to the first one of this band.
    start: usize,
}

impl Reader for Band {
    fn has(&self, quantity: Quantity, _data: usize) -> bool {
        let groups = &self.common.groups;
        match quantity {
            Quantity::Scan => false,
            Quantity::IntegrationTime => groups.parameter("INTTIM").is_some(),
            Quantity::Uvw => groups.uvw_names().is_some(),
            _ => true,
        }
    }

    fn dtype(&self, quantity: Quantity, _data: usize) -> DType {
        match quantity {
            Quantity::Vis => DType::Complex64,
            Quantity::Flags => DType::Bool,
            Quantity::Weights => DType::Float32,
            Quantity::Uvw | Quantity::Time | Quantity::IntegrationTime | Quantity::Direction => DType::Float64,
            Quantity::Antenna1 | Quantity::Antenna2 | Quantity::Field | Quantity::Scan => DType::Int32,
        }
    }

    fn read(&self, selection: &Selection, mut outputs: Vec<(Quantity, &mut [u8])>, threads: usize) -> Result<()> {
        let once = |file: &dyn Origin| {
            let all = outputs.iter_mut().map(|(quantity, out)| (*quantity, &mut **out));
            self.read_once(file, selection, all, threads)?;
            Ok(filled(&outputs))
        };
        self.common.groups.file.steady(once).map(drop)
    }
}

impl Band {
    fn read_once<'a>(
        &self,
        file: &dyn Origin,
        selection: &Selection,
        outputs: impl Iterator<Item = (Quantity, &'a mut [u8])>,
        threads: usize,
    ) -> Result<()> {
        let groups = &self.common.groups;
        let rows = selection.rows.among(&self.rows);
        let places = Places::new(groups, self.start, selection);
        // Every thread takes some rows of every output.
        let step = (PART / groups.size).clamp(1, rows.len());
        let mut parts: Vec<_> = (0..rows.len().div_ceil(step))
            .map(|i| (i * step..rows.len().min((i + 1) * step), Vec::new()))
            .collect();
        for (quantity, out) in outputs {
            let row_bytes = out.len() / rows.len();
            if row_bytes > 0 {
                for ((_, outs), out) in parts.iter_mut().zip(out.chunks_mut(step * row_bytes)) {
                    outs.push((quantity, row_bytes, out));
                }
            }
        }
        let numbers: Vec<_> = parts.iter().map(|(part, _)| part.clone()).collect();
        let (parameters, visibilities) = self.wanted(&parts[0].1, &places);
        let wanted = [parameters, visibilities];
        if rows.len() as u64 * wanted.iter().map(|bytes| bytes.len() as u64).sum::<u64>() >= LEAST {
            let ranges = numbers.iter().map(|part| {
                let rows = rows.part(part.clone());
                let reads = wanted.iter().filter(|bytes| !bytes.is_empty());
                reads.flat_map(|bytes| groups.reads(&rows, bytes.clone())).collect()
            });
            let ranges: Vec<Vec<_>> = ranges.collect();
            if let Some(way) = file.way(&bolide_gather::in_order(ranges.concat())) {
                let jobs = parts.into_iter().zip(ranges).collect();
                let read = way.read_each(jobs, threads, |(part, mut outs), loaded| {
                    self.read_part(file, &rows.part(part), &places, &mut outs, &loaded)
                });
                file.check()?;
                return read;
            }
        }
        bolide_gather::each_part(
            parts,
            step * groups.size,
            threads,
            |i| groups.ask(file, &rows.part(numbers[i].clone())),
            |(part, mut outs)| {
                let read = self.read_part(file, &rows.part(part), &places, &mut outs, &[]);
                file.check()?;
                read
            },
        )
    }
}

/// Where the selected visibilities of a group are, in bytes from the start of the group.
struct Places {
    start: usize,
    /// How many there are, and how far they are apart.
    channels: (usize, usize),
    polarizations: (usize, usize),
}

impl Places {
    fn new(groups: &Groups, band: usize, selection: &Selection) -> Places {
        let (channels, polarizations) = (selection.channels, selection.polarizations);
        Places {
            start: groups.parameters.len() * NUMBER
                + band
                + channels.start * groups.channels.step
                + polarizations.start * groups.polarizations.step,
            channels: (channels.count, channels.step * groups.channels.step),
            polarizations: (polarizations.count, polarizations.step * groups.polarizations.step),
        }
    }

    fn bytes(&self) -> Range<usize> {
        let last = |(count, step): (usize, usize)| count.saturating_sub(1) * step;
        self.start..self.start + last(self.channels) + last(self.polarizations) + TRIPLE
    }

    /// Turn each visibility into `N` bytes of a result.
    fn decode<const N: usize>(&self, bytes: &[u8], out: &mut [u8], decode: impl Fn(&[u8; TRIPLE]) -> [u8; N]) {
        let ((channels, far), (polarizations, near)) = (self.channels, self.polarizations);
        let mut out = out.as_chunks_mut::<N>().0.iter_mut();
        if near == TRIPLE && far == polarizations * TRIPLE {
            for (triple, out) in bytes.as_chunks().0.iter().zip(out) {
                *out = decode(triple);
            }
            return;
        }
        for channel in 0..channels {
            for (polarization, out) in (0..polarizations).zip(&mut out) {
                let at = channel * far + polarization * near;
                *out = decode(bytes[at..].first_chunk().expect("`bytes` ends after the last one"));
            }
        }
    }
}

type Output<'a> = (Quantity, usize, &'a mut [u8]);

fn is_spectral(out: &Output) -> bool {
    matches!(out.0, Quantity::Vis | Quantity::Flags | Quantity::Weights)
}

impl Band {
    /// The bytes of a group that these outputs need: some in front with its parameters, and some with its visibilities.
    /// When they are close to each other, the first ones are both, and the others are none.
    fn wanted(&self, outs: &[Output], places: &Places) -> (Range<usize>, Range<usize>) {
        let (mut parameters, mut visibilities) = (0..self.common.groups.parameters.len() * NUMBER, places.bytes());
        let has_spectral = outs.iter().any(is_spectral);
        if !has_spectral {
            visibilities.end = visibilities.start;
        }
        if outs.iter().all(is_spectral) {
            parameters.end = 0;
        } else if has_spectral && visibilities.start - parameters.end <= GAP {
            (parameters.end, visibilities.start) = (visibilities.end, visibilities.end);
        }
        (parameters, visibilities)
    }

    /// Read some rows, whose bytes may be `loaded` already.
    fn read_part(
        &self,
        file: &dyn Origin,
        rows: &Rows,
        places: &Places,
        outs: &mut [Output],
        loaded: &[Loaded],
    ) -> Result<()> {
        let (parameters, visibilities) = self.wanted(outs, places);
        let (mut spectral, mut others): (Vec<_>, Vec<_>) = outs.iter_mut().partition(|out| is_spectral(out));
        let (groups, mut loaded) = (&self.common.groups, loaded.iter());
        if !parameters.is_empty() {
            let has_both = parameters.end > places.start;
            groups.visit(file, rows, parameters, &mut loaded, |row, group| {
                self.parameters(row, group, &mut others)?;
                if has_both {
                    visibilities_of(row, &group[places.start..], places, &mut spectral);
                }
                Ok(())
            })?;
        }
        if !visibilities.is_empty() {
            groups.visit(file, rows, visibilities, &mut loaded, |row, group| {
                visibilities_of(row, group, places, &mut spectral);
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Everything about a row that is in the parameters of its group.
    fn parameters(&self, row: usize, group: &[u8], outs: &mut [&mut Output]) -> Result<()> {
        let groups = &self.common.groups;
        for (quantity, row_bytes, out) in outs {
            let out = &mut out[row * *row_bytes..][..*row_bytes];
            let mut put = |numbers: &[f64]| {
                for (out, number) in out.as_chunks_mut().0.iter_mut().zip(numbers) {
                    *out = number.to_ne_bytes();
                }
            };
            match quantity {
                Quantity::Uvw => {
                    let names = groups.uvw_names().expect("`has` was asked");
                    put(&names.map(|name| groups.value(group, name) * SPEED_OF_LIGHT));
                }
                Quantity::Time => put(&[groups.value(group, "DATE") * DAY]),
                Quantity::IntegrationTime => put(&[groups.value(group, "INTTIM")]),
                Quantity::Antenna1 => out.copy_from_slice(&self.antennas(group)?.0.to_ne_bytes()),
                Quantity::Antenna2 => out.copy_from_slice(&self.antennas(group)?.1.to_ne_bytes()),
                Quantity::Field => out.copy_from_slice(&self.field(group)?.to_ne_bytes()),
                _ => unreachable!("these are no parameters"),
            }
        }
        Ok(())
    }

    /// The places of the two antennas in our list.
    fn antennas(&self, group: &[u8]) -> Result<(i32, i32)> {
        let groups = &self.common.groups;
        let (first, second) = groups.pair(group);
        let array = if self.common.has_arrays {
            self.array(group)?
        } else {
            ONLY
        };
        let place = |number| {
            let place = self.common.antennas.get(&(array, number)).copied();
            place.ok_or_else(|| damaged!("a row has the antenna {number}, which is not in the table AIPS AN"))
        };
        Ok((place(first)?, place(second)?))
    }

    /// The number of the array of antennas, counted from 1.
    fn array(&self, group: &[u8]) -> Result<i64> {
        let groups = &self.common.groups;
        if groups.parameter("SUBARRAY").is_some() {
            return Ok(groups.value(group, "SUBARRAY") as i64);
        }
        // It is behind the point, in hundredths. Larger numbers of 32 bits have no digits for that.
        let pair = groups.value(group, "BASELINE");
        if pair >= MOST_WITH_ARRAY {
            return Err(unsupported!(
                "the pair of antennas {pair} does not say which array it is from"
            ));
        }
        Ok((pair.fract() * 100.0).round() as i64 + 1)
    }

    fn field(&self, group: &[u8]) -> Result<i32> {
        if self.common.sources.is_empty() || self.common.groups.parameter("SOURCE").is_none() {
            return Ok(0);
        }
        let number = self.common.groups.value(group, "SOURCE") as i64;
        let place = self.common.sources.get(&number).copied();
        place.ok_or_else(|| damaged!("a row has the source {number}, which is not in the table AIPS SU"))
    }
}

impl Groups {
    /// The names of the parameters for u, v and w. With NCP they are projected in another way than in all other formats.
    fn uvw_names(&self) -> Option<[&'static str; 3]> {
        const NAMES: [[&str; 3]; 3] = [
            ["UU", "VV", "WW"],
            ["UU--", "VV--", "WW--"],
            ["UU---SIN", "VV---SIN", "WW---SIN"],
        ];
        let has_all = |names: &[&str; 3]| names.iter().all(|name| self.parameter(name).is_some());
        NAMES.into_iter().find(has_all)
    }
}

/// The visibilities of a row, their flags and their weights. Nobody should use one whose weight is not positive.
fn visibilities_of(row: usize, bytes: &[u8], places: &Places, outs: &mut [&mut Output]) {
    let weight = |triple: &[u8; TRIPLE]| f32::from_be_bytes([triple[8], triple[9], triple[10], triple[11]]);
    for (quantity, row_bytes, out) in outs {
        let out = &mut out[row * *row_bytes..][..*row_bytes];
        match quantity {
            Quantity::Vis => places.decode(bytes, out, |&[a, b, c, d, e, f, g, h, ..]| {
                let [real, imaginary] = [[a, b, c, d], [e, f, g, h]].map(|x| f32::from_be_bytes(x).to_ne_bytes());
                let mut both = [0; 8];
                both[..4].copy_from_slice(&real);
                both[4..].copy_from_slice(&imaginary);
                both
            }),
            Quantity::Flags => places.decode(bytes, out, |triple| {
                [u8::from(weight(triple).is_nan() || weight(triple) <= 0.0)]
            }),
            _ => places.decode(bytes, out, |triple| weight(triple).abs().to_ne_bytes()),
        }
    }
}
