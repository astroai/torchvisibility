//! Version 2 of the Measurement Set, which is a table of casacore with subtables.
//!
//! <https://casacore.github.io/casacore-notes/229.html> describes it.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use bolide_base::{DType, Error, Result, pool, slow, stores};
use bolide_far::Store;
use casatable::{Column, Far, Folder, Rows, Section, Table, Value, Values};

use crate::error::{damaged, unsupported};
use crate::motion::{Ephemeris, Motion};
use crate::observation::{
    Antennas, Field, Format, Later, Observation, Part, Quantity, Reader, Selection, filled, mounts,
};

/// Columns with visibilities. The first of them is what an instrument has measured.
const DATA: [&str; 5] = ["DATA", "CORRECTED_DATA", "MODEL_DATA", "FLOAT_DATA", "LAG_DATA"];
const DAY: f64 = 86400.0;
/// What the numbers in the table POLARIZATION mean, from 1 on. The class `Stokes` of casacore has them.
pub(crate) const POLARIZATIONS: [&str; 32] = [
    "I",
    "Q",
    "U",
    "V",
    "RR",
    "RL",
    "LR",
    "LL",
    "XX",
    "XY",
    "YX",
    "YY",
    "RX",
    "RY",
    "LX",
    "LY",
    "XR",
    "XL",
    "YR",
    "YL",
    "PP",
    "PQ",
    "QP",
    "QQ",
    "RCircular",
    "LCircular",
    "Linear",
    "Ptotal",
    "Plinear",
    "PFtotal",
    "PFlinear",
    "Pangle",
];

/// The tables that are read before any data, and the one with the fields.
const TABLES: [&str; 7] = [
    "",
    "ANTENNA",
    "DATA_DESCRIPTION",
    "FIELD",
    "OBSERVATION",
    "POLARIZATION",
    "SPECTRAL_WINDOW",
];

pub fn open(path: &Path) -> Result<Observation> {
    let table = Table::open(path)?;
    // By now, it is known how long this disk takes to answer.
    table.prepare(&TABLES);
    read(path, &table)
}

/// Open what a store has, if that is a table.
pub fn open_from(store: Arc<dyn Store>, name: &Path) -> Result<Option<Observation>> {
    let folder = Far::new(store, name);
    folder.prepare(&TABLES);
    if !folder.is_there()? {
        return Ok(None);
    }
    read(name, &Table::open_in(Arc::new(folder))?).map(Some)
}

fn read(path: &Path, table: &Table) -> Result<Observation> {
    if !table.has_column("DATA_DESC_ID") || !table.has_column("UVW") {
        return Err(unsupported!(
            "{}: this is a table of casacore, but no Measurement Set. `Table` reads it",
            path.display()
        ));
    }
    let time = table.column("TIME")?;
    check_unit(&time, "s")?;
    check_unit(&table.column("EXPOSURE")?, "s")?;
    check_unit(&table.column("UVW")?, "m")?;
    let (telescopes, directions) = (table.subtable("OBSERVATION")?, table.subtable("FIELD")?);
    let fields = Arc::new(Later::new(move || fields(&directions)));
    Ok(Observation {
        path: path.to_owned(),
        format: Format::MeasurementSet2.name(),
        telescope: match telescopes.rows() {
            0 => String::new(),
            _ => texts(&telescopes.column("TELESCOPE_NAME")?, &Rows::Range(0..1))?.concat(),
        },
        antennas: antennas(&table.subtable("ANTENNA")?)?,
        scan_names: Vec::new(),
        time_scale: reference(&time).unwrap_or("UTC").to_owned(),
        parts: parts(table, &fields)?,
        fields,
    })
}

/// The text in each of these rows.
fn texts(column: &Column, rows: &Rows) -> Result<Vec<String>> {
    let text = |mut strings: Vec<String>| match strings.len() {
        1 => strings.swap_remove(0),
        _ => strings.concat(),
    };
    Ok(column.strings(rows)?.into_iter().map(text).collect())
}

/// Numbers in another unit than the one that the standard demands would be wrong without a word.
fn check_unit(column: &Column, unit: &str) -> Result<()> {
    let name = &column.description().name;
    match column.description().keywords.get("QuantumUnits") {
        Some(Value::Array {
            values: Values::String(units),
            ..
        }) if units.iter().any(|other| other != unit) => Err(unsupported!(
            "{}, column {name}: the unit is {units:?}, and has to be {unit}",
            column.table().path().display()
        )),
        _ => Ok(()),
    }
}

/// The frame of all values in a column, such as `UTC` for times or `J2000` for directions.
fn reference(column: &Column) -> Option<&str> {
    match column.description().keywords.get("MEASINFO")? {
        Value::Record(about) => about.get("Ref")?.as_str(),
        _ => None,
    }
}

fn antennas(table: &Table) -> Result<Antennas> {
    let (rows, position, diameter) = (
        Rows::Range(0..table.rows()),
        table.column("POSITION")?,
        table.column("DISH_DIAMETER")?,
    );
    check_unit(&position, "m")?;
    check_unit(&diameter, "m")?;
    Ok(Antennas {
        names: texts(&table.column("NAME")?, &rows)?,
        positions: position.values(&rows)?,
        diameters: diameter.values(&rows)?,
        mounts: mounts(texts(&table.column("MOUNT")?, &rows)?),
    })
}

fn fields(table: &Table) -> Result<Vec<Field>> {
    let (rows, directions) = (Rows::Range(0..table.rows()), table.column("PHASE_DIR")?);
    check_unit(&directions, "rad")?;
    let (names, frames) = (texts(&table.column("NAME")?, &rows)?, frames(&directions, &rows)?);
    let numbers = |name| match table.has_column(name) {
        true => table.column(name)?.values::<i32>(&rows),
        false => Ok(Vec::new()),
    };
    let (rates, ephemerides) = (numbers("NUM_POLY")?, numbers("EPHEMERIS_ID")?);
    let starts = table.column("TIME")?.values::<f64>(&rows)?;
    // More numbers than two say how a direction changes with time. Mostly all fields have as many.
    let all = directions.values::<f64>(&rows).unwrap_or_default();
    let each = all.len() / names.len().max(1);
    let mut known = HashMap::new();
    let field = |(row, (name, frame))| {
        let own: Vec<f64>;
        let direction = match each {
            0 => {
                own = directions.values(&Rows::Range(row as u64..row as u64 + 1))?;
                &own
            }
            _ => &all[row * each..(row + 1) * each],
        };
        let count = rates.get(row).map_or(0, |&count| usize::try_from(count).unwrap_or(0));
        let Some([first, rates @ ..]) = direction.as_chunks().0.get(..=count) else {
            let path = table.path().display();
            return Err(damaged!(
                "{path}: field {row} has {} angles for its direction",
                direction.len()
            ));
        };
        let field = Field {
            name,
            direction: *first,
            frame,
            motion: rates.iter().flatten().any(|&rate| rate != 0.0).then(|| Motion::Rates {
                start: starts[row],
                rates: rates.to_vec(),
            }),
        };
        let Some(&number) = ephemerides.get(row).filter(|&&number| number >= 0) else {
            return Ok(field);
        };
        let ephemeris = known.entry(number).or_insert_with(|| ephemeris(table, number));
        match ephemeris {
            // Everything else is right without it. But what is damaged may only be incomplete at this moment.
            Err(error) if !matches!(error, Error::Missing(_) | Error::Unsupported(_)) => Err(error.clone()),
            _ => Ok(moving(field, ephemeris, starts[row])),
        }
    };
    names.into_iter().zip(frames).enumerate().map(field).collect()
}

/// A field that follows something. What the table has as its direction is how far beside it the telescope looks.
fn moving(field: Field, ephemeris: &Result<(Arc<Ephemeris>, String)>, start: f64) -> Field {
    let (motion, frame) = match (ephemeris, &field.motion) {
        (Ok((path, frame)), None) => {
            let (path, offset) = (path.clone(), field.direction);
            (Motion::Beside { path, offset }, frame.clone())
        }
        (Ok(_), Some(_)) => {
            let error = unsupported!("it follows an ephemeris, and has rates of its own");
            (Motion::Unknown(error), String::new())
        }
        (Err(error), _) => (Motion::Unknown(error.clone()), String::new()),
    };
    Field {
        name: field.name,
        direction: motion.at(field.direction, start).unwrap_or([f64::NAN; 2]),
        frame,
        motion: Some(motion),
    }
}

/// Where something was at some times, and the frame of these directions. The table for it lies among the files of FIELD.
fn ephemeris(table: &Table, number: i32) -> Result<(Arc<Ephemeris>, String)> {
    let start = format!("EPHEM{number}_");
    let names = table.folders()?.into_iter();
    let name = names
        .filter(|name| name.starts_with(&start) && name.ends_with(".tab"))
        .min();
    let name = name.ok_or_else(|| {
        let path = table.path().display();
        Error::Missing(format!("{path}: there is no table {start}*.tab with an ephemeris"))
    })?;
    let table = table.inner(&name)?;
    let read = || {
        let (longitudes, latitudes) = (angles(&table, "RA")?, angles(&table, "DEC")?);
        let directions: Vec<_> = longitudes.into_iter().zip(latitudes).map(|(a, b)| [a, b]).collect();
        let days = numbers_in(&table, "MJD", &["d"])?.0;
        let distances = numbers_in(&table, "Rho", &["AU", "km", "m"])?.0;
        let times = days.into_iter().map(|day| day * DAY).collect();
        Ok(Arc::new(Ephemeris::new(times, &directions, &distances)?))
    };
    let path = read().map_err(|error: Error| error.at(table.path().display()))?;
    // The programs CASA and XRADIO disagree about files that do not say this.
    let frame = table.keywords().get("posrefsys").and_then(Value::as_str).unwrap_or("");
    let frame = frame.strip_prefix("ICRF/").unwrap_or(frame);
    Ok((path, frame.strip_suffix(".0").unwrap_or(frame).to_uppercase()))
}

fn angles(table: &Table, name: &str) -> Result<Vec<f64>> {
    let (mut angles, unit) = numbers_in(table, name, &["deg", "rad"])?;
    if unit == "deg" {
        angles.iter_mut().for_each(|angle| *angle = angle.to_radians());
    }
    Ok(angles)
}

/// All numbers of a column of an ephemeris, and which of these units they have.
fn numbers_in(table: &Table, name: &str, units: &[&'static str]) -> Result<(Vec<f64>, &'static str)> {
    let column = table.column(name)?;
    let keywords = &column.description().keywords;
    let unit = match (keywords.get("QuantumUnits"), keywords.get("UNIT")) {
        (
            Some(Value::Array {
                values: Values::String(units),
                ..
            }),
            _,
        ) => units.first().map(String::as_str),
        (_, unit) => unit.and_then(Value::as_str),
    };
    match units.iter().find(|known| Some(**known) == unit) {
        Some(known) => Ok((column.values(&Rows::Range(0..table.rows()))?, known)),
        None => Err(unsupported!("column {name}: the unit is {unit:?}")),
    }
}

/// The frame of the direction in each row. It is the same for all, or another column has it.
fn frames(directions: &Column, rows: &Rows) -> Result<Vec<String>> {
    let same = |frame: &str| Ok(vec![frame.to_owned(); rows.len()]);
    if let Some(frame) = reference(directions) {
        return same(frame);
    }
    let Some(Value::Record(about)) = directions.description().keywords.get("MEASINFO") else {
        return same("");
    };
    let Some(column) = about.get("VarRefCol").and_then(Value::as_str) else {
        return same("");
    };
    let column = directions.table().column(column)?;
    if column.dtype().is_err() {
        return texts(&column, rows);
    }
    let (names, numbers) = (about.get("TabRefTypes"), about.get("TabRefCodes"));
    let (
        Some(Value::Array {
            values: Values::String(names),
            ..
        }),
        Some(Value::Array {
            values: Values::Int(numbers),
            ..
        }),
    ) = (names, numbers)
    else {
        return same("");
    };
    let name = |code: &i32| {
        let found = names.iter().zip(numbers).find(|(_, other)| **other == i64::from(*code));
        found.map(|(name, _)| name.clone()).unwrap_or_default()
    };
    Ok(column.values::<i32>(rows)?.iter().map(name).collect())
}

/// By the codes of casacore, from 0 on.
pub(crate) const FREQUENCY_FRAMES: [&str; 9] = [
    "REST", "LSRK", "LSRD", "BARY", "GEO", "TOPO", "GALACTO", "LGROUP", "CMB",
];
/// Several threads work on a result with as many bytes as this, and one on a shorter one.
const LARGE: usize = 1 << 22;
/// Fewer bytes than this are read before another thread has woken up.
const WORTH_THREADS: usize = 1 << 18;

/// One part for each description of data that has rows.
fn parts(table: &Table, fields: &Arc<Later<Vec<Field>>>) -> Result<Vec<Arc<Part>>> {
    let kinds = table.column("DATA_DESC_ID")?;
    let descriptions = table.subtable("DATA_DESCRIPTION")?;
    let (windows, setups) = (table.subtable("SPECTRAL_WINDOW")?, table.subtable("POLARIZATION")?);
    let names = DATA.iter().filter(|name| table.has_column(name));
    let data: Vec<_> = names.map(|name| name.to_string()).collect();
    let (frequencies, widths) = (windows.column("CHAN_FREQ")?, windows.column("CHAN_WIDTH")?);
    check_unit(&frequencies, "Hz")?;
    check_unit(&widths, "Hz")?;
    let mut parts = Vec::new();
    for (number, (n, all)) in count_kinds(kinds.array::<i32>(&Rows::Range(0..table.rows()))?.numbers()) {
        let kind = u64::try_from(number)
            .ok()
            .filter(|&kind| kind < descriptions.rows())
            .ok_or_else(|| {
                let (path, row) = (table.path().display(), all.start);
                damaged!("{path}: row {row} has the data description {number}, which is not there")
            })?;
        let place = |name: &str| {
            let place = descriptions.column(name)?.values::<i32>(&Rows::Range(kind..kind + 1))?[0];
            let place = u64::try_from(place)
                .map_err(|_| damaged!("{}: {name} is {place} in row {kind}", descriptions.path().display()))?;
            Ok::<_, Error>(Rows::Range(place..place + 1))
        };
        let window = place("SPECTRAL_WINDOW_ID")?;
        let codes = setups.column("CORR_TYPE")?.values::<i32>(&place("POLARIZATION_ID")?)?;
        let name = |&code: &i32| match usize::try_from(i64::from(code) - 1)
            .ok()
            .and_then(|i| POLARIZATIONS.get(i))
        {
            Some(name) => name.to_string(),
            None => format!("code {code}"),
        };
        let (first, kinds) = (all.start, kinds.clone());
        let rows = match all.end - all.start {
            length if length == n => Rows::Range(all).into(),
            _ => Later::new(move || rows_of_kind(&kinds, number, n, all.clone())),
        };
        let frame = match windows.has_column("MEAS_FREQ_REF") {
            true => windows.column("MEAS_FREQ_REF")?.values::<i32>(&window)?[0],
            false => i32::MAX,
        };
        let frame = usize::try_from(frame).ok().and_then(|code| FREQUENCY_FRAMES.get(code));
        parts.push(Arc::new(Part {
            path: table.path().to_owned(),
            frequency_frame: frame.copied().unwrap_or_default().to_owned(),
            frequencies: frequencies.values(&window)?,
            channel_widths: widths.values(&window)?,
            polarizations: codes.iter().map(name).collect(),
            mixed_polarizations: Vec::new(),
            data: data.clone(),
            rows: n,
            fields: fields.clone(),
            reader: Arc::new(Reading::new(table, &data, rows, first)?),
        }));
    }
    Ok(parts)
}

/// How many rows have each description of data, and where the first and the last one of them are.
fn count_kinds(kinds: &[i32]) -> BTreeMap<i32, (u64, Range<u64>)> {
    // Most runs are short, and to look in a map for each of them would take much longer than to count its rows.
    let (mut few, mut all, mut end) = (vec![(0, 0..0); 256], BTreeMap::new(), 0);
    for run in kinds.chunk_by(|a, b| a == b) {
        let start = end;
        end += run.len() as u64;
        let (n, rows) = match few.get_mut(run[0] as usize) {
            Some(known) => known,
            None => all.entry(run[0]).or_default(),
        };
        if *n == 0 {
            rows.start = start;
        }
        (*n, rows.end) = (*n + run.len() as u64, end);
    }
    all.extend((0..).zip(few).filter(|(_, (n, _))| *n > 0));
    all
}

/// The `n` rows with this description of data, which are among others. A table can have so many rows that a list for
/// every part is too much, and nobody may want this one.
fn rows_of_kind(kinds: &Column, kind: i32, n: u64, all: Range<u64>) -> Result<Rows<'static>> {
    const TOGETHER: usize = 16;
    let (mut rows, mut row) = (Vec::with_capacity(n as usize), all.start);
    for kinds in kinds.array::<i32>(&Rows::Range(all))?.numbers::<i32>().chunks(TOGETHER) {
        // The processor compares all of these at once, and most often none of them is right.
        if kinds.iter().fold(false, |any, &other| any | (other == kind)) {
            let wanted = (row..).zip(kinds).filter(|(_, other)| **other == kind);
            rows.extend(wanted.map(|(row, _)| row));
        }
        row += TOGETHER as u64;
    }
    if rows.len() as u64 != n {
        return Err(damaged!("{}: the table has changed", kinds.table().path().display()));
    }
    Ok(Rows::List(rows.into()))
}

/// The columns that a part reads from.
struct Reading {
    /// The rows of the part in the table.
    rows: Later<Rows<'static>>,
    data: Vec<Column>,
    flags: Column,
    row_flags: Column,
    weights: Column,
    /// Whether there is a weight for each channel, and not only for each polarization.
    has_channel_weights: bool,
    has_weights: bool,
    has_uvw: bool,
    uvw: Column,
    time: Column,
    integration_time: Column,
    antenna1: Column,
    antenna2: Column,
    field: Column,
    scan: Column,
}

impl Reading {
    fn new(table: &Table, data: &[String], rows: Later<Rows<'static>>, first: u64) -> Result<Reading> {
        // Many files have a column for the weights of channels, and nothing in it. Some have no weights at all.
        let is_written = |name| {
            if !table.has_column(name) {
                return Ok::<_, Error>(false);
            }
            let shape = table.column(name)?.shape(first)?;
            Ok(shape.is_some_and(|shape| !shape.contains(&0)))
        };
        let has_channel_weights = is_written("WEIGHT_SPECTRUM")?;
        let has_weights = has_channel_weights || is_written("WEIGHT")?;
        Ok(Reading {
            rows,
            data: data.iter().map(|name| table.column(name)).collect::<Result<_>>()?,
            flags: table.column("FLAG")?,
            row_flags: table.column("FLAG_ROW")?,
            weights: table.column(if has_channel_weights {
                "WEIGHT_SPECTRUM"
            } else {
                "WEIGHT"
            })?,
            has_channel_weights,
            has_weights,
            has_uvw: !table.column("UVW")?.is_left_out()?,
            uvw: table.column("UVW")?,
            time: table.column("TIME")?,
            integration_time: table.column("EXPOSURE")?,
            antenna1: table.column("ANTENNA1")?,
            antenna2: table.column("ANTENNA2")?,
            field: table.column("FIELD_ID")?,
            scan: table.column("SCAN_NUMBER")?,
        })
    }

    fn column(&self, quantity: Quantity, data: usize) -> &Column {
        match quantity {
            Quantity::Vis => &self.data[data],
            Quantity::Flags => &self.flags,
            Quantity::Weights => &self.weights,
            Quantity::Uvw => &self.uvw,
            Quantity::Time => &self.time,
            Quantity::IntegrationTime => &self.integration_time,
            Quantity::Antenna1 => &self.antenna1,
            Quantity::Antenna2 => &self.antenna2,
            // `Part` finds the directions.
            Quantity::Field | Quantity::Direction => &self.field,
            Quantity::Scan => &self.scan,
        }
    }
}

impl Reader for Reading {
    fn has(&self, quantity: Quantity, _data: usize) -> bool {
        match quantity {
            Quantity::Weights => self.has_weights,
            Quantity::Uvw => self.has_uvw,
            _ => true,
        }
    }

    fn has_channel_weights(&self) -> bool {
        self.has_channel_weights
    }

    fn dtype(&self, quantity: Quantity, data: usize) -> DType {
        // `open` has refused tables whose columns have no such type.
        self.column(quantity, data).dtype().unwrap_or(DType::Float32)
    }

    fn read(&self, selection: &Selection, mut outputs: Vec<(Quantity, &mut [u8])>, threads: usize) -> Result<()> {
        let rows = selection.rows.among(self.rows.get()?);
        // All columns are from the same table.
        let once = || {
            let all = outputs.iter_mut().map(|(quantity, out)| (*quantity, &mut **out));
            self.read_once(selection, &rows, all, threads)?;
            Ok(filled(&outputs))
        };
        self.uvw.table().steady(once).map(drop)
    }

    fn write(&self, selection: &Selection, inputs: Vec<(Quantity, &[u8])>, threads: usize) -> Result<()> {
        let rows = selection.rows.among(self.rows.get()?);
        for (quantity, bytes) in inputs {
            let column = self.column(quantity, selection.data);
            let shape = column.shape(rows.get(0))?.unwrap_or_default();
            let spans = match quantity {
                Quantity::Flags => {
                    self.write_flags(selection, &rows, &shape, bytes, threads)?;
                    continue;
                }
                Quantity::Vis => vec![selection.channels, selection.polarizations],
                Quantity::Weights if self.has_channel_weights => vec![selection.channels, selection.polarizations],
                Quantity::Weights => {
                    let channels = self.flags.shape(rows.get(0))?.and_then(|shape| shape.first().copied());
                    if channels != Some(selection.channels.count) {
                        return Err(no_channel_weights());
                    }
                    let size = selection.polarizations.count * column.dtype()?.size();
                    let section = Section::new(&shape, vec![selection.polarizations])?;
                    let weights = same_for_channels(bytes, size, selection.channels.count)?;
                    column.write(&rows, &section, &weights, threads)?;
                    continue;
                }
                _ => Section::all(&shape).spans().to_vec(),
            };
            column.write(&rows, &Section::new(&shape, spans)?, bytes, threads)?;
        }
        Ok(())
    }
}

fn no_channel_weights() -> Error {
    unsupported!("the column WEIGHT has the same weights for all channels. A column WEIGHT_SPECTRUM has one for each")
}

/// The weights of the first channel of each row, if those of all others are the same.
fn same_for_channels(weights: &[u8], size: usize, channels: usize) -> Result<Vec<u8>> {
    let mut first = Vec::with_capacity(weights.len() / channels);
    for row in weights.chunks(size * channels) {
        let (one, others) = row.split_at(size);
        if others.chunks(size).any(|other| other != one) {
            return Err(no_channel_weights());
        }
        first.extend_from_slice(one);
    }
    Ok(first)
}

impl Reading {
    fn read_once<'a>(
        &self,
        selection: &Selection,
        rows: &Rows,
        outputs: impl Iterator<Item = (Quantity, &'a mut [u8])>,
        threads: usize,
    ) -> Result<()> {
        let (channels, polarizations) = (selection.channels, selection.polarizations);
        let (mut large, mut small) = (VecDeque::new(), Vec::new());
        for (quantity, out) in outputs {
            let column = self.column(quantity, selection.data);
            // Every cell has the shape of the first one, or reading fails.
            let shape = column.shape_once(rows.get(0))?.ok_or_else(|| {
                let (path, name) = (column.table().path().display(), &column.description().name);
                damaged!(
                    "{path}, column {name}: nobody has written the cell in row {}",
                    rows.get(0)
                )
            })?;
            let spans = match quantity {
                Quantity::Vis | Quantity::Flags => vec![channels, polarizations],
                Quantity::Weights if self.has_channel_weights => vec![channels, polarizations],
                Quantity::Weights => vec![polarizations],
                _ => Section::all(&shape).spans().to_vec(),
            };
            let section = Section::new(&shape, spans)?;
            if out.len() < LARGE {
                small.push((quantity, section, out));
            } else {
                large.push_back((quantity, section, out));
            }
        }
        let mut is_asked = false;
        let mut ask = |large: &VecDeque<(Quantity, Section, &mut [u8])>| {
            if slow::is_slow() && !std::mem::replace(&mut is_asked, true) {
                for (quantity, section, _) in large.iter().chain(&small) {
                    self.column(*quantity, selection.data).ask(rows, section);
                    if *quantity == Quantity::Flags {
                        self.row_flags.ask(rows, &Section::all(&[]));
                    }
                }
            }
        };
        if large.is_empty() {
            ask(&large);
        }
        while let Some((quantity, section, out)) = large.pop_front() {
            ask(&large);
            let column = self.column(quantity, selection.data);
            self.read_one(quantity, column, rows, &section, out, threads)?;
        }
        // Several threads share a large column, and take one small column each.
        let bytes: usize = small.iter().map(|(_, _, out)| out.len()).sum();
        let threads = if bytes < WORTH_THREADS { 1 } else { threads };
        pool::run_each(small, threads, |(quantity, section, out)| {
            let column = self.column(quantity, selection.data);
            self.read_one(quantity, column, rows, &section, out, 1)
        })
    }

    fn read_one(
        &self,
        quantity: Quantity,
        column: &Column,
        rows: &Rows,
        section: &Section,
        out: &mut [u8],
        threads: usize,
    ) -> Result<()> {
        if quantity == Quantity::Weights && !self.has_channel_weights {
            let size = section.len() * column.dtype()?.size();
            let mut weights = vec![0; rows.len() * size];
            column.read_once(rows, section, &mut weights, threads)?;
            return repeat(&weights, size, out.len() / weights.len().max(1), out, threads);
        }
        column.read_once(rows, section, out, threads)?;
        if quantity == Quantity::Flags {
            self.flag_rows(rows, section.len(), out)?;
        }
        Ok(())
    }

    /// The flags of whole rows are changed as well, so that one reads what one has written, and so that a row is flagged as
    /// a whole when all of its flags are set, as other programs expect it.
    fn write_flags(
        &self,
        selection: &Selection,
        rows: &Rows,
        shape: &[usize],
        flags: &[u8],
        threads: usize,
    ) -> Result<()> {
        let all = Section::all(shape);
        let (size, bits) = (all.len(), Section::all(&[]));
        let (channels, polarizations) = (selection.channels, selection.polarizations);
        let is_whole = [channels, polarizations]
            .iter()
            .zip(shape)
            .all(|(span, &n)| span.count == n);
        // So many rows that their flags fit into memory.
        let step = (LARGE * 8 / size.max(1)).max(1);
        for (i, flags) in flags
            .chunks((channels.count * polarizations.count * step).max(1))
            .enumerate()
        {
            let start = i * step;
            let rows = rows.part(start..(start + step).min(rows.len()));
            let mut cells = vec![0; if is_whole { 0 } else { rows.len() * size }];
            if !is_whole {
                self.flags.read(&rows, &all, &mut cells, threads)?;
                self.flag_rows(&rows, size, &mut cells)?;
                let width = shape.last().copied().unwrap_or(1);
                let places = (0..channels.count).flat_map(|channel| {
                    let row = (channels.start + channel * channels.step) * width;
                    (0..polarizations.count).map(move |i| row + polarizations.start + i * polarizations.step)
                });
                let places: Vec<_> = places.collect();
                for (cell, flags) in cells.chunks_mut(size).zip(flags.chunks(places.len())) {
                    places.iter().zip(flags).for_each(|(&place, &flag)| cell[place] = flag);
                }
            }
            let cells = if is_whole { flags } else { &cells };
            let all_of = cells
                .chunks(size)
                .map(|cell| u8::from(cell.iter().all(|&flag| flag != 0)));
            let of_rows: Vec<_> = all_of.collect();
            self.flags.write(&rows, &all, cells, threads)?;
            self.row_flags.write(&rows, &bits, &of_rows, threads)?;
        }
        Ok(())
    }

    /// A row can be flagged as a whole, whatever its other flags are.
    fn flag_rows(&self, rows: &Rows, size: usize, out: &mut [u8]) -> Result<()> {
        let mut is_flagged = vec![0; rows.len()];
        self.row_flags.read_once(rows, &Section::all(&[]), &mut is_flagged, 1)?;
        // Mostly, no row is flagged. It takes no time to see that for many of them at once.
        const TOGETHER: usize = 64;
        for (flagged, out) in is_flagged.chunks(TOGETHER).zip(out.chunks_mut(TOGETHER * size.max(1))) {
            if flagged.iter().fold(0, |any, flag| any | flag) != 0 {
                let rows = flagged.iter().zip(out.chunks_mut(size.max(1)));
                rows.filter(|(flag, _)| **flag != 0).for_each(|(_, out)| out.fill(1));
            }
        }
        Ok(())
    }
}

/// Write each piece of `size` bytes `n` times.
fn repeat(from: &[u8], size: usize, n: usize, out: &mut [u8], threads: usize) -> Result<()> {
    /// Rows that one thread fills at a time.
    const ROWS: usize = 1024;
    const BLOCK: usize = 1 << 15;
    if out.is_empty() {
        return Ok(());
    }
    let is_past = stores::pays(out);
    let parts = from.chunks(ROWS * size).zip(out.chunks_mut(ROWS * size * n)).collect();
    pool::run_each(parts, threads, |(from, out): (&[u8], &mut [u8])| {
        if !is_past {
            bolide_gather::repeat(from, size, n, out);
            return Ok(());
        }
        // A part that fits into the first caches goes to memory past the others.
        let rows = (BLOCK / (size * n)).max(1);
        let mut block = vec![0; rows * size * n];
        for (from, out) in from.chunks(rows * size).zip(out.chunks_mut(rows * size * n)) {
            let block = &mut block[..out.len()];
            bolide_gather::repeat(from, size, n, block);
            stores::copy(block, out);
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Large results go to memory past the caches of most processors, and small ones do not.
    #[test]
    fn repeated_numbers_are_the_same_for_every_size() {
        for (rows, n) in [(3, 1), (2000, 7), (3000, 5000)] {
            let from: Vec<u8> = (0..rows * 8).map(|i| (i % 251) as u8).collect();
            // The memory has to be in use before, or nothing goes past the caches.
            let mut out = vec![1; from.len() * n];
            repeat(&from, 8, n, &mut out, 4).unwrap();
            for (from, out) in from.chunks(8).zip(out.chunks(8 * n)) {
                assert!(out.chunks(8).all(|out| out == from), "{rows} rows, {n} times");
            }
        }
    }
}
