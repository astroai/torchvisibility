//! New Measurement Sets v2, with all the tables and columns that the standard demands.

use std::path::Path;

use bolide_base::{DType, Result, pool};
use casatable::{Cells, DataType, Dysco, NewColumn, NewTable, Record, Rows, Section, Together, Value, Values};

use super::{Piece, Small, Still, Writing, is_real, receptor_types, receptors, rows_at_once};
use crate::error::{argument, unsupported};
use crate::motion::Motion;
use crate::ms2::{FREQUENCY_FRAMES, POLARIZATIONS};
use crate::observation::{Field, Observation, Part, Quantity};

/// The codes that casacore has for directions, and for frequencies that nobody knows a frame of.
const DIRECTION_FRAMES: [&str; 22] = [
    "J2000",
    "JMEAN",
    "JTRUE",
    "APP",
    "B1950",
    "B1950_VLA",
    "BMEAN",
    "BTRUE",
    "GALACTIC",
    "HADEC",
    "AZEL",
    "AZELSW",
    "AZELGEO",
    "AZELSWGEO",
    "JNAT",
    "ECLIPTIC",
    "MECLIPTIC",
    "TECLIPTIC",
    "SUPERGAL",
    "ITRF",
    "TOPO",
    "ICRS",
];
const UNDEFINED: i32 = 64;

pub fn write(observation: &Observation, path: &Path, how: Writing) -> Result<()> {
    let columns = data_columns(observation)?;
    let mut still = Still::new(true);
    let mut setups = Setups::default();
    let mut parts = Vec::new();
    for part in &observation.parts {
        let fields = observation.fields.get()?;
        let small = Small::read(part, fields, how.threads)?;
        let numbers = small.field.iter().zip(&small.time);
        let numbers = numbers.map(|(&field, &time)| still.place(fields, field, time));
        let numbers = numbers.collect::<Result<_>>()?;
        let kinds = setups.kinds(part, &small)?;
        parts.push(Prepared {
            part,
            small,
            fields: numbers,
            kinds,
        });
    }
    let together = together(&parts, how)?;
    let table = main(observation, &parts, &columns, &still, &setups, together)?;
    let draft = table.create(path, how.replaces)?;
    let table = draft.table()?;
    let mut first = 0;
    for prepared in &parts {
        let mut left = prepared.small.rows.as_slice();
        while !left.is_empty() {
            let mut count = rows_at_once(prepared.part);
            if let Some((_, Together { rows, .. })) = together {
                // Rows that are rounded together are also written together.
                count = count.next_multiple_of(rows) - (first % rows as u64) as usize;
            }
            let numbers;
            (numbers, left) = left.split_at(count.min(left.len()));
            let rows = Rows::Range(first..first + numbers.len() as u64);
            let shape = [prepared.part.channels(), prepared.part.polarizations.len()];
            let put = |name: &str, shape: &[usize], bytes: &[u8]| {
                table
                    .column(name)?
                    .write(&rows, &Section::all(shape), bytes, how.threads)
            };
            for (data, name) in columns.iter().enumerate() {
                let dtype = if *name == REAL {
                    DType::Float32
                } else {
                    DType::Complex64
                };
                let mut piece = Piece::read(prepared.part, numbers, data, [dtype, DType::Float32], how.threads)?;
                if how.rounded.is_some() {
                    piece.forget_flagged();
                }
                put(name, &shape, piece.vis.bytes())?;
                if data > 0 {
                    continue;
                }
                let (weights, sigmas) = of_rows(&piece, shape, how.threads)?;
                put("FLAG", &shape, piece.flags.bytes())?;
                put("FLAG_ROW", &[], &all_set(piece.flags.bytes(), numbers.len()))?;
                put("WEIGHT", &shape[1..], &weights)?;
                put("SIGMA", &shape[1..], &sigmas)?;
                if table.has_column(SPECTRUM) {
                    put(SPECTRUM, &shape, piece.weights.bytes())?;
                }
            }
            first += numbers.len() as u64;
        }
    }
    draft.publish()
}

/// How to round visibilities and weights, and how many rows together.
type Rounding = ([Dysco; 2], Together);

fn together(parts: &[Prepared], how: Writing) -> Result<Option<Rounding>> {
    let Some(rounded) = how.rounded else { return Ok(None) };
    let shape = |part: &Prepared| [part.part.channels(), part.part.polarizations.len()];
    let first = shape(&parts[0]);
    if let Some(other) = parts.iter().map(shape).find(|other| *other != first) {
        return Err(unsupported!(
            "Dysco has the same channels and polarizations in all rows, and there are parts with {first:?} and {other:?}. \
             Write them into files of their own"
        ));
    }
    let rows = parts.iter().flat_map(|part| {
        let times = part.small.time.iter().map(|time| time.to_bits());
        times.zip(&part.fields).zip(&part.kinds)
    });
    let antennas = [0, 1].map(|i| {
        let all = parts.iter().flat_map(|part| &part.small.antennas[i]);
        all.copied().collect::<Vec<_>>()
    });
    Ok(Some((
        rounded,
        Together::new(rows, [&antennas[0], &antennas[1]], &first),
    )))
}

/// Visibilities without an imaginary part have a column of their own.
const REAL: &str = "FLOAT_DATA";
const SPECTRUM: &str = "WEIGHT_SPECTRUM";

/// A part with what goes into the small columns.
struct Prepared<'a> {
    part: &'a Part,
    small: Small,
    /// Of every row, as the new table counts them.
    fields: Vec<i32>,
    /// The description of data of every row.
    kinds: Vec<i32>,
}

/// The column for each of the visibilities, which all parts have in the same order.
fn data_columns(observation: &Observation) -> Result<Vec<&'static str>> {
    let first = &observation.parts[0];
    if first.data.is_empty() {
        return Err(argument!("there are no visibilities to write"));
    }
    let mut columns = Vec::new();
    for (i, name) in first.data.iter().enumerate() {
        let is_real = is_real(first.dtype(Quantity::Vis, i))?;
        let column = match name.to_uppercase().as_str() {
            _ if is_real => REAL,
            "DATA" | "BASE" => "DATA",
            "CORRECTED_DATA" | "CORRECTED" => "CORRECTED_DATA",
            "MODEL_DATA" | "MODEL" => "MODEL_DATA",
            _ if first.data.len() == 1 => "DATA",
            _ => {
                return Err(unsupported!(
                    "a Measurement Set v2 has DATA, CORRECTED_DATA and MODEL_DATA, and no visibilities {name}. Choose \
                     one of {:?} to write",
                    first.data
                ));
            }
        };
        if columns.contains(&column) {
            return Err(unsupported!(
                "two of the visibilities {:?} would be {column}",
                first.data
            ));
        }
        columns.push(column);
    }
    for part in &observation.parts {
        if part.data != first.data {
            return Err(unsupported!(
                "some parts have the visibilities {:?}, and others {:?}. Choose one that all have",
                first.data,
                part.data
            ));
        }
        for i in 0..part.data.len() {
            if is_real(part.dtype(Quantity::Vis, i))? != (columns[i] == REAL) {
                return Err(unsupported!("some visibilities are complex, and others are not"));
            }
            for quantity in [Quantity::Flags, Quantity::Weights, Quantity::Uvw, Quantity::Field] {
                if !part.shares(quantity, 0, i) {
                    return Err(unsupported!(
                        "{} and {} have {quantity} of their own, and a Measurement Set v2 has the same for both. \
                         Choose one of them to write",
                        part.data[0],
                        part.data[i]
                    ));
                }
            }
        }
    }
    Ok(columns)
}

/// The windows of frequencies, the polarizations, and pairs of both.
#[derive(Default)]
struct Setups {
    windows: Vec<Window>,
    polarizations: Vec<Vec<i32>>,
    /// The numbers of both.
    kinds: Vec<[i32; 2]>,
}

#[derive(PartialEq)]
struct Window {
    frequencies: Vec<f64>,
    widths: Vec<f64>,
    frame: i32,
}

/// The number of something in a list, which gets it if it is new.
fn place<T: PartialEq>(all: &mut Vec<T>, one: T) -> i32 {
    let found = all.iter().position(|other| *other == one);
    found.unwrap_or_else(|| {
        all.push(one);
        all.len() - 1
    }) as i32
}

impl Setups {
    /// The description of data of every row of a part.
    fn kinds(&mut self, part: &Part, small: &Small) -> Result<Vec<i32>> {
        if part.channel_widths.len() != part.channels() || part.channels() == 0 || part.polarizations.is_empty() {
            return Err(argument!(
                "every part needs a channel and a polarization, and the width of each channel"
            ));
        }
        let frame = FREQUENCY_FRAMES.iter().position(|frame| *frame == part.frequency_frame);
        if frame.is_none() && !part.frequency_frame.is_empty() {
            return Err(unsupported!(
                "casacore has no frame of frequencies {}",
                part.frequency_frame
            ));
        }
        let window = Window {
            frequencies: part.frequencies.clone(),
            widths: part.channel_widths.clone(),
            frame: frame.map_or(UNDEFINED, |frame| frame as i32),
        };
        let window = place(&mut self.windows, window);
        let mut kind = |names: &[String]| {
            let codes: Result<Vec<_>> = names.iter().map(|name| code(name)).collect();
            let polarization = place(&mut self.polarizations, codes?);
            Ok::<_, bolide_base::Error>(place(&mut self.kinds, [window, polarization]))
        };
        if part.mixed_polarizations.is_empty() {
            return Ok(vec![kind(&part.polarizations)?; small.len()]);
        }
        let of_pairs = part.mixed_polarizations.iter();
        let of_pairs: Result<std::collections::HashMap<_, _>> =
            of_pairs.map(|(pair, names)| Ok((*pair, kind(names)?))).collect();
        let of_pairs = of_pairs?;
        let pairs = small.antennas[0].iter().zip(&small.antennas[1]);
        let kinds = pairs.map(|(&a, &b)| {
            let kind = of_pairs.get(&[a, b]).copied();
            kind.ok_or_else(|| argument!("nobody says which polarizations the antennas {a} and {b} have"))
        });
        kinds.collect()
    }
}

fn code(name: &str) -> Result<i32> {
    let found = POLARIZATIONS
        .iter()
        .position(|other| *other == name)
        .map(|i| i as i32 + 1);
    let other = || name.strip_prefix("code ")?.parse().ok();
    found
        .or_else(other)
        .ok_or_else(|| unsupported!("casacore has no polarization {name}"))
}

/// A weight for each row and polarization, which is the mean of all channels, and what it says about the noise.
fn of_rows(piece: &Piece, [channels, polarizations]: [usize; 2], threads: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    let all = piece.weights.numbers::<f32>();
    let size = channels * polarizations;
    let mut means = vec![[0u8; 4]; all.len() / channels];
    const ROWS: usize = 256;
    let parts = all
        .chunks(ROWS * size)
        .zip(means.chunks_mut(ROWS * polarizations))
        .collect();
    pool::run_each(parts, threads, |(all, means): (&[f32], &mut [[u8; 4]])| {
        let mut sums = vec![0f64; polarizations];
        for (row, means) in all.chunks(size).zip(means.chunks_mut(polarizations)) {
            sums.fill(0.0);
            for channel in row.chunks(polarizations) {
                sums.iter_mut()
                    .zip(channel)
                    .for_each(|(sum, &weight)| *sum += f64::from(weight));
            }
            for (mean, sum) in means.iter_mut().zip(&sums) {
                *mean = ((sum / channels as f64) as f32).to_ne_bytes();
            }
        }
        Ok::<_, bolide_base::Error>(())
    })?;
    let sigma = |&weight: &[u8; 4]| match f32::from_ne_bytes(weight) {
        // The mark of casacore for something that does not count.
        weight if weight <= 0.0 => (-1f32).to_ne_bytes(),
        weight => weight.sqrt().recip().to_ne_bytes(),
    };
    let sigmas = means.iter().flat_map(sigma).collect();
    Ok((means.concat(), sigmas))
}

/// For each of so many rows, whether all of its flags are set.
fn all_set(flags: &[u8], rows: usize) -> Vec<u8> {
    let rows = flags.chunks((flags.len() / rows.max(1)).max(1));
    rows.map(|row| u8::from(row.iter().all(|&flag| flag != 0))).collect()
}

/// A number, or an array of the same shape, in every row.
fn same<const N: usize>(name: &str, dtype: DataType, shape: &[usize], values: Vec<[u8; N]>) -> NewColumn {
    let cells = Cells::Same {
        dtype,
        shape: shape.to_vec(),
        values: values.into_flattened(),
    };
    NewColumn::new(name, cells)
}

fn ints(name: &str, values: impl IntoIterator<Item = i32>) -> NewColumn {
    let values = values.into_iter().map(i32::to_ne_bytes).collect();
    same(name, DataType::Int, &[], values)
}

fn bools(name: &str, count: usize) -> NewColumn {
    same(name, DataType::Bool, &[], vec![[0]; count])
}

fn floats(name: &str, unit: &str, values: impl IntoIterator<Item = f64>) -> NewColumn {
    arrays(name, unit, &[], values)
}

fn arrays(name: &str, unit: &str, shape: &[usize], values: impl IntoIterator<Item = f64>) -> NewColumn {
    let values = values.into_iter().map(f64::to_ne_bytes).collect();
    with_unit(same(name, DataType::Double, shape, values), unit, shape.last().copied())
}

fn strings(name: &str, values: impl IntoIterator<Item = impl Into<String>>) -> NewColumn {
    NewColumn::new(name, Cells::Strings(values.into_iter().map(Into::into).collect()))
}

/// Numbers in an array whose length can be another one for each row.
fn any<const N: usize>(name: &str, dtype: DataType, ndim: usize, rows: Vec<(Vec<usize>, Vec<[u8; N]>)>) -> NewColumn {
    let values = rows
        .into_iter()
        .map(|(shape, values)| Some((shape, values.into_flattened())));
    let cells = Cells::Any {
        dtype,
        ndim: Some(ndim),
        values: values.collect(),
    };
    NewColumn::new(name, cells)
}

/// One unit is for each value along the last axis.
fn with_unit(mut column: NewColumn, unit: &str, length: Option<usize>) -> NewColumn {
    if !unit.is_empty() {
        let units = vec![unit.to_owned(); length.unwrap_or(1).max(1)];
        column.keywords.set("QuantumUnits", Value::texts(units));
    }
    column
}

/// What casacore knows about numbers that need more than a unit to be right.
fn with_frame(mut column: NewColumn, kind: &str, frame: &str) -> NewColumn {
    let mut about = Record::default();
    about.set("type", Value::text(kind));
    if !frame.is_empty() {
        about.set("Ref", Value::text(frame));
    }
    column.keywords.set("MEASINFO", Value::Record(about));
    column
}

/// The same if every row has a frame of its own, whose code is in another column.
fn with_frames(mut column: NewColumn, kind: &str, column_of_codes: &str, names: &[(&str, i32)]) -> NewColumn {
    let mut about = Record::default();
    about.set("type", Value::text(kind));
    about.set("VarRefCol", Value::text(column_of_codes));
    let types = names.iter().map(|(name, _)| name.to_string()).collect();
    about.set("TabRefTypes", Value::texts(types));
    let codes = Value::Array {
        dtype: DataType::UInt,
        shape: vec![names.len()],
        values: Values::Int(names.iter().map(|&(_, code)| code.into()).collect()),
    };
    about.set("TabRefCodes", codes);
    column.keywords.set("MEASINFO", Value::Record(about));
    column
}

fn table(kind: &str, columns: Vec<NewColumn>, rows: usize) -> (String, NewTable) {
    let table = NewTable {
        rows: rows as u64,
        columns,
        ..NewTable::default()
    };
    (kind.to_owned(), table)
}

fn main<'a>(
    observation: &Observation,
    parts: &[Prepared<'a>],
    data: &[&str],
    still: &Still,
    setups: &Setups,
    rounding: Option<Rounding>,
) -> Result<NewTable> {
    let clock = observation.time_scale.as_str();
    let rows: usize = parts.iter().map(|part| part.small.len()).sum();
    let whole =
        |of: for<'b> fn(&'b Prepared<'a>) -> &'b [i32]| parts.iter().flat_map(move |part| of(part).iter().copied());
    let number = |of: fn(&Small) -> &[f64]| parts.iter().flat_map(move |part| of(&part.small).iter().copied());
    let zeros = || std::iter::repeat_n(0, rows);
    let none = || std::iter::repeat_n(-1, rows);
    let times = |name| with_frame(floats(name, "s", number(|small| &small.time)), "epoch", clock);
    let fields: Vec<_> = still.fields.iter().map(|(_, field)| field).collect();
    let frame = match fields.first() {
        Some(first) if fields.iter().all(|field| field.frame == first.frame) => first.frame.as_str(),
        _ => "",
    };
    let tiled = |name: &str, dtype, ndim, shape: fn([usize; 2]) -> Vec<usize>| {
        let shapes = parts.iter().filter(|part| part.small.len() > 0).map(|part| {
            let cell = [part.part.channels(), part.part.polarizations.len()];
            (part.small.len() as u64, Some(shape(cell)))
        });
        let shapes = shapes.collect();
        NewColumn::new(name, Cells::Tiles { dtype, ndim, shapes })
    };
    let large = |name: &str, dtype| match rounding {
        // Visibilities of a single dish are no weights.
        Some(([vis, weights], together)) if name != REAL => {
            let cells = Cells::Rounded {
                dtype,
                shape: vec![parts[0].part.channels(), parts[0].part.polarizations.len()],
                how: if name == SPECTRUM { weights } else { vis },
                together,
            };
            NewColumn::new(name, cells)
        }
        _ => tiled(name, dtype, 2, |cell| cell.to_vec()),
    };
    let mut columns = vec![
        with_frame(
            arrays("UVW", "m", &[3], number(|small| &small.uvw)),
            "uvw",
            // No frame for all of them is right here, and casacore wants one.
            if DIRECTION_FRAMES.contains(&frame) {
                frame
            } else {
                "J2000"
            },
        ),
        tiled("FLAG", DataType::Bool, 2, |cell| cell.to_vec()),
        NewColumn::new(
            "FLAG_CATEGORY",
            Cells::Any {
                dtype: DataType::Bool,
                ndim: Some(3),
                values: vec![None; rows],
            },
        ),
        tiled("WEIGHT", DataType::Float, 1, |cell| vec![cell[1]]),
        tiled("SIGMA", DataType::Float, 1, |cell| vec![cell[1]]),
        ints("ANTENNA1", whole(|part| &part.small.antennas[0])),
        ints("ANTENNA2", whole(|part| &part.small.antennas[1])),
        ints("ARRAY_ID", zeros()),
        ints("DATA_DESC_ID", whole(|part| &part.kinds)),
        floats("EXPOSURE", "s", number(|small| &small.integration_time)),
        ints("FEED1", zeros()),
        ints("FEED2", zeros()),
        ints("FIELD_ID", whole(|part| &part.fields)),
        bools("FLAG_ROW", rows),
        floats("INTERVAL", "s", number(|small| &small.integration_time)),
        ints("OBSERVATION_ID", zeros()),
        ints("PROCESSOR_ID", none()),
        ints("SCAN_NUMBER", whole(|part| &part.small.scan)),
        ints("STATE_ID", none()),
        times("TIME"),
        times("TIME_CENTROID"),
    ];
    for name in data {
        let dtype = if *name == REAL {
            DataType::Float
        } else {
            DataType::Complex
        };
        columns.push(large(name, dtype));
    }
    if parts.iter().any(|part| part.part.has_channel_weights()) {
        columns.push(large(SPECTRUM, DataType::Float));
    }
    let mut keywords = Record::default();
    keywords.set("MS_VERSION", Value::Scalar(DataType::Float, Values::Float(vec![2.0])));
    let all = || {
        parts
            .iter()
            .flat_map(|part| part.small.time.iter().zip(&part.small.integration_time))
    };
    let begin = all()
        .map(|(time, length)| time - length / 2.0)
        .fold(f64::INFINITY, f64::min);
    let end = all()
        .map(|(time, length)| time + length / 2.0)
        .fold(f64::NEG_INFINITY, f64::max);
    let [begin, end] = if rows > 0 { [begin, end] } else { [0.0; 2] };
    Ok(NewTable {
        kind: "Measurement Set".to_owned(),
        readme: "This is a MeasurementSet Table holding measurements from a Telescope".to_owned(),
        keywords,
        rows: rows as u64,
        columns,
        subtables: vec![
            antennas(observation),
            table(
                "DATA_DESCRIPTION",
                vec![
                    bools("FLAG_ROW", setups.kinds.len()),
                    ints("POLARIZATION_ID", setups.kinds.iter().map(|kind| kind[1])),
                    ints("SPECTRAL_WINDOW_ID", setups.kinds.iter().map(|kind| kind[0])),
                ],
                setups.kinds.len(),
            ),
            feeds(observation, begin, clock),
            fields_of(&fields, begin, clock)?,
            flag_commands(clock),
            history(clock),
            observations(observation, [begin, end]),
            pointings(clock),
            polarizations(setups),
            processors(),
            windows(setups),
            states(),
        ],
    })
}

fn antennas(observation: &Observation) -> (String, NewTable) {
    let antennas = &observation.antennas;
    let count = antennas.names.len();
    let mut diameters = antennas.diameters.clone();
    diameters.resize(count, 0.0);
    let mut mounts = antennas.mounts.clone();
    mounts.resize(count, String::new());
    let place = |name, values: Vec<f64>| with_frame(arrays(name, "m", &[3], values), "position", "ITRF");
    let columns = vec![
        place("OFFSET", vec![0.0; 3 * count]),
        place("POSITION", antennas.positions.clone()),
        strings("TYPE", vec!["GROUND-BASED"; count]),
        floats("DISH_DIAMETER", "m", diameters),
        bools("FLAG_ROW", count),
        strings("MOUNT", mounts),
        strings("NAME", antennas.names.clone()),
        strings("STATION", antennas.names.clone()),
    ];
    table("ANTENNA", columns, count)
}

/// One feed for each antenna, with the receptors that its polarizations are from.
fn feeds(observation: &Observation, begin: f64, clock: &str) -> (String, NewTable) {
    let count = observation.antennas.names.len();
    let types = receptor_types(observation)
        .into_iter()
        .map(|own| Some((vec![2], own.map(String::from).to_vec())));
    let one = [1f32, 0.0].map(f32::to_ne_bytes).concat();
    let identity = [&one[..], &[0; 16], &one].concat();
    let response = Some((vec![2, 2], identity));
    let columns = vec![
        with_frame(
            with_unit(
                any(
                    "BEAM_OFFSET",
                    DataType::Double,
                    2,
                    vec![(vec![2, 2], vec![[0; 8]; 4]); count],
                ),
                "rad",
                Some(2),
            ),
            "direction",
            "J2000",
        ),
        with_frame(arrays("POSITION", "m", &[3], vec![0.0; 3 * count]), "position", "ITRF"),
        ints("ANTENNA_ID", 0..count as i32),
        ints("BEAM_ID", vec![-1; count]),
        ints("FEED_ID", vec![0; count]),
        floats("INTERVAL", "s", vec![0.0; count]),
        ints("NUM_RECEPTORS", vec![2; count]),
        ints("SPECTRAL_WINDOW_ID", vec![-1; count]),
        with_frame(floats("TIME", "s", vec![begin; count]), "epoch", clock),
        with_unit(
            any(
                "RECEPTOR_ANGLE",
                DataType::Double,
                1,
                vec![(vec![2], vec![[0; 8]; 2]); count],
            ),
            "rad",
            Some(2),
        ),
        NewColumn::new(
            "POL_RESPONSE",
            Cells::Any {
                dtype: DataType::Complex,
                ndim: Some(2),
                values: vec![response; count],
            },
        ),
        NewColumn::new(
            "POLARIZATION_TYPE",
            Cells::Texts {
                ndim: Some(1),
                values: types.collect(),
            },
        ),
    ];
    table("FEED", columns, count)
}

fn fields_of(fields: &[&Field], begin: f64, clock: &str) -> Result<(String, NewTable)> {
    let count = fields.len();
    let frame = |field: &Field| -> Result<Option<i32>> {
        let code = DIRECTION_FRAMES.iter().position(|frame| *frame == field.frame);
        if code.is_none() && !field.frame.is_empty() {
            return Err(unsupported!("casacore has no frame of directions {}", field.frame));
        }
        Ok(code.map(|code| code as i32))
    };
    let frames = fields.iter().map(|field| frame(field)).collect::<Result<Vec<_>>>()?;
    let is_same = frames.windows(2).all(|two| two[0] == two[1]);
    if !is_same && frames.contains(&None) {
        return Err(unsupported!(
            "some fields have a frame, and others none, which casacore does not have"
        ));
    }
    // The direction, and then how it changes.
    let polynomial = |field: &&Field| {
        let mut all = vec![field.direction];
        if let Some(Motion::Rates { rates, .. }) = &field.motion {
            all.extend(rates);
        }
        let numbers: Vec<_> = all.iter().flatten().map(|x| x.to_ne_bytes()).collect();
        (vec![all.len(), 2], numbers)
    };
    let names: Vec<_> = DIRECTION_FRAMES.iter().copied().zip(0..).collect();
    let directions = |name: &str, codes: &str| {
        let column = any(name, DataType::Double, 2, fields.iter().map(polynomial).collect());
        let column = with_unit(column, "rad", Some(2));
        match is_same {
            true => with_frame(column, "direction", fields.first().map_or("", |field| &field.frame)),
            false => with_frames(column, "direction", codes, &names),
        }
    };
    let start = |field: &&Field| match &field.motion {
        Some(Motion::Rates { start, .. }) => *start,
        _ => begin,
    };
    let rates = |field: &&Field| match &field.motion {
        Some(Motion::Rates { rates, .. }) => rates.len() as i32,
        _ => 0,
    };
    let mut columns = vec![
        directions("DELAY_DIR", "DelayDir_Ref"),
        directions("PHASE_DIR", "PhaseDir_Ref"),
        directions("REFERENCE_DIR", "RefDir_Ref"),
        strings("CODE", vec![""; count]),
        bools("FLAG_ROW", count),
        strings("NAME", fields.iter().map(|field| field.name.as_str())),
        ints("NUM_POLY", fields.iter().map(rates)),
        ints("SOURCE_ID", vec![-1; count]),
        with_frame(floats("TIME", "s", fields.iter().map(start)), "epoch", clock),
    ];
    if !is_same {
        for name in ["DelayDir_Ref", "PhaseDir_Ref", "RefDir_Ref"] {
            columns.push(ints(name, frames.iter().flatten().copied()));
        }
    }
    Ok(table("FIELD", columns, count))
}

fn flag_commands(clock: &str) -> (String, NewTable) {
    let nothing: [&str; 0] = [];
    let columns = vec![
        bools("APPLIED", 0),
        strings("COMMAND", nothing),
        floats("INTERVAL", "s", []),
        ints("LEVEL", []),
        strings("REASON", nothing),
        ints("SEVERITY", []),
        with_frame(floats("TIME", "s", []), "epoch", clock),
        strings("TYPE", nothing),
    ];
    table("FLAG_CMD", columns, 0)
}

fn texts(name: &str, count: usize) -> NewColumn {
    let values = vec![Some((vec![1], vec![String::new()])); count];
    NewColumn::new(name, Cells::Texts { ndim: Some(1), values })
}

fn history(clock: &str) -> (String, NewTable) {
    let nothing: [&str; 0] = [];
    let columns = vec![
        texts("APP_PARAMS", 0),
        texts("CLI_COMMAND", 0),
        strings("APPLICATION", nothing),
        strings("MESSAGE", nothing),
        ints("OBJECT_ID", []),
        ints("OBSERVATION_ID", []),
        strings("ORIGIN", nothing),
        strings("PRIORITY", nothing),
        with_frame(floats("TIME", "s", []), "epoch", clock),
    ];
    table("HISTORY", columns, 0)
}

fn observations(observation: &Observation, range: [f64; 2]) -> (String, NewTable) {
    let clock = observation.time_scale.as_str();
    let columns = vec![
        with_frame(arrays("TIME_RANGE", "s", &[2], range), "epoch", clock),
        texts("LOG", 1),
        texts("SCHEDULE", 1),
        bools("FLAG_ROW", 1),
        strings("OBSERVER", [""]),
        strings("PROJECT", [""]),
        with_frame(floats("RELEASE_DATE", "s", [0.0]), "epoch", clock),
        strings("SCHEDULE_TYPE", [""]),
        strings("TELESCOPE_NAME", [observation.telescope.as_str()]),
    ];
    table("OBSERVATION", columns, 1)
}

fn pointings(clock: &str) -> (String, NewTable) {
    let nothing: [&str; 0] = [];
    let directions = |name| {
        let column = with_unit(any::<8>(name, DataType::Double, 2, Vec::new()), "rad", Some(2));
        with_frame(column, "direction", "J2000")
    };
    let times = |name| with_frame(floats(name, "s", []), "epoch", clock);
    let columns = vec![
        directions("DIRECTION"),
        ints("ANTENNA_ID", []),
        floats("INTERVAL", "s", []),
        strings("NAME", nothing),
        ints("NUM_POLY", []),
        directions("TARGET"),
        times("TIME"),
        times("TIME_ORIGIN"),
        bools("TRACKING", 0),
    ];
    table("POINTING", columns, 0)
}

fn polarizations(setups: &Setups) -> (String, NewTable) {
    let all = &setups.polarizations;
    let codes = |codes: &Vec<i32>| (vec![codes.len()], codes.iter().map(|code| code.to_ne_bytes()).collect());
    let products = |codes: &Vec<i32>| {
        let name = |code: &i32| usize::try_from(*code - 1).ok().and_then(|i| POLARIZATIONS.get(i));
        // Stokes parameters are no product of two receptors.
        let product = |code| name(code).and_then(|name| receptors(name)).unwrap_or([0; 2]);
        let numbers = codes
            .iter()
            .flat_map(product)
            .map(|receptor| (receptor as i32).to_ne_bytes());
        (vec![codes.len(), 2], numbers.collect())
    };
    let columns = vec![
        any("CORR_TYPE", DataType::Int, 1, all.iter().map(codes).collect()),
        any("CORR_PRODUCT", DataType::Int, 2, all.iter().map(products).collect()),
        bools("FLAG_ROW", all.len()),
        ints("NUM_CORR", all.iter().map(|codes| codes.len() as i32)),
    ];
    table("POLARIZATION", columns, all.len())
}

fn processors() -> (String, NewTable) {
    let nothing: [&str; 0] = [];
    let columns = vec![
        bools("FLAG_ROW", 0),
        ints("MODE_ID", []),
        strings("TYPE", nothing),
        ints("TYPE_ID", []),
        strings("SUB_TYPE", nothing),
    ];
    table("PROCESSOR", columns, 0)
}

fn states() -> (String, NewTable) {
    let nothing: [&str; 0] = [];
    let columns = vec![
        floats("CAL", "K", []),
        bools("FLAG_ROW", 0),
        floats("LOAD", "K", []),
        strings("OBS_MODE", nothing),
        bools("REF", 0),
        bools("SIG", 0),
        ints("SUB_SCAN", []),
    ];
    table("STATE", columns, 0)
}

fn windows(setups: &Setups) -> (String, NewTable) {
    let (all, count) = (&setups.windows, setups.windows.len());
    let names: Vec<_> = FREQUENCY_FRAMES
        .iter()
        .copied()
        .zip(0..)
        .chain([("Undefined", UNDEFINED)])
        .collect();
    let numbers = |name: &str, of: fn(&Window) -> &[f64]| {
        let cell = |window| {
            (
                vec![of(window).len()],
                of(window).iter().map(|x| x.to_ne_bytes()).collect(),
            )
        };
        with_unit(
            any(name, DataType::Double, 1, all.iter().map(cell).collect()),
            "Hz",
            None,
        )
    };
    let with_frames = |column| with_frames(column, "frequency", "MEAS_FREQ_REF", &names);
    let total = |window: &Window| window.widths.iter().map(|width| width.abs()).sum::<f64>();
    let is_upward = |window: &Window| i32::from(window.widths[0] >= 0.0);
    let columns = vec![
        ints("MEAS_FREQ_REF", all.iter().map(|window| window.frame)),
        with_frames(numbers("CHAN_FREQ", |window| &window.frequencies)),
        with_frames(floats(
            "REF_FREQUENCY",
            "Hz",
            all.iter().map(|window| window.frequencies[0]),
        )),
        numbers("CHAN_WIDTH", |window| &window.widths),
        numbers("EFFECTIVE_BW", |window| &window.widths),
        numbers("RESOLUTION", |window| &window.widths),
        bools("FLAG_ROW", count),
        ints("FREQ_GROUP", vec![0; count]),
        strings("FREQ_GROUP_NAME", vec![""; count]),
        ints("IF_CONV_CHAIN", vec![0; count]),
        strings("NAME", vec![""; count]),
        ints("NET_SIDEBAND", all.iter().map(is_upward)),
        ints("NUM_CHAN", all.iter().map(|window| window.frequencies.len() as i32)),
        floats("TOTAL_BANDWIDTH", "Hz", all.iter().map(total)),
    ];
    table("SPECTRAL_WINDOW", columns, count)
}
