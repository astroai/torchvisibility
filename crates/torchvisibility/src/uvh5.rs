//! UVH5: visibilities in HDF5, as pyuvdata writes them.
//!
//! <https://github.com/RadioAstronomySoftwareGroup/pyuvdata/blob/main/docs/references/uvh5_memo.pdf> describes it.
//!
//! These files count a baseline from the first antenna to the second one, where Measurement Sets and UVFITS do it the
//! other way round. So the same measurement has the other sign in `uvw` and in the imaginary part of the visibilities.
//! We return all formats in the way of the Measurement Set.

use std::collections::HashMap;
use std::fs;
use std::ops::Range;
use std::panic::resume_unwind;
use std::path::Path;
use std::sync::Arc;
use std::thread;

use bolide_base::lock::Lock;
use bolide_base::{Array, DType, Error, Result, Source, pool, slow, steady};
use bolide_far::{FarFile, Store};
use casatable::{Rows, Span};
use torchhdf5::{Ask, Axis, Dataset, File, Group, Object, Place, Request, Texts, Values, load_many, whole};

use crate::convert::{Number, convert};
use crate::error::{damaged, unsupported};
use crate::motion::{Directions, Motion};
use crate::observation::{
    Antennas, Field, Later, Observation, Options, Part, Quantity, Reader, Selection, filled, frame,
};

/// The Julian Date at the beginning of the Modified Julian Date.
const JULIAN: f64 = 2_400_000.5;
const DAY: f64 = 86400.0;
const FLOATS: [DType; 3] = [DType::Float16, DType::Float32, DType::Float64];
const WHOLE: [DType; 8] = [
    DType::Int8,
    DType::Int16,
    DType::Int32,
    DType::Int64,
    DType::UInt8,
    DType::UInt16,
    DType::UInt32,
    DType::UInt64,
];
/// So many bytes are the work of one thread at a time.
const PART: usize = 1 << 20;
/// Datasets about the file have fewer bytes than this, and those with a number for each row have more.
const SMALL: u64 = 1 << 16;

/// How every file in HDF5 begins.
pub const START: &[u8] = b"\x89HDF\r\n\x1a\n";

pub fn open(path: &Path, options: Options) -> Result<Observation> {
    let disk = fs::File::open(path).map_err(|error| Error::io(path, &error))?;
    let file = File::open(path, how(options))?;
    read(path, &file, Some(disk), slow::may_be_very_slow())
}

fn how(options: Options) -> torchhdf5::Options {
    torchhdf5::Options {
        while_written: options.while_written,
        ..Default::default()
    }
}

/// Open what a store has, if that is a file in HDF5.
pub fn open_from(store: Arc<dyn Store>, name: &Path, options: Options) -> Result<Option<Observation>> {
    // Whoever cannot read this has something else, or nothing.
    let Ok(far) = FarFile::open(store).map(Arc::new) else {
        return Ok(None);
    };
    match File::new(Place::Far(far.clone()), None, how(options)) {
        Ok(file) => read(name, &file, None, true).map(Some),
        // To look at its first bytes before would be one more answer to wait for.
        Err(error) => {
            let mut start = [0; START.len()];
            let is_hdf5 = far.read_at(&mut start, 0).is_ok() && start == START;
            if is_hdf5 {
                Err(error.at(name.display()))
            } else {
                Ok(None)
            }
        }
    }
}

/// `is_far` says that every answer takes a while.
fn read(path: &Path, file: &Arc<File>, disk: Option<fs::File>, is_far: bool) -> Result<Observation> {
    let known = Arc::new(if is_far {
        bring(file).unwrap_or_default()
    } else {
        Known::new()
    });
    let part = |name: &str| {
        let group = group(&file.root(), name)?;
        Ok::<_, Error>(group.map(|group| Header::new(group, name.to_owned(), &known)))
    };
    let open = || match (part("Header")?, part("Data")?) {
        (Some(header), Some(data)) => observation(path, &header, &data, disk),
        _ => Err(unsupported!(
            "this is a file in HDF5, but it has no visibilities as in UVH5. torchhdf5 reads it"
        )),
    };
    open().map_err(|error| error.at(path.display()))
}

/// Values of small datasets, by their paths.
type Known = HashMap<String, Values>;

/// Everything about the file with a few questions, and not one after the other. None if something is wrong there. Then
/// whoever needs that finds out what it is.
fn bring(file: &Arc<File>) -> Result<Known> {
    let small = file
        .root()
        .walk()?
        .into_iter()
        .filter_map(|(path, object)| match object {
            Object::Dataset(dataset) if is_needed(&path) && dataset.about.bytes() < SMALL => Some((path, dataset)),
            _ => None,
        });
    let (paths, datasets): (Vec<_>, Vec<_>) = small.unzip();
    let found = load_many(&datasets, Some(1))?.into_iter().map(|mut parts| parts.pop());
    let found = paths.into_iter().zip(found);
    Ok(found.filter_map(|(path, part)| Some((path, part?.values))).collect())
}

fn is_needed(path: &str) -> bool {
    path.starts_with("Header/") && path != "Header/history" && !path.starts_with("Header/extra_keywords/")
}

fn group(parent: &Group, name: &str) -> Result<Option<Group>> {
    Ok(match parent.get(name)? {
        Some(Object::Group(group)) => Some(group),
        _ => None,
    })
}

fn observation(path: &Path, header: &Header, data: &Header, disk: Option<fs::File>) -> Result<Observation> {
    if header.dataset("flex_spw_polarization_array")?.is_some() {
        return Err(unsupported!("every spectral window has polarizations of its own"));
    }
    let numbers = header.expect::<i64>("antenna_numbers")?;
    let antennas = antennas(header, numbers.len())?;
    let vis = data
        .dataset("visdata")?
        .ok_or_else(|| damaged!("there are no visibilities"))?;
    let has_windows_axis = vis.about.shape().len() == 4;
    let rows = vis.about.shape().first().copied().unwrap_or(0);
    let frequencies = header.expect::<f64>("freq_array")?;
    let polarizations = header.expect::<i64>("polarization_array")?;
    let polarizations = polarizations
        .iter()
        .map(|&code| crate::uvfits::polarization(code as f64));
    let polarizations = polarizations.collect::<Result<Vec<_>>>()?;
    let mut shape = vec![rows, frequencies.len() as u64, polarizations.len() as u64];
    if has_windows_axis {
        // Older files have an axis for spectral windows, of which there was only one.
        shape.insert(1, 1);
    }
    let vis = Large::new(vis, &shape, &[DType::Complex64, DType::Complex128])?;
    let large = |name, types: &[DType]| {
        let dataset = data.dataset(name)?;
        let large = dataset.map(|dataset| Large::new(dataset, &shape, types)).transpose();
        large.map_err(|error| error.at(name))
    };
    let small = |name, shape: &[u64]| match header.dataset(name)? {
        Some(dataset) if dataset.about.shape() == shape => Ok(dataset),
        Some(dataset) => Err(damaged!(
            "{name} has the shape {:?}, and not {shape:?}",
            dataset.about.shape()
        )),
        None => Err(damaged!("there is no {name}")),
    };
    let (fields, field_places) = fields(header)?;
    let has_places = header.dataset("phase_center_id_array")?.is_some();
    let common = Arc::new(Common {
        is_far: disk.is_none(),
        disk,
        fields: Arc::new(fields.into()),
        flags: large("flags", &[&[DType::Bool][..], &WHOLE].concat())?,
        weights: large("nsamples", &[&FLOATS[..], &WHOLE].concat())?,
        vis,
        uvw: small("uvw_array", &[rows, 3])?,
        time: small("time_array", &[rows])?,
        integration_time: small("integration_time", &[rows])?,
        antennas: [small("ant_1_array", &[rows])?, small("ant_2_array", &[rows])?],
        antenna_places: numbers.into_iter().zip(0..).collect(),
        places: has_places
            .then(|| small("phase_center_id_array", &[rows]))
            .transpose()?,
        field_places,
    });
    Ok(Observation {
        path: path.to_owned(),
        format: "UVH5",
        telescope: header.text("telescope_name")?.unwrap_or_default(),
        antennas,
        fields: common.fields.clone(),
        scan_names: Vec::new(),
        time_scale: header
            .text("timesys")?
            .map_or("UTC".to_owned(), |scale| scale.to_uppercase()),
        parts: parts(path, header, &common, frequencies, &polarizations, rows)?,
    })
}

/// One part for each spectral window.
fn parts(
    path: &Path,
    header: &Header,
    common: &Arc<Common>,
    frequencies: Vec<f64>,
    polarizations: &[String],
    rows: u64,
) -> Result<Vec<Arc<Part>>> {
    let count = frequencies.len();
    let mut widths = header.expect::<f64>("channel_width")?;
    if widths.len() == 1 {
        widths = vec![widths[0]; count];
    }
    let windows = header
        .numbers::<i64>("flex_spw_id_array")?
        .unwrap_or_else(|| vec![0; count]);
    if widths.len() != count || windows.len() != count {
        return Err(damaged!(
            "not all of the {count} channels have a width and a spectral window"
        ));
    }
    let mut parts = Vec::new();
    let mut seen = Vec::new();
    let mut start = 0;
    for channels in windows.chunk_by(|a, b| a == b) {
        let range = start..start + channels.len();
        start = range.end;
        if seen.contains(&channels[0]) {
            return Err(unsupported!(
                "the channels of the spectral window {} do not follow each other",
                channels[0]
            ));
        }
        seen.push(channels[0]);
        parts.push(Arc::new(Part {
            path: path.to_owned(),
            frequency_frame: String::new(),
            frequencies: frequencies[range.clone()].to_vec(),
            channel_widths: widths[range.clone()].to_vec(),
            polarizations: polarizations.to_vec(),
            mixed_polarizations: Vec::new(),
            data: vec!["visdata".to_owned()],
            rows,
            fields: common.fields.clone(),
            reader: Box::new(Window {
                common: common.clone(),
                start: range.start,
            }),
        }));
    }
    Ok(parts)
}

/// A group with numbers and texts about the file.
struct Header {
    group: Group,
    path: String,
    /// What has come already.
    known: Arc<Known>,
}

impl Header {
    fn new(group: Group, path: String, known: &Arc<Known>) -> Header {
        let known = known.clone();
        Header { group, path, known }
    }

    fn known(&self, name: &str) -> Option<&Values> {
        self.known.get(&format!("{}/{name}", self.path))
    }

    fn inner(&self, name: &str) -> Result<Option<Header>> {
        let group = group(&self.group, name)?;
        Ok(group.map(|group| Header::new(group, format!("{}/{name}", self.path), &self.known)))
    }

    fn dataset(&self, name: &str) -> Result<Option<Dataset>> {
        Ok(match self.group.get(name)? {
            Some(Object::Dataset(dataset)) if !dataset.about.space.is_null => Some(dataset),
            _ => None,
        })
    }

    /// All numbers of a small dataset, in a type that has all of their values.
    fn numbers<T: Number>(&self, name: &str) -> Result<Option<Vec<T>>> {
        if let Some(Values::Numbers(numbers)) = self.known(name)
            && let Some(numbers) = T::all(numbers)
        {
            return Ok(Some(numbers));
        }
        let Some(dataset) = self.dataset(name)? else {
            return Ok(None);
        };
        let read = || {
            let shape = dataset.about.shape();
            let count = shape.iter().product::<u64>() as usize;
            let mut numbers = Array::new(T::DTYPE, &[count])?;
            dataset.load_into(numbers.bytes_mut(), &[whole(shape)], ask(T::DTYPE), Some(1))?;
            Ok(Some(numbers.numbers::<T>().to_vec()))
        };
        read().map_err(|error: Error| error.at(name))
    }

    fn expect<T: Number>(&self, name: &str) -> Result<Vec<T>> {
        self.numbers(name)?.ok_or_else(|| damaged!("there is no {name}"))
    }

    fn number(&self, name: &str) -> Result<Option<f64>> {
        Ok(self.numbers(name)?.and_then(|numbers| numbers.first().copied()))
    }

    fn texts(&self, name: &str) -> Result<Option<Vec<String>>> {
        let all = |texts: &Texts| {
            let text = |text: &[u8]| String::from_utf8_lossy(text).trim_end_matches('\0').to_owned();
            Some(texts.iter().map(text).collect())
        };
        if let Some(Values::Texts(texts)) = self.known(name) {
            return Ok(all(texts));
        }
        let Some(dataset) = self.dataset(name)? else {
            return Ok(None);
        };
        match dataset
            .load_all()
            .map_err(|error| error.at(name))?
            .pop()
            .map(|part| part.values)
        {
            Some(Values::Texts(texts)) => Ok(all(&texts)),
            _ => Err(damaged!("{name} is no text")),
        }
    }

    fn text(&self, name: &str) -> Result<Option<String>> {
        Ok(self.texts(name)?.and_then(|texts| texts.into_iter().next()))
    }
}

fn ask(dtype: DType) -> Ask {
    Ask {
        column: 0,
        dtype: Some(dtype),
    }
}

fn antennas(header: &Header, count: usize) -> Result<Antennas> {
    let names = header
        .texts("antenna_names")?
        .ok_or_else(|| damaged!("there are no antenna_names"))?;
    let mut positions = header.expect::<f64>("antenna_positions")?;
    let diameters = header.numbers::<f64>("antenna_diameters")?.unwrap_or_default();
    if names.len() != count || positions.len() != 3 * count || !diameters.is_empty() && diameters.len() != count {
        return Err(damaged!(
            "not all of the {count} antennas have a name, a position and a diameter"
        ));
    }
    let centre = centre(header)?;
    for position in positions.as_chunks_mut::<3>().0 {
        *position = std::array::from_fn(|axis| position[axis] + centre[axis]);
    }
    Ok(Antennas {
        names,
        positions,
        diameters,
    })
}

/// Where the telescope is, in metres from the centre of the Earth.
fn centre(header: &Header) -> Result<[f64; 3]> {
    if let Some(body) = header
        .text("telescope_frame")?
        .filter(|frame| !frame.eq_ignore_ascii_case("itrs"))
    {
        return Err(unsupported!(
            "the antennas have places in the frame {body}, and not on the Earth"
        ));
    }
    if let Some(&[x, y, z]) = header.numbers::<f64>("telescope_location")?.as_deref() {
        return Ok([x, y, z]);
    }
    let number = |name| header.number(name)?.ok_or_else(|| damaged!("there is no {name}"));
    let (latitude, longitude, altitude) = (number("latitude")?, number("longitude")?, number("altitude")?);
    // The ellipsoid WGS84: its radius at the equator, and how much it is flattened.
    let (radius, flattening) = (6_378_137.0, 1.0 / 298.257_223_563);
    let squared = flattening * (2.0 - flattening);
    let (sin, cos) = latitude.to_radians().sin_cos();
    let (sin_longitude, cos_longitude) = longitude.to_radians().sin_cos();
    let normal = radius / (1.0 - squared * sin * sin).sqrt();
    let from_axis = (normal + altitude) * cos;
    Ok([
        from_axis * cos_longitude,
        from_axis * sin_longitude,
        (normal * (1.0 - squared) + altitude) * sin,
    ])
}

/// The fields, and the place of each by the number that the rows have for it.
fn fields(header: &Header) -> Result<(Vec<Field>, HashMap<i64, i32>)> {
    let Some(catalog) = header.inner("phase_center_catalog")? else {
        return Ok((vec![only_field(header)?], HashMap::new()));
    };
    let (mut fields, mut places) = (Vec::new(), HashMap::new());
    for name in catalog.group.names()? {
        let (number, field) = match catalog.inner(&name)? {
            Some(about) => {
                let number = name
                    .parse()
                    .map_err(|_| damaged!("a phase center has the number {name:?}"))?;
                let kind = about.text("cat_type")?.unwrap_or_default();
                let all = |name| Ok::<_, Error>(about.numbers::<f64>(name)?.unwrap_or_default());
                let (times, angles) = (all("cat_times")?, [all("cat_lon")?, all("cat_lat")?]);
                let field = Field {
                    name: about.text("cat_name")?.unwrap_or_default(),
                    motion: (kind == "ephem").then(|| motion(&times, &angles)),
                    direction: direction(&kind, angles.map(|all| all.first().copied().unwrap_or(f64::NAN))),
                    frame: frame(
                        &about.text("cat_frame")?.unwrap_or_default(),
                        about.number("cat_epoch")?,
                    ),
                };
                (number, field)
            }
            None => older_field(&catalog, name)?,
        };
        places.insert(number, fields.len() as i32);
        fields.push(field);
    }
    Ok((fields, places))
}

/// The directions of something that moves. pyuvdata lays curves of its own through them for the times in between, and
/// nothing describes these.
fn motion(times: &[f64], angles: &[Vec<f64>; 2]) -> Motion {
    let [longitudes, latitudes] = angles;
    let same = [longitudes, latitudes].iter().all(|all| all.len() == times.len());
    let all = times.iter().zip(longitudes.iter().zip(latitudes));
    let all = all.map(|(time, (&longitude, &latitude))| (seconds(*time), [longitude, latitude]));
    match Directions::new(all.collect()).filter(|_| same) {
        Some(directions) => Motion::Each(directions),
        None => Motion::Unknown(damaged!("its times and directions contradict each other")),
    }
}

/// Without a direction in the sky, the telescope looks straight up.
fn direction(kind: &str, angles: [f64; 2]) -> [f64; 2] {
    match kind {
        "unprojected" | "driftscan" if angles.iter().any(|angle| angle.is_nan()) => [0.0, std::f64::consts::FRAC_PI_2],
        _ => angles,
    }
}

/// For some time, every entry of the catalog was a text in JSON.
fn older_field(catalog: &Header, name: String) -> Result<(i64, Field)> {
    let text = catalog.text(&name)?.unwrap_or_default();
    let wrong = || damaged!("the entry of {name} in the catalog of phase centers is {text:?}");
    let about: zarray::Value = text.parse().map_err(|_| wrong())?;
    let number = |key: &str| {
        let value = about.get(key)?;
        value.as_f64().or_else(|| value.as_array()?.first()?.as_f64())
    };
    let all = |key: &str| {
        let values = about.get(key).and_then(zarray::Value::as_array);
        values
            .into_iter()
            .flatten()
            .filter_map(|value| value.as_f64())
            .collect::<Vec<_>>()
    };
    let word = |key: &str| about.get(key).and_then(zarray::Value::as_str).unwrap_or_default();
    let angles = ["cat_lon", "cat_lat"].map(|key| number(key).unwrap_or(f64::NAN));
    let field = Field {
        direction: direction(word("cat_type"), angles),
        frame: frame(word("cat_frame"), number("cat_epoch")),
        name: name.clone(),
        motion: (word("cat_type") == "ephem").then(|| motion(&all("cat_times"), &["cat_lon", "cat_lat"].map(all))),
    };
    Ok((number("cat_id").ok_or_else(wrong)? as i64, field))
}

/// The field of files that say nothing about several of them.
fn only_field(header: &Header) -> Result<Field> {
    let name = header.text("object_name")?.unwrap_or_default();
    if header.text("phase_type")?.as_deref() != Some("phased") {
        return Ok(Field {
            name,
            direction: direction("unprojected", [f64::NAN; 2]),
            frame: frame("altaz", None),
            motion: None,
        });
    }
    let angle = |name| header.number(name)?.ok_or_else(|| damaged!("there is no {name}"));
    Ok(Field {
        name,
        direction: [angle("phase_center_ra")?, angle("phase_center_dec")?],
        frame: frame(
            &header.text("phase_center_frame")?.unwrap_or("icrs".to_owned()),
            header.number("phase_center_epoch")?,
        ),
        motion: None,
    })
}

/// A dataset with a number for each row, channel and polarization.
struct Large {
    dataset: Dataset,
    dtype: DType,
}

impl Large {
    /// If it has this shape and one of these types.
    fn new(dataset: Dataset, shape: &[u64], types: &[DType]) -> Result<Large> {
        let about = &dataset.about;
        if about.shape() != shape {
            return Err(damaged!(
                "a dataset has the shape {:?}, and not {shape:?}",
                about.shape()
            ));
        }
        let dtype = match &*about.columns {
            // Correlators write whole numbers. Floats of 32 bits have all numbers of 16 bits, but not all larger ones.
            _ if about.is_pair() && about.datatype.size <= 4 => DType::Complex64,
            _ if about.is_pair() => DType::Complex128,
            [column] => column.dtype()?,
            _ => return Err(unsupported!("a dataset has several numbers at each place")),
        };
        if !types.contains(&dtype) {
            return Err(unsupported!("a dataset has numbers of the type {}", dtype.name()));
        }
        Ok(Large { dataset, dtype })
    }

    fn read(&self, axes: Vec<Axis>, out: &mut [u8], threads: usize) -> Result<()> {
        let requests = [Request::new(axes)];
        if self.dataset.about.is_pair() {
            return self.dataset.load_pairs_into(out, &requests, self.dtype, Some(threads));
        }
        self.dataset.load_into(out, &requests, ask(self.dtype), Some(threads))
    }
}

/// What all parts read from.
struct Common {
    /// The file, if another program can change it.
    disk: Option<fs::File>,
    /// Whether the file is on a server, so that all quantities have to ask at the same time.
    is_far: bool,
    vis: Large,
    flags: Option<Large>,
    weights: Option<Large>,
    uvw: Dataset,
    time: Dataset,
    integration_time: Dataset,
    antennas: [Dataset; 2],
    /// The place of an antenna by its number, and the same for fields.
    antenna_places: HashMap<i64, i32>,
    places: Option<Dataset>,
    fields: Arc<Later<Vec<Field>>>,
    field_places: HashMap<i64, i32>,
}

struct Window {
    common: Arc<Common>,
    /// The first of its channels.
    start: usize,
}

impl Reader for Window {
    fn has(&self, quantity: Quantity, _data: usize) -> bool {
        match quantity {
            Quantity::Flags => self.common.flags.is_some(),
            Quantity::Weights => self.common.weights.is_some(),
            Quantity::Scan => false,
            _ => true,
        }
    }

    fn dtype(&self, quantity: Quantity, _data: usize) -> DType {
        match quantity {
            Quantity::Vis => self.common.vis.dtype,
            Quantity::Flags => DType::Bool,
            Quantity::Weights => self
                .common
                .weights
                .as_ref()
                .map_or(DType::Float32, |weights| weights.dtype),
            Quantity::Uvw | Quantity::Time | Quantity::IntegrationTime | Quantity::Direction => DType::Float64,
            Quantity::Antenna1 | Quantity::Antenna2 | Quantity::Field | Quantity::Scan => DType::Int32,
        }
    }

    fn read(&self, selection: &Selection, mut outputs: Vec<(Quantity, &mut [u8])>, threads: usize) -> Result<()> {
        // Each dataset is from one version of the file anyway, and with this all of them are from the same one.
        let once = || {
            let all = outputs.iter_mut().map(|(quantity, out)| (*quantity, &mut **out));
            let read = || self.read_all(selection, all.collect(), threads);
            steady::watch(self.common.disk.as_ref().as_slice(), read)?;
            Ok(filled(&outputs))
        };
        steady::steady(once).map_err(|error| match self.common.vis.dataset.file.path() {
            Some(path) => error.at(path.display()),
            None => error,
        })?;
        Ok(())
    }
}

impl Window {
    fn read_all(&self, selection: &Selection, outputs: Vec<(Quantity, &mut [u8])>, threads: usize) -> Result<()> {
        let common = &*self.common;
        let rows = match &selection.rows {
            Rows::Range(Range { start, end }) => Axis::Range {
                start: *start,
                step: 1,
                count: (end - start) as usize,
            },
            Rows::List(rows) => Axis::of(rows),
        };
        let axis = |span: Span, start| Axis::Range {
            start: (start + span.start) as u64,
            step: span.step as u64,
            count: span.count,
        };
        let mut large = vec![
            rows.clone(),
            axis(selection.channels, self.start),
            axis(selection.polarizations, 0),
        ];
        if common.vis.dataset.about.shape().len() == 4 {
            large.insert(
                1,
                axis(
                    Span {
                        start: 0,
                        count: 1,
                        step: 1,
                    },
                    0,
                ),
            );
        }
        let small = |dataset: &Dataset, dtype, axes, out: &mut [u8]| {
            dataset.load_into(out, &[Request::new(axes)], ask(dtype), Some(threads))
        };
        let places = |dataset: &Dataset, places: &HashMap<i64, i32>, what, out: &mut [u8]| {
            let mut numbers = Array::new(DType::Int64, &[rows.count()])?;
            small(dataset, DType::Int64, vec![rows.clone()], numbers.bytes_mut())?;
            for (number, out) in numbers.numbers::<i64>().iter().zip(out.as_chunks_mut().0) {
                let place = places
                    .get(number)
                    .ok_or_else(|| damaged!("there is no {what} with the number {number}"))?;
                *out = place.to_ne_bytes();
            }
            Ok(())
        };
        let one = |(quantity, out): (Quantity, &mut [u8])| {
            match quantity {
                Quantity::Vis => {
                    common.vis.read(large.clone(), out, threads)?;
                    conjugate(out, common.vis.dtype, threads)?;
                }
                Quantity::Flags => match &common.flags {
                    Some(flags) if flags.dtype != DType::Bool => {
                        let mut numbers = Array::new(flags.dtype, &[out.len()])?;
                        flags.read(large.clone(), numbers.bytes_mut(), threads)?;
                        convert(numbers.bytes(), flags.dtype, out, DType::Bool, threads)?;
                    }
                    Some(flags) => flags.read(large.clone(), out, threads)?,
                    None => {}
                },
                Quantity::Weights => {
                    let mut weights = common.weights.iter();
                    weights.try_for_each(|weights| weights.read(large.clone(), out, threads))?;
                }
                Quantity::Uvw => {
                    let all = Axis::Range {
                        start: 0,
                        step: 1,
                        count: 3,
                    };
                    small(&common.uvw, DType::Float64, vec![rows.clone(), all], out)?;
                    each(out, |metres: f64| -metres);
                }
                Quantity::Time => {
                    small(&common.time, DType::Float64, vec![rows.clone()], out)?;
                    each(out, seconds);
                }
                Quantity::IntegrationTime => {
                    small(&common.integration_time, DType::Float64, vec![rows.clone()], out)?;
                }
                Quantity::Antenna1 => places(&common.antennas[0], &common.antenna_places, "antenna", out)?,
                Quantity::Antenna2 => places(&common.antennas[1], &common.antenna_places, "antenna", out)?,
                Quantity::Field => match &common.places {
                    Some(fields) => places(fields, &common.field_places, "phase center", out)?,
                    None => out.fill(0),
                },
                // `Part` finds the directions.
                Quantity::Scan | Quantity::Direction => {}
            }
            Ok(())
        };
        if common.is_far {
            at_once(outputs, one)
        } else if slow::is_slow() {
            slow::run_each(outputs, 1, one)
        } else {
            outputs.into_iter().try_for_each(one)
        }
    }
}

/// Call `work` with all of these at the same time, for work that waits for a server. [`slow::run_each`] begins with one
/// thread, and finds out first whether others are of use.
fn at_once<T: Send>(all: Vec<T>, work: impl Fn(T) -> Result<()> + Sync) -> Result<()> {
    let count = all.len();
    let left = Lock::new(all.into_iter());
    let work = || {
        loop {
            // The lock is open again after this line.
            let Some(one) = left.lock().next() else { return Ok(()) };
            work(one)?;
        }
    };
    thread::scope(|scope| {
        // Without these, the first thread does all of it.
        let others = (1..count).map_while(|_| thread::Builder::new().spawn_scoped(scope, work).ok());
        let others: Vec<_> = others.collect();
        let first = work();
        let others = others
            .into_iter()
            .map(|other| other.join().unwrap_or_else(|panic| resume_unwind(panic)));
        others.fold(first, Result::and)
    })
}

/// The time of a Julian Date.
fn seconds(days: f64) -> f64 {
    (days - JULIAN) * DAY
}

fn each(bytes: &mut [u8], change: impl Fn(f64) -> f64) {
    for number in bytes.as_chunks_mut().0 {
        *number = change(f64::from_ne_bytes(*number)).to_ne_bytes();
    }
}

/// Turn the sign of all imaginary parts.
fn conjugate(bytes: &mut [u8], dtype: DType, threads: usize) -> Result<()> {
    pool::run_each(bytes.chunks_mut(PART).collect(), threads, |bytes: &mut [u8]| {
        match dtype {
            DType::Complex64 => bytes.as_chunks_mut::<8>().0.iter_mut().for_each(|[.., a, b, c, d]| {
                [*a, *b, *c, *d] = (-f32::from_ne_bytes([*a, *b, *c, *d])).to_ne_bytes();
            }),
            _ => bytes
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .for_each(|[.., a, b, c, d, e, f, g, h]| {
                    [*a, *b, *c, *d, *e, *f, *g, *h] =
                        (-f64::from_ne_bytes([*a, *b, *c, *d, *e, *f, *g, *h])).to_ne_bytes();
                }),
        }
        Ok(())
    })
}
