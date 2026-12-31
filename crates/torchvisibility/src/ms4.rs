//! Version 4 of the Measurement Set: a folder of Zarr with a group for each part of the observation.
//!
//! <https://xradio.readthedocs.io/en/latest/measurement_set/schema.html> describes it. This was written for its version
//! 4.0.2.
//!
//! A part is a grid of times and baselines. A row here is one place of this grid, and the baseline changes fastest. Where
//! the telescope has nothing for a baseline at some time, all its numbers are NaN. The files do not flag these rows, but
//! we do.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet, VecDeque};
use std::iter;
use std::path::PathBuf;
use std::slice;
use std::sync::Arc;

use bolide_base::{DType, Result, pool, slow};
use bolide_far::Asked;
use bolide_gather::{meanwhile, repeat};
use torchzarr::{Along, Array, Group, Map, Span, Value};

use crate::convert::{convert, span};
use crate::error::{damaged, unsupported};
use crate::motion::{Directions, Motion};
use crate::observation::{
    Antennas, Field, Format, Later, Observation, Part, Quantity, Reader, Selection, frame, frequency_frame, mounts,
};

const DAY: f64 = 86400.0;

/// Small arrays that most partitions have, and all values of them are needed to open it.
const SMALL: [&str; 12] = [
    "time",
    "frequency",
    "polarization",
    "polarization_mixed",
    "baseline_antenna1_name",
    "baseline_antenna2_name",
    "scan_name",
    "field_name",
    "antenna_xds/antenna_name",
    "antenna_xds/mount",
    "antenna_xds/ANTENNA_POSITION",
    "antenna_xds/ANTENNA_DISH_DIAMETER",
];

/// Where fields are, by one of these names.
const CENTERS: [&str; 2] = ["FIELD_PHASE_CENTER_DIRECTION", "FIELD_REFERENCE_CENTER_DIRECTION"];

/// From a processing set, or from one of its parts.
pub fn open(group: &Group) -> Result<Observation> {
    let path = group.path();
    // Every partition has some dozens of small files to read.
    let is_far = group.is_far() || slow::may_be_very_slow();
    let partitions = if is_partition(group) {
        let _asked = is_far.then(|| ask(slice::from_ref(group)));
        vec![Partition::open(group)?]
    } else {
        let mut names = group.names()?;
        names.sort_by_cached_key(|name| natural(name));
        let open = |name: &String| {
            let inner = group.find_group(name)?.filter(is_partition);
            inner.as_ref().map(Partition::open).transpose()
        };
        let open_all = || match pool::available() {
            // Threads that wait for files need no processors, and a job may have only one of them.
            threads if threads < names.len() && (threads == 1 || slow::is_slow()) => {
                slow::wait_for_all(names.len(), |i| open(&names[i]))
            }
            threads => pool::map_each(names.iter().collect(), threads, open),
        };
        let found = if group.is_far() {
            let _asked = ask_all(group, &names);
            open_all()?
        } else if is_far {
            meanwhile(|| drop(ask_all(group, &names)), open_all)?
        } else {
            open_all()?
        };
        found.into_iter().flatten().collect()
    };
    if partitions.is_empty() {
        let text = "this is a store of Zarr, but no Measurement Set. `Group` reads it";
        return Err(unsupported!("{}: {text}", path.display()));
    }
    let (telescope, time_scale) = (partitions[0].telescope.clone(), partitions[0].time_scale.clone());
    if let Some(other) = partitions.iter().find(|partition| partition.time_scale != time_scale) {
        let text = format!("the times are in {time_scale} and in {}", other.time_scale);
        return Err(unsupported!("{}: {text}", path.display()));
    }
    let mut scan_names = Vec::new();
    // Most telescopes count their scans.
    let is_number = |scan: &String| scan.parse::<i32>().is_ok_and(|number| number.to_string() == *scan);
    let scans = || partitions.iter().flat_map(|partition| &partition.scans);
    if !scans().all(|(scan, _)| is_number(scan)) {
        let mut seen = HashSet::new();
        let names = scans().map(|(scan, _)| scan);
        scan_names.extend(names.filter(|scan| seen.insert(*scan)).cloned());
    }
    let mut known = Known {
        scans: scan_names.iter().cloned().zip(0..).collect(),
        ..Known::default()
    };
    let parts: Result<Vec<_>> = partitions.into_iter().map(|partition| known.part(partition)).collect();
    let parts = parts.map_err(|error| error.at(path.display()))?;
    let fields = Arc::new(Later::from(known.fields));
    let parts = parts.into_iter().map(|part| {
        let fields = fields.clone();
        Arc::new(Part { fields, ..part })
    });
    Ok(Observation {
        parts: parts.collect(),
        path: path.to_owned(),
        format: Format::MeasurementSet4.name(),
        telescope,
        antennas: Antennas {
            mounts: mounts(&known.antennas.mounts),
            ..known.antennas
        },
        fields,
        scan_names,
        time_scale,
    })
}

/// The same as [`ask`] for all partitions of a set.
fn ask_all(set: &Group, names: &[String]) -> Vec<Asked> {
    let _asked = for_all(names, |name| set.ask(name));
    let found = for_all(names, |name| set.find_group(name).ok().flatten().filter(is_partition));
    ask(&found.into_iter().flatten().collect::<Vec<_>>())
}

/// Ask the system or the server for all that [`Partition::open`] needs from these partitions. What is wrong with one of
/// them shows when it is read.
fn ask(partitions: &[Group]) -> Vec<Asked> {
    // Where something is, and whether its values are needed as well.
    let mut wanted = Vec::new();
    for group in partitions {
        let mut want = |name: &str, all| wanted.push((group, name.to_owned(), all));
        want("antenna_xds", false);
        want("EFFECTIVE_INTEGRATION_TIME", false);
        SMALL.iter().for_each(|name| want(name, true));
        let about = group.attributes().get("data_groups").and_then(Value::as_object);
        for about in about.into_iter().flat_map(Map::values).filter_map(Value::as_object) {
            for (key, name) in about {
                match (key.as_str(), name.as_str()) {
                    ("correlated_data" | "flag" | "weight" | "uvw", Some(name)) => want(name, false),
                    ("field_and_source", Some(name)) => {
                        want(name, false);
                        want(&format!("{name}/field_name"), true);
                        CENTERS
                            .iter()
                            .for_each(|center| want(&format!("{name}/{center}"), true));
                    }
                    _ => {}
                }
            }
        }
    }
    let _asked = for_all(&wanted, |(group, name, _)| group.ask(name));
    wanted.retain(|&(.., all)| all);
    let asked = for_all(&wanted, |(group, name, _)| group.array(name).map(|array| array.ask()));
    asked.into_iter().flatten().flatten().collect()
}

/// Calls `ask` with all of these, on more threads for as long as that takes a while.
fn for_all<T: Sync, A: Send>(all: &[T], ask: impl Fn(&T) -> A + Sync) -> Vec<A> {
    slow::wait_for_all(all.len(), |i| Ok(ask(&all[i]))).unwrap_or_default()
}

fn is_partition(group: &Group) -> bool {
    group.attributes().contains_key("data_groups")
}

/// Sorts `part_10` behind `part_9`: numbers, and the text in front of each of them.
fn natural(name: &str) -> Vec<(String, u64)> {
    let is_digit = |letter: char| letter.is_ascii_digit();
    let (mut parts, mut rest) = (Vec::new(), name);
    while let Some(start) = rest.find(is_digit) {
        let end = rest[start..]
            .find(|letter| !is_digit(letter))
            .map_or(rest.len(), |n| start + n);
        parts.push((rest[..start].to_owned(), rest[start..end].parse().unwrap_or(u64::MAX)));
        rest = &rest[end..];
    }
    parts.push((rest.to_owned(), 0));
    parts
}

/// Values that mostly come many times in a row, such as the scan of each time: every one once, and how often it comes.
type Runs<T> = Vec<(T, usize)>;

/// What the file says about one part.
struct Partition {
    path: PathBuf,
    telescope: String,
    antennas: Antennas,
    time_scale: String,
    /// The names of both antennas of every baseline.
    baselines: [Vec<String>; 2],
    frequencies: Vec<f64>,
    channel_widths: Vec<f64>,
    frequency_frame: String,
    polarizations: Vec<String>,
    /// For every baseline, if they differ.
    mixed_polarizations: Vec<Vec<String>>,
    /// Of all times, or nothing if the file does not say.
    scans: Runs<String>,
    /// The fields that belong to each group of data: all of them, and which one it was at each time.
    fields: Vec<(Vec<Field>, Runs<usize>)>,
    grid: Grid,
}

/// Where a part of the observation has its numbers.
struct Grid {
    /// Seconds since the Modified Julian Date 0.
    times: Vec<f64>,
    integration_time: IntegrationTime,
    /// Both antennas of every baseline, as the observation counts them.
    antennas: [Vec<i32>; 2],
    scans: Option<Vec<i32>>,
    data: Vec<Data>,
}

enum IntegrationTime {
    /// For every time and baseline, and maybe for every channel and polarization.
    Each(Box<Array>),
    Same(f64),
    Unknown,
}

/// Visibilities, and what belongs to them. The file calls this a data group.
struct Data {
    name: String,
    vis: Array,
    flags: Option<Array>,
    weights: Option<Array>,
    uvw: Option<Array>,
    /// For every time, as the observation counts them.
    fields: Option<Vec<i32>>,
}

impl Partition {
    fn open(group: &Group) -> Result<Partition> {
        let read = || Partition::read(group);
        read().map_err(|error| error.at(group.path().display()))
    }

    fn read(group: &Group) -> Result<Partition> {
        let time = group.array("time")?;
        check_unit(&time, "s")?;
        let scale = text(&time.attributes, "scale").unwrap_or("utc").to_uppercase();
        let (epoch, time_scale) = epoch(text(&time.attributes, "format"), scale)?;
        let times: Vec<_> = time.values::<f64>()?.iter().map(|time| time + epoch).collect();
        let frequency = group.array("frequency")?;
        check_unit(&frequency, "Hz")?;
        let frequencies = frequency.values::<f64>()?;
        let polarizations = group.array("polarization")?.texts()?;
        // A single dish has antennas where all others have baselines.
        let (axis, baselines) = if group.has("baseline_antenna1_name") {
            let names = |name| group.array(name)?.texts();
            (
                "baseline_id",
                [names("baseline_antenna1_name")?, names("baseline_antenna2_name")?],
            )
        } else {
            let names = group.array("antenna_name")?.texts()?;
            ("antenna_name", [names.clone(), names])
        };
        if baselines[0].len() != baselines[1].len() {
            return Err(damaged!("some baselines have only one antenna"));
        }
        let lengths = [times.len(), baselines[0].len(), frequencies.len(), polarizations.len()];
        let axes = Axes {
            names: ["time", axis, "frequency", "polarization"],
            lengths,
        };
        let floats = [DType::Float16, DType::Float32, DType::Float64];
        let vis_types = [&[DType::Complex64, DType::Complex128][..], &floats].concat();
        // Every bit can be a reason of its own. Older files have small numbers instead of booleans.
        let flag_types = [
            DType::Bool,
            DType::Int8,
            DType::UInt8,
            DType::UInt16,
            DType::UInt32,
            DType::UInt64,
        ];
        let mixed_polarizations = if group.has("polarization_mixed") {
            let names = axes
                .with_polarizations_only()
                .check(group.array("polarization_mixed")?, None)?;
            names
                .texts()?
                .chunks(polarizations.len().max(1))
                .map(<[_]>::to_vec)
                .collect()
        } else {
            Vec::new()
        };
        let about = group.group("antenna_xds")?;
        let without_polarizations = axes.without_polarizations();
        let (mut data, mut fields) = (Vec::new(), Vec::new());
        for (name, about) in map(group.attributes(), "data_groups")? {
            let Some(vis) = about.get("correlated_data").and_then(Value::as_str) else {
                return Err(damaged!("the data group {name} has no visibilities"));
            };
            let array = |key: &str, axes: &Axes, types: &[DType]| {
                let Some(name) = about.get(key).and_then(Value::as_str) else {
                    return Ok(None);
                };
                let array = group.array(name)?;
                // Some programs that make images write weights for all polarizations together.
                let is_short = key == "weight" && array.shape.len() == 3;
                let axes = if is_short { &without_polarizations } else { axes };
                axes.check(array, Some(types)).map(Some)
            };
            let uvw = array("uvw", &axes.with_uvw(), &floats)?;
            uvw.iter().try_for_each(|uvw| check_unit(uvw, "m"))?;
            data.push(Data {
                name: name.clone(),
                vis: axes.check(group.array(vis)?, Some(&vis_types))?,
                flags: array("flag", &axes, &flag_types)?,
                weights: array("weight", &axes, &floats)?,
                uvw,
                fields: None,
            });
            fields.push(match about.get("field_and_source").and_then(Value::as_str) {
                Some(name) => fields_of(group, &group.group(name)?, &times)?,
                None => (Vec::new(), Vec::new()),
            });
        }
        // The first is the one that one gets without asking for another.
        if let Some(base) = data.iter().position(|data| data.name == "base") {
            data[..=base].rotate_right(1);
            fields[..=base].rotate_right(1);
        }
        let constant = |attributes: &Map, name| attributes.get(name)?.get("data")?.as_f64();
        let integration_time = if group.has("EFFECTIVE_INTEGRATION_TIME") {
            let array = group.array("EFFECTIVE_INTEGRATION_TIME")?;
            let of_rows = axes.with_rows_only();
            let axes = if array.shape.len() == 4 { &axes } else { &of_rows };
            let array = axes.check(array, Some(&floats))?;
            check_unit(&array, "s")?;
            IntegrationTime::Each(Box::new(array))
        } else {
            constant(&time.attributes, "integration_time").map_or(IntegrationTime::Unknown, IntegrationTime::Same)
        };
        let scans = if group.has("scan_name") {
            group.array("scan_name")?.runs_of_text()?
        } else {
            Vec::new()
        };
        let count = length(&scans);
        if count > 0 && count != times.len() {
            return Err(damaged!(
                "there are {} times, and {count} of them have a scan",
                times.len()
            ));
        }
        let width = constant(&frequency.attributes, "channel_width");
        Ok(Partition {
            path: group.path().to_owned(),
            frequency_frame: frequency_frame(text(&frequency.attributes, "observer").unwrap_or_default()),
            telescope: telescope(&about)?,
            antennas: antennas(group, &about)?,
            time_scale,
            baselines,
            channel_widths: width.map(|width| vec![width; frequencies.len()]).unwrap_or_default(),
            frequencies,
            polarizations,
            mixed_polarizations,
            scans,
            fields,
            grid: Grid {
                scans: None,
                times,
                integration_time,
                antennas: Default::default(),
                data,
            },
        })
    }
}

/// The seconds from the Modified Julian Date 0 to that of times in some format, and the clock that they are from then on.
/// Astropy defines the formats. Those that count from a time on another clock run with that one, whatever `scale` says.
fn epoch(format: Option<&str>, scale: String) -> Result<(f64, String)> {
    match format.map(str::to_lowercase).as_deref() {
        Some("unix") => Ok((40587.0 * DAY, scale)),
        Some("mjd") => Ok((0.0, scale)),
        Some("unix_tai") => Ok((40587.0 * DAY, "TAI".to_owned())),
        // From the 6th of January 1980 on, when TAI was 19 seconds ahead of UTC.
        Some("gps") => Ok((44244.0 * DAY + 19.0, "TAI".to_owned())),
        Some("cxcsec") => Ok((50814.0 * DAY, "TT".to_owned())),
        format => Err(unsupported!(
            "the format of times is {format:?}, which nobody has defined"
        )),
    }
}

/// The axes that all large arrays of a part have in common.
struct Axes {
    names: [&'static str; 4],
    lengths: [usize; 4],
}

impl Axes {
    fn with_uvw(&self) -> Axes {
        Axes {
            names: [self.names[0], self.names[1], "uvw_label", ""],
            lengths: [self.lengths[0], self.lengths[1], 3, 0],
        }
    }

    fn with_rows_only(&self) -> Axes {
        Axes {
            names: [self.names[0], self.names[1], "", ""],
            lengths: [self.lengths[0], self.lengths[1], 0, 0],
        }
    }

    fn without_polarizations(&self) -> Axes {
        Axes {
            names: [self.names[0], self.names[1], self.names[2], ""],
            lengths: [self.lengths[0], self.lengths[1], self.lengths[2], 0],
        }
    }

    fn with_polarizations_only(&self) -> Axes {
        Axes {
            names: [self.names[1], self.names[3], "", ""],
            lengths: [self.lengths[1], self.lengths[3], 0, 0],
        }
    }

    /// An array that should have these axes and one of these types. Without types, it is text.
    fn check(&self, array: Array, types: Option<&[DType]>) -> Result<Array> {
        if let Some(types) = types {
            let dtype = array.dtype()?;
            if !types.contains(&dtype) {
                return Err(unsupported!("{}: its type is {}", array.path().display(), dtype.name()));
            }
        }
        let n = self.names.iter().take_while(|name| !name.is_empty()).count();
        let (names, lengths) = (&self.names[..n], &self.lengths[..n]);
        let has_names = array.dimensions.is_empty() || array.dimensions == names;
        if has_names && array.shape == lengths {
            return Ok(array);
        }
        let (path, shape, dimensions) = (array.path().display(), &array.shape, &array.dimensions);
        Err(unsupported!(
            "{path}: its axes are {dimensions:?} {shape:?}, and should be {names:?} {lengths:?}"
        ))
    }
}

/// All fields that a data group speaks of, and which of them it is at each time.
fn fields_of(group: &Group, about: &Group, times: &[f64]) -> Result<(Vec<Field>, Runs<usize>)> {
    // A single dish has no phase center.
    let Some(center) = CENTERS.into_iter().find(|name| about.has(name)) else {
        return Ok((Vec::new(), Vec::new()));
    };
    let center = about.array(center)?;
    check_unit(&center, "rad")?;
    let (names, directions) = (about.array("field_name")?.texts()?, center.values::<f64>()?);
    if directions.len() != 2 * names.len() {
        return Err(damaged!(
            "{}: {} fields have {} angles",
            about.path().display(),
            names.len(),
            directions.len()
        ));
    }
    let frame = frame(text(&center.attributes, "frame").unwrap_or_default(), None);
    let angles = directions.as_chunks().0;
    let mine = group.array("field_name")?.runs_of_text()?;
    let count = length(&mine);
    if count != times.len() {
        return Err(damaged!(
            "there are {} times, and {count} of them have a field",
            times.len()
        ));
    }
    // Something that moves has a direction for each time.
    let moves = names.len() == times.len() && center.dimensions.first().is_some_and(|name| name == "time");
    if moves && !mine.iter().flat_map(|(name, n)| iter::repeat_n(name, *n)).eq(&names) {
        let path = about.path().display();
        return Err(damaged!("{path}: the fields are others than in the group around it"));
    }
    let mut places = HashMap::new();
    for (i, name) in names.iter().enumerate() {
        places.entry(name.as_str()).or_insert(i);
    }
    let mut fields = Vec::new();
    let mut numbers = HashMap::new();
    let mut seen = Vec::new();
    for (name, count) in mine {
        let Some(&place) = places.get(name.as_str()) else {
            return Err(damaged!(
                "{}: there is nothing about the field {name}",
                about.path().display()
            ));
        };
        let number = *numbers.entry(place).or_insert_with(|| {
            let motion = moves.then(|| {
                let mine = (0..names.len()).filter(|&i| names[i] == name);
                let directions = Directions::new(mine.map(|i| (times[i], angles[i])).collect());
                directions.map_or_else(
                    || Motion::Unknown(damaged!("it has several directions at the same time")),
                    Motion::Each,
                )
            });
            fields.push(Field {
                name,
                direction: angles[place],
                frame: frame.clone(),
                motion,
            });
            fields.len() - 1
        });
        seen.push((number, count));
    }
    Ok((fields, seen))
}

fn telescope(about: &Group) -> Result<String> {
    if let Some(name) = text(about.attributes(), "overall_telescope_name") {
        return Ok(name.to_owned());
    }
    let names = if about.has("telescope_name") {
        about.array("telescope_name")?.texts()?
    } else {
        Vec::new()
    };
    Ok(names.into_iter().next().unwrap_or_default())
}

fn antennas(group: &Group, about: &Group) -> Result<Antennas> {
    let numbers = |name, unit| {
        let array = about.array(name)?;
        check_unit(&array, unit)?;
        array.values::<f64>()
    };
    // xarray leaves out what the group around it has as well.
    let owner = if about.has("antenna_name") { about } else { group };
    let names = owner.array("antenna_name")?.texts()?;
    let positions = numbers("ANTENNA_POSITION", "m")?;
    let has_diameters = about.has("ANTENNA_DISH_DIAMETER");
    let diameters = if has_diameters {
        numbers("ANTENNA_DISH_DIAMETER", "m")?
    } else {
        Vec::new()
    };
    if positions.len() != 3 * names.len() || has_diameters && diameters.len() != names.len() {
        return Err(damaged!(
            "{}: not every antenna has a position and a diameter",
            about.path().display()
        ));
    }
    let mounts = match about.has("mount") {
        true => mounts(about.array("mount")?.texts()?),
        false => Vec::new(),
    };
    Ok(Antennas {
        names,
        positions,
        diameters,
        mounts,
    })
}

/// The antennas and fields of the parts so far. Every part has its own list, and the observation has one.
#[derive(Default)]
struct Known {
    antennas: Antennas,
    antenna_places: HashMap<String, usize>,
    fields: Vec<Field>,
    /// Those with the same name, first direction and frame.
    field_places: HashMap<(String, [u64; 2], String), Vec<usize>>,
    /// The numbers of scans, if they have other names.
    scans: HashMap<String, i32>,
}

impl Known {
    fn part(&mut self, partition: Partition) -> Result<Part> {
        self.add_antennas(&partition.antennas)?;
        let mut grid = partition.grid;
        for (names, places) in partition.baselines.iter().zip(&mut grid.antennas) {
            let place = |name: &String| self.antenna_places.get(name).map(|&place| place as i32);
            let found: Option<Vec<_>> = names.iter().map(place).collect();
            *places = found.ok_or_else(|| damaged!("a baseline has an antenna that the list of them does not have"))?;
        }
        for (data, (fields, seen)) in grid.data.iter_mut().zip(partition.fields) {
            let places: Vec<_> = fields.into_iter().map(|field| self.add_field(field)).collect();
            let seen = seen
                .iter()
                .flat_map(|&(field, count)| iter::repeat_n(places[field], count));
            data.fields = (!places.is_empty()).then(|| seen.collect());
        }
        let number = |scan: &String| match self.scans.is_empty() {
            true => scan.parse().ok(),
            false => self.scans.get(scan).copied(),
        };
        let scans = partition.scans.iter();
        let scans = scans.map(|(scan, times)| Some(iter::repeat_n(number(scan)?, *times)));
        let scans: Option<Vec<_>> = scans.collect();
        grid.scans = scans.map(|scans| scans.into_iter().flatten().collect());
        grid.scans = grid.scans.filter(|scans| !scans.is_empty());
        let baselines = grid.antennas[0].iter().zip(&grid.antennas[1]).map(|(&a, &b)| [a, b]);
        let mixed_polarizations = baselines.zip(partition.mixed_polarizations).collect();
        Ok(Part {
            path: partition.path,
            frequency_frame: partition.frequency_frame,
            mixed_polarizations,
            frequencies: partition.frequencies,
            channel_widths: partition.channel_widths,
            polarizations: partition.polarizations,
            data: grid.data.iter().map(|data| data.name.clone()).collect(),
            rows: grid.times.len() as u64 * grid.antennas[0].len() as u64,
            // They are known when all parts are.
            fields: Arc::default(),
            reader: Arc::new(grid),
        })
    }

    fn add_antennas(&mut self, others: &Antennas) -> Result<()> {
        let known = &mut self.antennas;
        // Nobody may know where an antenna is, which is the same in all parts too.
        let is_other =
            |mine: &[f64], other: &[f64]| !mine.iter().map(|x| x.to_bits()).eq(other.iter().map(|x| x.to_bits()));
        for (i, name) in others.names.iter().enumerate() {
            let position = &others.positions[3 * i..][..3];
            match self.antenna_places.entry(name.clone()) {
                Entry::Vacant(entry) => {
                    entry.insert(known.names.len());
                    known.names.push(name.clone());
                    known.positions.extend(position);
                    known.diameters.extend(others.diameters.get(i));
                    known.mounts.push(others.mounts.get(i).cloned().unwrap_or_default());
                }
                Entry::Occupied(entry) if is_other(&known.positions[3 * entry.get()..][..3], position) => {
                    return Err(unsupported!("the antenna {name} is at different places in the parts"));
                }
                Entry::Occupied(_) => {}
            }
        }
        // If only some of them have a diameter, nobody could tell which.
        if known.diameters.len() != known.names.len() {
            known.diameters.clear();
        }
        Ok(())
    }

    fn add_field(&mut self, field: Field) -> i32 {
        let key = (
            field.name.clone(),
            field.direction.map(f64::to_bits),
            field.frame.clone(),
        );
        let places = self.field_places.entry(key).or_default();
        for &place in places.iter() {
            let known = &mut self.fields[place];
            // Two parts can have different times of something that moves.
            let motion = match (&known.motion, &field.motion) {
                (Some(Motion::Each(mine)), Some(Motion::Each(other))) => mine.and(other).map(Motion::Each).map(Some),
                (mine, other) => (mine == other).then(|| mine.clone()),
            };
            if let Some(motion) = motion {
                known.motion = motion;
                return place as i32;
            }
        }
        places.push(self.fields.len());
        self.fields.push(field);
        self.fields.len() as i32 - 1
    }
}

impl Reader for Grid {
    fn has(&self, quantity: Quantity, data: usize) -> bool {
        let data = &self.data[data];
        match quantity {
            Quantity::Flags => data.flags.is_some(),
            Quantity::Weights => data.weights.is_some(),
            Quantity::Uvw => data.uvw.is_some(),
            Quantity::Field | Quantity::Direction => data.fields.is_some(),
            Quantity::Scan => self.scans.is_some(),
            Quantity::IntegrationTime => !matches!(self.integration_time, IntegrationTime::Unknown),
            Quantity::Vis | Quantity::Time | Quantity::Antenna1 | Quantity::Antenna2 => true,
        }
    }

    fn is_spectral(&self, quantity: Quantity) -> bool {
        match (quantity, &self.integration_time) {
            (Quantity::IntegrationTime, IntegrationTime::Each(array)) => array.shape.len() == 4,
            _ => quantity.is_spectral(),
        }
    }

    fn shares(&self, quantity: Quantity, data: usize, other: usize) -> bool {
        let (mine, other) = (&self.data[data], &self.data[other]);
        let path = |array: &Option<Array>| array.as_ref().map(|array| array.path().to_owned());
        match quantity {
            Quantity::Vis => false,
            Quantity::Flags => path(&mine.flags) == path(&other.flags),
            Quantity::Weights => path(&mine.weights) == path(&other.weights),
            Quantity::Uvw => path(&mine.uvw) == path(&other.uvw),
            Quantity::Field | Quantity::Direction => mine.fields == other.fields,
            _ => true,
        }
    }

    fn dtype(&self, quantity: Quantity, data: usize) -> DType {
        let dtype = |array: Option<&Array>| array.and_then(|array| array.dtype().ok());
        let data = &self.data[data];
        let array = match quantity {
            Quantity::Vis => dtype(Some(&data.vis)),
            Quantity::Weights => dtype(data.weights.as_ref()),
            Quantity::Flags => Some(DType::Bool),
            Quantity::Antenna1 | Quantity::Antenna2 | Quantity::Field | Quantity::Scan => Some(DType::Int32),
            Quantity::Uvw | Quantity::Time | Quantity::IntegrationTime | Quantity::Direction => Some(DType::Float64),
        };
        // `open` has checked that all of them have numbers.
        array.unwrap_or(DType::Float32)
    }

    fn read(&self, selection: &Selection, outputs: Vec<(Quantity, &mut [u8])>, threads: usize) -> Result<()> {
        let rows: Vec<_> = (0..selection.rows.len()).map(|i| selection.rows.get(i)).collect();
        let baselines = self.antennas[0].len();
        let time = |row: u64| row as usize / baselines;
        let baseline = |row: u64| row as usize % baselines;
        let data = &self.data[selection.data];
        let stored = |quantity| self.stored(quantity, selection);
        // What a server sends stays until all of it is read.
        let mut asked_for = Vec::new();
        let mut later: VecDeque<_> = outputs.iter().map(|(quantity, _)| *quantity).collect();
        for (quantity, out) in outputs {
            later.pop_front();
            let mut read = || match stored(quantity) {
                Some((array, section)) => read_as(
                    array,
                    &rows,
                    &section,
                    self.dtype(quantity, selection.data),
                    out,
                    threads,
                ),
                None => Ok(()),
            };
            if (data.vis.is_far() || slow::is_slow()) && !later.is_empty() {
                let has_flags = quantity == Quantity::Flags || later.contains(&Quantity::Flags);
                let missing = has_flags.then(|| self.missing(data, selection)).flatten();
                let next: Vec<_> = later.drain(..).filter_map(stored).chain(missing).collect();
                let ask = || {
                    let asked = next.iter().map(|(array, section)| array.ask_rows(2, &rows, section));
                    asked.for_each(|some| asked_for.extend(some));
                };
                meanwhile(ask, read)?;
            } else {
                read()?;
            }
            if quantity == Quantity::Flags {
                self.flag_missing(data, &rows, selection, out, threads)?;
            }
            match quantity {
                // `Part` finds the directions.
                Quantity::Vis | Quantity::Flags | Quantity::Weights | Quantity::Uvw | Quantity::Direction => {}
                Quantity::Time => each(&rows, out, |row| self.times[time(row)].to_ne_bytes()),
                Quantity::IntegrationTime => {
                    if let IntegrationTime::Same(seconds) = &self.integration_time {
                        each(&rows, out, |_| seconds.to_ne_bytes());
                    }
                }
                Quantity::Antenna1 => each(&rows, out, |row| self.antennas[0][baseline(row)].to_ne_bytes()),
                Quantity::Antenna2 => each(&rows, out, |row| self.antennas[1][baseline(row)].to_ne_bytes()),
                Quantity::Field => {
                    let fields = data.fields.as_deref().unwrap_or_default();
                    each(&rows, out, |row| fields[time(row)].to_ne_bytes());
                }
                Quantity::Scan => {
                    let scans = self.scans.as_deref().unwrap_or_default();
                    each(&rows, out, |row| scans[time(row)].to_ne_bytes());
                }
            }
        }
        Ok(())
    }

    fn write(&self, selection: &Selection, inputs: Vec<(Quantity, &[u8])>, threads: usize) -> Result<()> {
        let rows: Vec<_> = (0..selection.rows.len()).map(|i| selection.rows.get(i)).collect();
        for (quantity, _) in &inputs {
            if self.stored(*quantity, selection).is_none() {
                return Err(unsupported!(
                    "{quantity} belongs to the grid of times and baselines in this format, and does not change"
                ));
            }
        }
        for (quantity, bytes) in inputs {
            if let Some((array, section)) = self.stored(quantity, selection) {
                let dtype = self.dtype(quantity, selection.data);
                self.write_as(array, &rows, &section, dtype, bytes, threads)?;
            }
        }
        Ok(())
    }
}

impl Grid {
    /// Write into one array of the file, whose first axes are times and baselines.
    fn write_as(
        &self,
        array: &Array,
        rows: &[u64],
        section: &[Span],
        dtype: DType,
        bytes: &[u8],
        threads: usize,
    ) -> Result<()> {
        let stored = array.dtype()?;
        let each = section.iter().map(|span| span.count).product::<usize>();
        let mut numbers = bolide_base::Array::new(stored, &[rows.len() * each])?;
        let bytes = if bytes.len() / dtype.size() != rows.len() * each {
            return Err(unsupported!(
                "{}: the file has one number for all polarizations",
                array.path().display()
            ));
        } else if stored == dtype {
            bytes
        } else {
            convert_back(bytes, dtype, numbers.bytes_mut(), stored, threads)?;
            numbers.bytes()
        };
        let baselines = self.antennas[0].len() as u64;
        let rest = || section.iter().map(|&span| Along::Span(span));
        // Rows of whole times, or of the same baselines at some times, are written as they are.
        let first = rows[0] / baselines;
        let width = rows.iter().take_while(|&&row| row / baselines == first).count();
        let (times, places) = (rows.chunks(width), &rows[..width]);
        let is_grid = rows.len().is_multiple_of(width)
            && times.clone().all(|time| {
                let start = time[0] / baselines * baselines;
                let same = |(row, first): (&u64, &u64)| *row >= start && row - start == first % baselines;
                time.iter().zip(places).all(same)
            });
        if is_grid {
            let times = times.map(|time| time[0] / baselines).collect();
            let places = places.iter().map(|row| row % baselines).collect();
            let along = [Along::List(times), Along::List(places)];
            return array.write(&along.into_iter().chain(rest()).collect::<Vec<_>>(), bytes, threads);
        }
        // For all others, the numbers of the whole grid around them are read and changed. A file holds so many times.
        let deep = array.shards().map_or(array.chunks()[0], |shards| shards[0]) as u64;
        let mut order: Vec<_> = (0..rows.len()).collect();
        order.sort_by_key(|&i| rows[i] / baselines / deep);
        for order in order.chunk_by(|&a, &b| rows[a] / baselines / deep == rows[b] / baselines / deep) {
            let sorted = |of: &dyn Fn(u64) -> u64| {
                let mut all: Vec<_> = order.iter().map(|&i| of(rows[i])).collect();
                all.sort_unstable();
                all.dedup();
                all
            };
            let (times, places) = (sorted(&|row| row / baselines), sorted(&|row| row % baselines));
            let grid: Vec<_> = times
                .iter()
                .flat_map(|time| places.iter().map(move |place| time * baselines + place))
                .collect();
            let size = each * stored.size();
            let mut all = bolide_base::Array::new(stored, &[grid.len() * each])?;
            array.read_rows(2, &grid, section, all.bytes_mut(), threads)?;
            for &i in order {
                // These rows are in the grid, which is sorted.
                let place = grid.partition_point(|&row| row < rows[i]);
                all.bytes_mut()[place * size..][..size].copy_from_slice(&bytes[i * size..][..size]);
            }
            let along = [Along::List(times), Along::List(places)];
            array.write(
                &along.into_iter().chain(rest()).collect::<Vec<_>>(),
                all.bytes(),
                threads,
            )?;
        }
        Ok(())
    }

    /// The array of the file that has one value or more for each row, and what is wanted of its other axes.
    fn stored(&self, quantity: Quantity, selection: &Selection) -> Option<(&Array, Vec<Span>)> {
        let data = &self.data[selection.data];
        let section = vec![span(selection.channels), span(selection.polarizations)];
        match quantity {
            Quantity::Vis => Some((&data.vis, section)),
            Quantity::Flags => data.flags.as_ref().map(|flags| (flags, section)),
            Quantity::Weights => data.weights.as_ref().map(|weights| {
                let axes = weights.shape.len() - 2;
                (weights, section.into_iter().take(axes).collect())
            }),
            Quantity::Uvw => data.uvw.as_ref().map(|uvw| (uvw, vec![Span::first(3)])),
            Quantity::IntegrationTime => match &self.integration_time {
                IntegrationTime::Each(array) if array.shape.len() == 4 => Some((&**array, section)),
                IntegrationTime::Each(array) => Some((&**array, Vec::new())),
                _ => None,
            },
            _ => None,
        }
    }

    /// The array that shows which rows are only there to fill the grid, and what to read of it.
    fn missing<'a>(&'a self, data: &'a Data, selection: &Selection) -> Option<(&'a Array, Vec<Span>)> {
        // One number of these is enough to know, if there is not one for each flag.
        match (&self.integration_time, &data.uvw) {
            (IntegrationTime::Each(array), _) if array.shape.len() == 4 => {
                Some((array, vec![span(selection.channels), span(selection.polarizations)]))
            }
            (IntegrationTime::Each(array), _) => Some((array, vec![])),
            (_, Some(uvw)) => Some((uvw, vec![Span::first(1)])),
            _ => None,
        }
    }

    /// Flag all rows that are only there to fill the grid.
    fn flag_missing(
        &self,
        data: &Data,
        rows: &[u64],
        selection: &Selection,
        flags: &mut [u8],
        threads: usize,
    ) -> Result<()> {
        let Some((array, section)) = self.missing(data, selection) else {
            return Ok(());
        };
        let count = rows.len() * section.iter().map(|span| span.count).product::<usize>();
        let mut numbers = bolide_base::Array::new(DType::Float64, &[count])?;
        read_as(array, rows, &section, DType::Float64, numbers.bytes_mut(), threads)?;
        let each = flags.len().checked_div(count).unwrap_or(0).max(1);
        let numbers = numbers.numbers::<f64>().iter();
        for (flags, _) in flags
            .chunks_mut(each)
            .zip(numbers)
            .filter(|(_, number)| number.is_nan())
        {
            flags.fill(1);
        }
        Ok(())
    }
}

/// The other direction of what [`convert`] does when a file is read: a flag becomes the number 1 in a file that has
/// numbers for them, and small floats are rounded.
fn convert_back(from: &[u8], from_type: DType, to: &mut [u8], to_type: DType, threads: usize) -> Result<()> {
    if from_type != DType::Bool {
        return convert(from, from_type, to, to_type, threads);
    }
    let size = to_type.size();
    let first = if cfg!(target_endian = "big") { size - 1 } else { 0 };
    for (&flag, out) in from.iter().zip(to.chunks_mut(size)) {
        out.fill(0);
        out[first] = flag;
    }
    Ok(())
}

/// Read rows of an array as numbers of this type. If there is more room, each of them is repeated.
fn read_as(array: &Array, rows: &[u64], section: &[Span], dtype: DType, out: &mut [u8], threads: usize) -> Result<()> {
    if out.is_empty() {
        return Ok(());
    }
    let count = rows.len() * section.iter().map(|span| span.count).product::<usize>();
    let (found, times) = (
        array.dtype()?,
        (out.len() / dtype.size()).checked_div(count).unwrap_or(1),
    );
    if found == dtype && times == 1 {
        return array.read_rows(2, rows, section, out, threads);
    }
    let mut numbers = bolide_base::Array::new(found, &[count])?;
    array.read_rows(2, rows, section, numbers.bytes_mut(), threads)?;
    if times == 1 {
        return convert(numbers.bytes(), found, out, dtype, threads);
    }
    if found != dtype {
        let mut converted = bolide_base::Array::new(dtype, &[count])?;
        convert(numbers.bytes(), found, converted.bytes_mut(), dtype, threads)?;
        numbers = converted;
    }
    repeat(numbers.bytes(), dtype.size(), times, out);
    Ok(())
}

fn length<T>(runs: &Runs<T>) -> usize {
    runs.iter().map(|(_, count)| count).sum()
}

/// Write one number for each row.
fn each<const N: usize>(rows: &[u64], out: &mut [u8], number: impl Fn(u64) -> [u8; N]) {
    for (&row, out) in rows.iter().zip(out.as_chunks_mut().0) {
        *out = number(row);
    }
}

fn text<'a>(attributes: &'a Map, name: &str) -> Option<&'a str> {
    attributes.get(name).and_then(Value::as_str)
}

fn map<'a>(attributes: &'a Map, name: &str) -> Result<&'a Map> {
    let map = attributes.get(name).and_then(Value::as_object);
    map.ok_or_else(|| damaged!("the attribute {name} has the wrong form"))
}

/// Numbers in another unit than the one that the standard demands would be wrong without a word.
fn check_unit(array: &Array, unit: &str) -> Result<()> {
    // Older files have a list with one unit for each axis or value.
    let is_right = |found: &Value| match found {
        Value::Array(units) => units.iter().all(|found| found == unit),
        found => found == unit,
    };
    match array.attributes.get("units") {
        Some(found) if !is_right(found) => Err(unsupported!(
            "{}: the unit is {found}, and has to be {unit}",
            array.path().display()
        )),
        _ => Ok(()),
    }
}
