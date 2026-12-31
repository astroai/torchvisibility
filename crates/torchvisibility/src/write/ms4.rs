//! New Measurement Sets v4, in the form in which XRADIO writes them.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use bolide_base::{DType, Element, Result};
use casatable::Draft;
use serde_json::json;
use torchzarr::{Along, Group, Kind, Map, New, Span, Value};

use super::{PIECE, Piece, Small, Writing, is_real, now, receptor_types, some};
use crate::error::{argument, unsupported};
use crate::observation::{Field, Observation, Part, Quantity};

/// The version of the standard that this follows.
const SCHEMA: &str = "4.0.2";
/// A chunk has about so many bytes, if a part has enough.
const CHUNK: usize = 1 << 24;
/// The Modified Julian Date of the day from which Unix counts.
const UNIX: f64 = 40587.0 * 86400.0;
/// A place in the grid that has no row.
const NOTHING: usize = usize::MAX;

pub fn write(observation: &Observation, path: &Path, how: Writing) -> Result<()> {
    let fields = observation.fields.get()?;
    let draft = Draft::new(path, how.replaces, &["zarr.json", ".zgroup"])?;
    let set = Group::create(draft.path(), 3, &map(json!({"type": "processing_set"})), false)?;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let name = name.trim_end_matches(".zarr").trim_end_matches(".ps");
    let mut number = 0;
    for (window, part) in observation.parts.iter().enumerate() {
        let small = Small::read(part, fields, how.threads)?;
        let groups = data_groups(part)?;
        for grid in grids(part, &small, observation.antennas.names.len(), fields)? {
            let new = Partition {
                observation,
                part,
                small: &small,
                grid,
                groups: &groups,
                window,
            };
            new.write(&set, &format!("{name}_{number}"), how.threads)?;
            number += 1;
        }
    }
    if number == 0 {
        return Err(argument!("there are no rows to write"));
    }
    set.consolidate()?;
    draft.publish()
}

/// The names of visibilities, and of what belongs to them.
struct DataGroup {
    name: String,
    vis: String,
    /// Nothing if they are those of the first group.
    flags: Option<String>,
    weights: Option<String>,
}

fn data_groups(part: &Part) -> Result<Vec<DataGroup>> {
    if part.data.is_empty() {
        return Err(argument!("there are no visibilities to write"));
    }
    let name = |name: &String| match name.to_lowercase().as_str() {
        "data" | "visdata" | "float_data" => "base".to_owned(),
        "corrected_data" => "corrected".to_owned(),
        "model_data" => "model".to_owned(),
        name => name.to_owned(),
    };
    let mut names: Vec<_> = part.data.iter().map(name).collect();
    // Every file has one with this name.
    if !names.iter().any(|name| name == "base") {
        names[0] = "base".to_owned();
    }
    if (1..names.len()).any(|i| names[..i].contains(&names[i])) {
        return Err(unsupported!(
            "two of the visibilities {:?} would get the same name",
            part.data
        ));
    }
    for quantity in [Quantity::Uvw, Quantity::Field] {
        if let Some(other) = (1..names.len()).find(|&i| !part.shares(quantity, 0, i)) {
            return Err(unsupported!(
                "{} and {} have a {quantity} of their own. Choose one of them to write",
                part.data[0],
                part.data[other]
            ));
        }
    }
    let kind = if is_real(part.dtype(Quantity::Vis, 0))? {
        "SPECTRUM"
    } else {
        "VISIBILITY"
    };
    let groups = names.into_iter().enumerate().map(|(i, name)| {
        let ending = match name.as_str() {
            "base" => String::new(),
            name => format!("_{}", name.to_uppercase()),
        };
        let own = |quantity, name: &str| {
            let is_own = i == 0 || !part.shares(quantity, 0, i);
            // The first one can have another name than `base`, and all without an array of their own use its.
            is_own.then(|| {
                if i == 0 {
                    name.to_owned()
                } else {
                    format!("{name}{ending}")
                }
            })
        };
        DataGroup {
            vis: format!("{kind}{ending}"),
            flags: own(Quantity::Flags, "FLAG"),
            weights: own(Quantity::Weights, "WEIGHT"),
            name,
        }
    });
    Ok(groups.collect())
}

/// Rows as a grid of times and baselines.
struct Grid {
    times: Vec<f64>,
    baselines: Vec<[i32; 2]>,
    /// The place among the rows of the part for each time and baseline.
    rows: Vec<usize>,
    /// Of every time.
    fields: Vec<i32>,
    scans: Vec<i32>,
    /// Whether the directions are others for each time.
    moves: bool,
}

/// Share the rows out among grids, in which every time has one field and one scan, and all directions have the same
/// frame. Mostly, that is a single one.
fn grids(part: &Part, small: &Small, antennas: usize, fields: &[Field]) -> Result<Vec<Grid>> {
    let is_single_dish = is_real(part.dtype(Quantity::Vis, 0))?;
    let [first, second] = &small.antennas;
    let baseline = |row: usize| [first[row], second[row]];
    if is_single_dish && first != second {
        return Err(unsupported!(
            "visibilities of two antennas are complex, and these are not"
        ));
    }
    // What has to be the same in each grid, by the number of a field.
    let kind = |number: i32| {
        let field = &fields[number as usize];
        (field.frame.as_str(), field.motion.is_some())
    };
    let key = |row: usize| (small.time[row], small.field[row], small.scan[row], baseline(row));
    let mut order: Vec<_> = (0..small.len()).collect();
    order.sort_by(|&a, &b| {
        let ((time, ..), (other, ..)) = (key(a), key(b));
        time.total_cmp(&other).then_with(|| {
            let ((_, field, scan, pair), (_, other_field, other_scan, other)) = (key(a), key(b));
            (field, scan, pair).cmp(&(other_field, other_scan, other))
        })
    });
    let mut layers = BTreeMap::<_, Vec<usize>>::new();
    for rows in order.chunk_by(|&a, &b| small.time[a].to_bits() == small.time[b].to_bits()) {
        // The next free layer of each kind.
        let mut free = HashMap::new();
        for rows in rows.chunk_by(|&a, &b| (small.field[a], small.scan[a]) == (small.field[b], small.scan[b])) {
            let kind = kind(small.field[rows[0]]);
            let first = free.entry(kind).or_insert(0);
            let mut most = 0;
            for same in rows.chunk_by(|&a, &b| baseline(a) == baseline(b)) {
                most = most.max(same.len());
                for (i, &row) in same.iter().enumerate() {
                    layers.entry((*first + i, kind)).or_default().push(row);
                }
            }
            *first += most;
        }
    }
    let grid = |((_, (_, moves)), order): ((usize, (&str, bool)), Vec<usize>)| {
        let mut baselines: Vec<_> = match is_single_dish {
            // Every antenna, because the table of antennas has the same axis.
            true => (0..antennas as i32).map(|antenna| [antenna; 2]).collect(),
            false => order
                .iter()
                .map(|&row| baseline(row))
                .collect::<HashSet<_>>()
                .into_iter()
                .collect(),
        };
        baselines.sort_unstable();
        let places: HashMap<_, _> = baselines.iter().copied().zip(0..).collect();
        let mut grid = Grid {
            times: Vec::new(),
            rows: Vec::new(),
            fields: Vec::new(),
            scans: Vec::new(),
            moves,
            baselines,
        };
        let all = order.chunk_by(|&a, &b| small.time[a].to_bits() == small.time[b].to_bits());
        let places_in_all = all.clone().count().saturating_mul(grid.baselines.len());
        if places_in_all / 256 > small.len() {
            return Err(unsupported!(
                "a Measurement Set v4 has room for every baseline at every time, and here that is {places_in_all} rows \
                 for {}",
                small.len()
            ));
        }
        for rows in all {
            grid.times.push(small.time[rows[0]]);
            grid.fields.push(small.field[rows[0]]);
            grid.scans.push(small.scan[rows[0]]);
            let start = grid.rows.len();
            grid.rows.resize(start + grid.baselines.len(), NOTHING);
            for &row in rows {
                let place = places
                    .get(&baseline(row))
                    .ok_or_else(|| argument!("a row has an antenna that is not there"))?;
                grid.rows[start + place] = row;
            }
        }
        Ok(grid)
    };
    layers.into_iter().map(grid).collect()
}

/// A part of the new file.
struct Partition<'a> {
    observation: &'a Observation,
    part: &'a Part,
    small: &'a Small,
    grid: Grid,
    groups: &'a [DataGroup],
    window: usize,
}

impl Partition<'_> {
    fn write(&self, set: &Group, name: &str, threads: usize) -> Result<()> {
        let is_single_dish = self.groups[0].vis.starts_with("SPECTRUM");
        let group = set.create_group(name, &self.about(is_single_dish), false)?;
        self.coordinates(&group, is_single_dish)?;
        antennas(
            &group.create_group("antenna_xds", &self.about_antennas(), false)?,
            self.observation,
        )?;
        self.centers(&group, is_single_dish)?;
        // Which of the small arrays belong to every large one.
        let mut names = match is_single_dish {
            true => "field_name scan_name".to_owned(),
            false => "baseline_antenna1_name baseline_antenna2_name field_name scan_name".to_owned(),
        };
        let axis = if is_single_dish { "antenna_name" } else { "baseline_id" };
        let (times, baselines) = (self.grid.times.len(), self.grid.baselines.len());
        let about = json!({"type": "quantity", "units": "s", "coordinates": names});
        let of_rows = |width: usize, values: &[f64]| {
            let value = |&row: &usize| match row {
                NOTHING => vec![f64::NAN; width],
                row => values[row * width..][..width].to_vec(),
            };
            self.grid.rows.iter().flat_map(value).collect::<Vec<f64>>()
        };
        let lengths = of_rows(1, &self.small.integration_time);
        let axes = [("time", times), (axis, baselines)];
        numbers(&group, "EFFECTIVE_INTEGRATION_TIME", &axes, &lengths, about)?;
        if !is_single_dish {
            let mut about = json!({"type": "uvw", "units": "m", "coordinates": names});
            let frame = &self.fields()[self.grid.fields[0] as usize].frame;
            if !frame.is_empty() {
                about["frame"] = sky_frame(frame).into();
            }
            let axes = [axes[0], axes[1], ("uvw_label", 3)];
            numbers(&group, "UVW", &axes, &of_rows(3, &self.small.uvw), about)?;
        }
        if !self.part.mixed_polarizations.is_empty() {
            names.push_str(" polarization_mixed");
        }
        self.large(&group, axis, &names, threads)
    }

    fn fields(&self) -> &[Field] {
        self.observation.fields.get().map_or(&[], |fields| fields)
    }

    fn about(&self, is_single_dish: bool) -> Map {
        let date = now();
        let mut groups = Map::new();
        for (i, group) in self.groups.iter().enumerate() {
            let mut about = json!({
                "correlated_data": group.vis,
                "flag": group.flags.as_ref().or(self.groups[0].flags.as_ref()),
                "weight": group.weights.as_ref().or(self.groups[0].weights.as_ref()),
                "field_and_source": CENTERS,
                "description": format!("From the visibilities {}", self.part.data[i]),
                "date": date,
            });
            if !is_single_dish {
                about["uvw"] = "UVW".into();
            }
            groups.insert(group.name.clone(), about);
        }
        map(json!({
            "schema_version": SCHEMA,
            "creator": {"software_name": "torchvisibility", "version": env!("CARGO_PKG_VERSION")},
            "creation_date": date,
            "type": if is_single_dish { "spectrum" } else { "visibility" },
            "data_groups": groups,
            // Nobody knows more.
            "observation_info": {"observer": [], "release_date": "", "project_UID": ""},
            "processor_info": {"type": if is_single_dish { "" } else { "CORRELATOR" }, "sub_type": ""},
        }))
    }

    fn about_antennas(&self) -> Map {
        map(json!({
            "type": "antenna",
            "overall_telescope_name": self.observation.telescope,
            "relocatable_antennas": false,
            // No large array has the same axes, so xarray learns here that this belongs to them.
            "coordinates": "polarization_type",
        }))
    }

    /// The axes, and the small arrays along them.
    fn coordinates(&self, group: &Group, is_single_dish: bool) -> Result<()> {
        let (part, grid, observation) = (self.part, &self.grid, self.observation);
        let quantity =
            |value: f64, unit: &str| json!({"data": value, "dims": [], "attrs": {"type": "quantity", "units": unit}});
        let present = grid.rows.iter().filter(|&&row| row != NOTHING);
        let longest = present.map(|&row| self.small.integration_time[row]).fold(0.0, f64::max);
        let times: Vec<_> = grid.times.iter().map(|time| time - UNIX).collect();
        let axis = [("time", times.len())];
        let about = json!({
            "type": "time",
            "units": "s",
            "scale": time_scale(&observation.time_scale)?,
            "format": "unix",
            "integration_time": quantity(longest, "s"),
        });
        numbers(group, "time", &axis, &times, about)?;
        let names = unique_names(self.fields());
        let fields = grid.fields.iter().map(|&field| names[field as usize].clone());
        texts(group, "field_name", &axis, &fields.collect::<Vec<_>>(), json!({}))?;
        let scan = |&scan: &i32| {
            let name = usize::try_from(scan)
                .ok()
                .and_then(|scan| observation.scan_names.get(scan));
            name.cloned().unwrap_or_else(|| scan.to_string())
        };
        let scans: Vec<_> = grid.scans.iter().map(scan).collect();
        texts(
            group,
            "scan_name",
            &axis,
            &scans,
            json!({"scan_intents": ["UNSPECIFIED"]}),
        )?;

        let width = *part
            .channel_widths
            .first()
            .ok_or_else(|| argument!("no channel has a width"))?;
        // Some programs compute them, and get other last digits for each.
        if part
            .channel_widths
            .iter()
            .any(|other| (other - width).abs() > 1e-6 * width.abs())
        {
            return Err(unsupported!(
                "the channels have different widths, and a Measurement Set v4 has one for all of a part"
            ));
        }
        let first = part.frequencies[0];
        let mut about = json!({
            "type": "spectral_coord",
            "units": "Hz",
            "spectral_window_name": format!("spw_{}", self.window),
            "spectral_window_intents": ["UNSPECIFIED"],
            "reference_frequency": {"data": first, "dims": [], "attrs": {"type": "spectral_coord", "units": "Hz"}},
            "channel_width": quantity(width, "Hz"),
        });
        if !part.frequency_frame.is_empty() {
            let frame = observer(&part.frequency_frame);
            about["observer"] = frame.clone().into();
            about["reference_frequency"]["attrs"]["observer"] = frame.into();
        }
        numbers(
            group,
            "frequency",
            &[("frequency", part.channels())],
            &part.frequencies,
            about,
        )?;
        let axis = [("polarization", part.polarizations.len())];
        texts(group, "polarization", &axis, &part.polarizations, json!({}))?;
        let antenna = |antenna: i32| {
            let name = usize::try_from(antenna)
                .ok()
                .and_then(|i| observation.antennas.names.get(i));
            name.cloned()
                .ok_or_else(|| argument!("a row has the antenna {antenna}, which is not there"))
        };
        let ends = |end: usize| {
            grid.baselines
                .iter()
                .map(|pair| antenna(pair[end]))
                .collect::<Result<Vec<_>>>()
        };
        let count = grid.baselines.len();
        if is_single_dish {
            return texts(group, "antenna_name", &[("antenna_name", count)], &ends(0)?, json!({}));
        }
        let axis = [("baseline_id", count)];
        numbers(
            group,
            "baseline_id",
            &axis,
            &(0..count as i64).collect::<Vec<_>>(),
            json!({}),
        )?;
        texts(group, "baseline_antenna1_name", &axis, &ends(0)?, json!({}))?;
        texts(group, "baseline_antenna2_name", &axis, &ends(1)?, json!({}))?;
        texts(
            group,
            "uvw_label",
            &[("uvw_label", 3)],
            &["u", "v", "w"].map(str::to_owned),
            json!({}),
        )?;
        if !part.mixed_polarizations.is_empty() {
            let known: HashMap<_, _> = part
                .mixed_polarizations
                .iter()
                .map(|(pair, names)| (*pair, names))
                .collect();
            let names = grid.baselines.iter().map(|pair| {
                let names = known.get(pair);
                names.ok_or_else(|| argument!("nobody says which polarizations the antennas {pair:?} have"))
            });
            let names = names.collect::<Result<Vec<_>>>()?;
            let names: Vec<_> = names.into_iter().flat_map(|names| names.iter().cloned()).collect();
            let axes = [("baseline_id", count), ("polarization", part.polarizations.len())];
            texts(group, "polarization_mixed", &axes, &names, json!({}))?;
        }
        Ok(())
    }

    /// Where the phases are zero, for every field, or for every time if one of them moves.
    fn centers(&self, group: &Group, is_single_dish: bool) -> Result<()> {
        let (all, grid) = (self.fields(), &self.grid);
        let kind = if grid.moves {
            "field_and_source_ephemeris"
        } else {
            "field_and_source"
        };
        let about = map(json!({"type": kind}));
        let group = &group.create_group(CENTERS, &about, false)?;
        let mut wanted = grid.fields.clone();
        if !grid.moves {
            wanted.sort_unstable();
            wanted.dedup();
        }
        let unique = unique_names(all);
        let names: Vec<_> = wanted.iter().map(|&number| unique[number as usize].clone()).collect();
        let direction = |(&number, i): (&i32, usize)| match grid.moves {
            true => all[number as usize].direction_at(grid.times[i]),
            false => Ok(all[number as usize].direction),
        };
        let directions = wanted.iter().zip(0..).map(direction).collect::<Result<Vec<_>>>()?;
        let (axis, coordinates) = match grid.moves {
            true => ("time", "field_name source_name"),
            false => ("field_name", "source_name"),
        };
        let axis = (axis, names.len());
        texts(group, "field_name", &[axis], &names, json!({}))?;
        texts(group, "source_name", &[axis], &names, json!({}))?;
        let labels = ("sky_dir_label", 2);
        texts(
            group,
            "sky_dir_label",
            &[labels],
            &["ra", "dec"].map(str::to_owned),
            json!({}),
        )?;
        let mut about = json!({"type": "sky_coord", "units": "rad", "coordinates": coordinates});
        let frame = &all[grid.fields[0] as usize].frame;
        if !frame.is_empty() {
            about["frame"] = sky_frame(frame).into();
        }
        let name = match is_single_dish {
            true => "FIELD_REFERENCE_CENTER_DIRECTION",
            false => "FIELD_PHASE_CENTER_DIRECTION",
        };
        numbers(group, name, &[axis, labels], directions.as_flattened(), about)
    }

    /// Visibilities, flags and weights.
    fn large(&self, group: &Group, axis: &str, names: &str, threads: usize) -> Result<()> {
        let part = self.part;
        let (channels, polarizations) = (part.channels(), part.polarizations.len());
        let (times, baselines) = (self.grid.times.len(), self.grid.baselines.len());
        let shape = [times, baselines, channels, polarizations];
        if shape.contains(&0) {
            return Err(argument!("every part needs a channel and a polarization"));
        }
        for (data, about) in self.groups.iter().enumerate() {
            let vis = part.dtype(Quantity::Vis, data);
            let vis = if vis == DType::Float16 { DType::Float32 } else { vis };
            let weights =
                match part.has(Quantity::Weights, data) && part.dtype(Quantity::Weights, data) == DType::Float64 {
                    true => DType::Float64,
                    false => DType::Float32,
                };
            let chunks = chunks(shape, vis.size());
            let array = |name: &str, dtype: DType, fill: Value, attributes: Value| {
                let new = New {
                    chunks: Some(chunks.to_vec()),
                    codecs: Some(codecs(dtype)),
                    fill,
                    dimensions: Some(["time", axis, "frequency", "polarization"].map(str::to_owned).to_vec()),
                    attributes: map(attributes),
                    ..New::of(Kind::Number(dtype), &shape)
                };
                group.create_array(name, &new, false)
            };
            let kind = json!({"type": "quantity", "units": "", "coordinates": names});
            let nothing = match is_real(vis)? {
                true => json!("NaN"),
                false => json!(["NaN", "NaN"]),
            };
            let vis_array = array(&about.vis, vis, nothing, kind.clone())?;
            let flag_array = about.flags.as_ref();
            let flag_array =
                flag_array.map(|name| array(name, DType::Bool, true.into(), json!({"coordinates": names})));
            let flag_array = flag_array.transpose()?;
            let weight_array = about
                .weights
                .as_ref()
                .map(|name| array(name, weights, json!("NaN"), kind.clone()));
            let weight_array = weight_array.transpose()?;
            // As many times as fill some chunks, and as fit into memory.
            let step = (PIECE / (vis.size() * baselines * channels * polarizations)).max(1);
            let step = step.next_multiple_of(chunks[0]);
            for first in (0..times).step_by(step) {
                let count = step.min(times - first);
                let rows = &self.grid.rows[first * baselines..][..count * baselines];
                let there: Vec<_> = rows
                    .iter()
                    .filter(|&&row| row != NOTHING)
                    .map(|&row| row as u64)
                    .collect();
                let piece = Piece::read(part, &some(&self.small.rows, 1, &there), data, [vis, weights], threads)?;
                let places = [
                    Along::Span(Span {
                        start: first,
                        count,
                        step: 1,
                    }),
                    Along::all(baselines),
                    Along::all(channels),
                    Along::all(polarizations),
                ];
                let put = |array: &torchzarr::Array, values: &bolide_base::Array, fill: u8| {
                    if there.len() == rows.len() {
                        return array.write(&places, values.bytes(), threads);
                    }
                    // Every byte of the fill is the same: with all bits set, a number is NaN.
                    let size = channels * polarizations * values.dtype().size();
                    let mut all = vec![fill; rows.len() * size];
                    let mut from = values.bytes().chunks(size);
                    for (row, out) in rows.iter().zip(all.chunks_mut(size)) {
                        if let Some(from) = (*row != NOTHING).then(|| from.next()).flatten() {
                            out.copy_from_slice(from);
                        }
                    }
                    array.write(&places, &all, threads)
                };
                put(&vis_array, &piece.vis, 0xff)?;
                flag_array.iter().try_for_each(|array| put(array, &piece.flags, 1))?;
                weight_array
                    .iter()
                    .try_for_each(|array| put(array, &piece.weights, 0xff))?;
            }
        }
        Ok(())
    }
}

/// The group with the directions.
const CENTERS: &str = "field_and_source_base_xds";

/// The shape of the parts that are compressed on their own. Whole times are best for whoever images or calibrates, and only
/// if one has too many bytes, it is cut along the channels, and then along the baselines.
fn chunks([times, baselines, channels, polarizations]: [usize; 4], size: usize) -> [usize; 4] {
    let channel = baselines * polarizations * size;
    if channel * channels <= CHUNK {
        return [
            (CHUNK / (channel * channels)).min(times),
            baselines,
            channels,
            polarizations,
        ];
    }
    if channel <= CHUNK {
        return [1, baselines, CHUNK / channel, polarizations];
    }
    [
        1,
        (CHUNK / (polarizations * size)).clamp(1, baselines),
        1,
        polarizations,
    ]
}

fn codecs(dtype: DType) -> Vec<Value> {
    let size = dtype.unit();
    let shuffle = if size == 1 { "noshuffle" } else { "shuffle" };
    let about = json!({"cname": "zstd", "clevel": 1, "shuffle": shuffle, "typesize": size, "blocksize": 0});
    vec![json!({"name": "blosc", "configuration": about})]
}

/// A small array along these axes, which have a name and a length.
fn small_array(
    group: &Group,
    name: &str,
    axes: &[(&str, usize)],
    kind: Kind,
    fill: Value,
    attributes: Value,
    bytes: &[u8],
) -> Result<()> {
    let shape: Vec<_> = axes.iter().map(|axis| axis.1).collect();
    let new = New {
        // All of it is in one chunk, unless there are very many rows.
        chunks: (bytes.len() <= CHUNK).then(|| shape.iter().map(|&n| n.max(1)).collect()),
        fill,
        dimensions: Some(axes.iter().map(|axis| axis.0.to_owned()).collect()),
        attributes: map(attributes),
        ..New::of(kind, &shape)
    };
    let places: Vec<_> = shape.iter().map(|&length| Along::all(length)).collect();
    group.create_array(name, &new, false)?.write(&places, bytes, 1)
}

fn numbers<T: Element>(
    group: &Group,
    name: &str,
    axes: &[(&str, usize)],
    numbers: &[T],
    attributes: Value,
) -> Result<()> {
    let array = bolide_base::Array::of(numbers, &[numbers.len()])?;
    let fill = if T::DTYPE == DType::Float64 {
        json!("NaN")
    } else {
        Value::Null
    };
    small_array(
        group,
        name,
        axes,
        Kind::Number(T::DTYPE),
        fill,
        attributes,
        array.bytes(),
    )
}

/// As letters of 4 bytes, which every program that reads Zarr knows.
fn texts(group: &Group, name: &str, axes: &[(&str, usize)], texts: &[String], attributes: Value) -> Result<()> {
    let width = texts.iter().map(|text| text.chars().count()).max().unwrap_or(0).max(1);
    let mut bytes = Vec::with_capacity(texts.len() * width * 4);
    for text in texts {
        let start = bytes.len();
        text.chars()
            .for_each(|letter| bytes.extend((letter as u32).to_ne_bytes()));
        bytes.resize(start + width * 4, 0);
    }
    small_array(group, name, axes, Kind::Letters(width), Value::Null, attributes, &bytes)
}

fn antennas(group: &Group, observation: &Observation) -> Result<()> {
    let antennas = &observation.antennas;
    let count = antennas.names.len();
    let each = ("antenna_name", count);
    texts(group, "antenna_name", &[each], &antennas.names, json!({}))?;
    texts(group, "station_name", &[each], &antennas.names, json!({}))?;
    texts(
        group,
        "telescope_name",
        &[each],
        &vec![observation.telescope.clone(); count],
        json!({}),
    )?;
    let mut mounts = antennas.mounts.clone();
    mounts.resize(count, String::new());
    texts(group, "mount", &[each], &mounts, json!({}))?;
    let labels = ["x", "y", "z"].map(str::to_owned);
    let axis = ("cartesian_pos_label", 3);
    texts(group, "cartesian_pos_label", &[axis], &labels, json!({}))?;
    let labels = ["pol_0", "pol_1"].map(str::to_owned);
    let receptors = ("receptor_label", 2);
    texts(group, "receptor_label", &[receptors], &labels, json!({}))?;
    let types = receptor_types(observation);
    let types: Vec<_> = types.iter().flatten().map(|letter| letter.to_string()).collect();
    texts(group, "polarization_type", &[each, receptors], &types, json!({}))?;
    let names = "mount station_name telescope_name";
    let about = json!({
        "type": "location",
        "units": "m",
        "frame": "ITRS",
        "coordinate_system": "geocentric",
        "origin_object_name": "earth",
        "coordinates": names,
    });
    numbers(group, "ANTENNA_POSITION", &[each, axis], &antennas.positions, about)?;
    if !antennas.diameters.is_empty() {
        let about = json!({"type": "quantity", "units": "m", "coordinates": names});
        numbers(group, "ANTENNA_DISH_DIAMETER", &[each], &antennas.diameters, about)?;
    }
    Ok(())
}

/// The names of all fields. Rows say with a name which one they mean, so those with the same one get their number as well.
fn unique_names(fields: &[Field]) -> Vec<String> {
    let mut count = HashMap::new();
    fields
        .iter()
        .for_each(|field| *count.entry(&field.name).or_insert(0) += 1);
    let name = |(i, field): (usize, &Field)| match count[&field.name] {
        1 => field.name.clone(),
        _ => format!("{}_{i}", field.name),
    };
    fields.iter().enumerate().map(name).collect()
}

fn map(value: Value) -> Map {
    match value {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

/// The names that Astropy has for the frames of casacore.
fn sky_frame(name: &str) -> String {
    match name {
        "J2000" => "fk5".to_owned(),
        "B1950" => "fk4".to_owned(),
        "AZEL" => "altaz".to_owned(),
        "SUPERGAL" => "supergalactic".to_owned(),
        "ITRF" => "itrs".to_owned(),
        name => name.to_lowercase(),
    }
}

/// The standard has the names of Astropy for some frames of frequencies, and those of casacore for the others.
fn observer(name: &str) -> String {
    match name {
        "LSRK" | "LSRD" | "ICRS" | "HCRS" | "LSR" => name.to_lowercase(),
        "GEO" => "gcrs".to_owned(),
        name => name.to_owned(),
    }
}

fn time_scale(name: &str) -> Result<&'static str> {
    Ok(match name {
        "UTC" => "utc",
        "TAI" | "IAT" => "tai",
        "TT" | "TDT" | "ET" => "tt",
        "UT1" | "UT" => "ut1",
        "TDB" => "tdb",
        "TCB" => "tcb",
        "TCG" => "tcg",
        _ => return Err(unsupported!("a Measurement Set v4 has no clock {name}")),
    })
}
