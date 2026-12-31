//! `Observation` and `Part`: visibilities of any format.

use std::collections::HashMap;
use std::sync::Arc;

use bolide_base::python::{Goal, Library, View};
use bolide_base::{Array, DType, Element, Error, pool};
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyEllipsis, PyTuple};

use super::far::{Name, Source, away, name};
use super::select;
use super::table::Mode;
use super::values::Given;
use crate::{Observation, Options, Part, Quantity, Selection, Span};

const QUANTITIES: [(&str, Quantity); 11] = [
    ("vis", Quantity::Vis),
    ("flags", Quantity::Flags),
    ("weights", Quantity::Weights),
    ("uvw", Quantity::Uvw),
    ("time", Quantity::Time),
    ("integration_time", Quantity::IntegrationTime),
    ("antenna1", Quantity::Antenna1),
    ("antenna2", Quantity::Antenna2),
    ("field", Quantity::Field),
    ("scan", Quantity::Scan),
    ("direction", Quantity::Direction),
];
/// What one gets without asking for anything: the first ones of the list, if the file has them.
const USUAL: usize = 4;

/// A file with visibilities, or a folder of files, in any format that this library knows.
#[pyclass(frozen, name = "Observation", module = "torchvisibility")]
pub struct PyObservation {
    observation: Observation,
    library: Library,
    options: Options,
    /// What it was opened from, if that was no path.
    source: Option<Py<PyAny>>,
}

#[pymethods]
impl PyObservation {
    #[new]
    #[pyo3(signature = (path, library=Library::PyTorch, while_written=false, mode="r"))]
    fn new(path: &Bound<'_, PyAny>, library: Library, while_written: bool, mode: &str) -> PyResult<PyObservation> {
        let to_change = Mode::named(mode)? == Mode::Change;
        let options = Options {
            while_written,
            to_change,
        };
        let found = Source::of(path)?;
        let source = matches!(found, Source::Far(..)).then(|| path.clone().unbind());
        let observation = away(path.py(), || match found {
            Source::Disk(path) => Observation::open_with(path, options),
            Source::Far(store, name) => Observation::open_from(store, name, options),
        })?;
        Ok(PyObservation {
            observation,
            library,
            options,
            source,
        })
    }

    #[getter]
    fn path(&self) -> Name {
        name(&self.observation.path)
    }

    /// "r" to read, or "r+" to change it as well.
    #[getter]
    fn mode(&self) -> &'static str {
        match self.options.to_change {
            true => Mode::Change.name(),
            false => Mode::Read.name(),
        }
    }

    #[getter]
    fn format(&self) -> &'static str {
        self.observation.format
    }

    #[getter]
    fn telescope(&self) -> &str {
        &self.observation.telescope
    }

    /// How the clock runs that all times are from, such as `UTC` or `TAI`.
    #[getter]
    fn time_scale(&self) -> &str {
        &self.observation.time_scale
    }

    #[getter]
    fn antenna_names(&self) -> Vec<String> {
        self.observation.antennas.names.clone()
    }

    /// Metres from the centre of the Earth, in the shape (antennas, 3).
    #[getter]
    fn antenna_positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let positions = &self.observation.antennas.positions;
        tensor(py, positions, &[positions.len() / 3, 3], self.library)
    }

    /// Metres, or None if the file does not say.
    #[getter]
    fn antenna_diameters<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let diameters = &self.observation.antennas.diameters;
        let has_any = !diameters.is_empty();
        has_any
            .then(|| tensor(py, diameters, &[diameters.len()], self.library))
            .transpose()
    }

    #[getter]
    fn field_names(&self, py: Python) -> PyResult<Vec<String>> {
        let fields = away(py, || self.observation.fields.get())?;
        Ok(fields.iter().map(|field| field.name.clone()).collect())
    }

    /// Where the phases are zero: two angles in radians for each field. For something that moves, that is where it was at
    /// first, or NaN if the file does not say, and the quantity `direction` has it for each row.
    #[getter]
    fn field_directions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let fields = away(py, || self.observation.fields.get())?;
        let angles: Vec<_> = fields.iter().flat_map(|field| field.direction).collect();
        tensor(py, &angles, &[angles.len() / 2, 2], self.library)
    }

    /// What the angles are, such as `ICRS` or `J2000`. Empty if the file does not say.
    #[getter]
    fn field_frames(&self, py: Python) -> PyResult<Vec<String>> {
        let fields = away(py, || self.observation.fields.get())?;
        Ok(fields.iter().map(|field| field.frame.clone()).collect())
    }

    /// If scans have names that are no numbers, all of these. Then `scan` is a place in this list.
    #[getter]
    fn scan_names(&self) -> Vec<String> {
        self.observation.scan_names.clone()
    }

    /// The parts of the observation, each with one set of frequencies and polarizations.
    #[getter]
    fn parts(slf: &Bound<'_, Self>) -> Vec<PyPart> {
        let this = slf.get();
        let part = |(i, part): (usize, &Arc<Part>)| PyPart {
            observation: slf.clone().unbind(),
            i,
            part: part.clone(),
            library: this.library,
        };
        this.observation.parts.iter().enumerate().map(part).collect()
    }

    // Processes that load data get the path, and open the file themselves.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let this = slf.get();
        let library = match this.library {
            Library::Nobody => None,
            Library::PyTorch => Some("torch"),
            Library::Jax => Some("jax"),
            Library::NumPy => Some("numpy"),
        };
        let source = match &this.source {
            Some(source) => source.clone_ref(slf.py()),
            None => this.path().into_pyobject(slf.py())?.unbind(),
        };
        let options = (source, library, this.options.while_written, this.mode());
        (slf.get_type(), options).into_pyobject(slf.py())
    }

    fn __repr__(&self) -> String {
        let (path, format, parts) = (self.observation.path.display(), self.format(), &self.observation.parts);
        format!(
            "Observation({path}, {format}, {}, {} parts)",
            self.telescope(),
            parts.len()
        )
    }
}

/// Rows with the same frequencies and polarizations. Every row is one pair of antennas at one time.
///
/// `part[rows]` and `part[rows, channels, polarizations]` are short for `part.read(...)`.
#[pyclass(frozen, name = "Part", module = "torchvisibility")]
pub struct PyPart {
    observation: Py<PyObservation>,
    i: usize,
    part: Arc<Part>,
    library: Library,
}

#[pymethods]
impl PyPart {
    /// Where the file has it. In a Measurement Set v4 that is a folder for this part. `Group` opens it, and has what lies
    /// beside the visibilities, such as pointings and the weather.
    #[getter]
    fn path(&self) -> Name {
        name(&self.part.path)
    }

    /// For whom the frequencies are right, by the names of casacore, such as `TOPO` or `LSRK`. Empty if the file does not
    /// say.
    #[getter]
    fn frequency_frame(&self) -> &str {
        &self.part.frequency_frame
    }

    /// Hertz, for every channel.
    #[getter]
    fn frequencies<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        tensor(py, &self.part.frequencies, &[self.part.channels()], self.library)
    }

    #[getter]
    fn channel_widths<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        tensor(
            py,
            &self.part.channel_widths,
            &[self.part.channel_widths.len()],
            self.library,
        )
    }

    /// Their names, such as `XX` or `RL`.
    #[getter]
    fn polarizations(&self) -> Vec<String> {
        self.part.polarizations.clone()
    }

    /// The true names for each pair of antennas, if those have different ones. Then `polarizations` has `PP`, `PQ`, `QP`
    /// and `QQ`. Otherwise None.
    #[getter]
    fn mixed_polarizations(&self) -> Option<HashMap<(i32, i32), Vec<String>>> {
        let mixed = &self.part.mixed_polarizations;
        let names = mixed.iter().map(|([a, b], names)| ((*a, *b), names.clone()));
        (!mixed.is_empty()).then(|| names.collect())
    }

    /// Which visibilities there are, such as `DATA` and `CORRECTED_DATA`.
    #[getter]
    fn data(&self) -> Vec<String> {
        self.part.data.clone()
    }

    /// What can be read, such as `vis` and `uvw`.
    #[getter]
    fn quantities(&self) -> Vec<&'static str> {
        let has = |(_, quantity): &&(_, Quantity)| self.part.has(*quantity, 0);
        QUANTITIES.iter().filter(has).map(|(name, _)| *name).collect()
    }

    /// Rows, channels and polarizations.
    #[getter]
    fn shape(&self) -> (usize, usize, usize) {
        let part = &self.part;
        (part.rows as usize, part.channels(), part.polarizations.len())
    }

    fn __len__(&self) -> usize {
        self.part.rows as usize
    }

    fn __bool__(&self) -> bool {
        true
    }

    fn __getitem__<'py>(&self, py: Python<'py>, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
        let [rows, channels, polarizations] = &axes(key)?;
        let (rows, channels, polarizations) = (rows.as_ref(), channels.as_ref(), polarizations.as_ref());
        let same = (None, None, None, None, None, None, None);
        let (quantities, data, dtypes, out, library, device, threads) = same;
        self.read(
            py,
            rows,
            channels,
            polarizations,
            quantities,
            data,
            dtypes,
            out,
            library,
            device,
            threads,
        )
    }

    fn __setitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>, values: &Bound<'_, PyDict>) -> PyResult<()> {
        let [rows, channels, polarizations] = &axes(key)?;
        let (rows, channels, polarizations) = (rows.as_ref(), channels.as_ref(), polarizations.as_ref());
        self.write(py, values, rows, channels, polarizations, None, None)
    }

    /// Put numbers in the place of those in the file, which has to be open with `mode="r+"`. Whoever reads the same rows
    /// gets them from then on. Everything else stays as it is.
    ///
    /// Args:
    ///     values: a dictionary with a tensor of any library on any device for each quantity, in the shape that `read`
    ///         returns, or in one that fits as in all libraries, such as a single number.
    ///     rows: a number, a slice, or a list or tensor of numbers or booleans.
    ///     channels: a number or a slice.
    ///     polarizations: a number, a slice, a name or a list of names.
    ///     data: which visibilities, by their name in `data`. Without this it is the first name there.
    ///     threads: at most so many.
    #[pyo3(signature = (values, rows=None, channels=None, polarizations=None, *, data=None, threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn write(
        &self,
        py: Python<'_>,
        values: &Bound<'_, PyDict>,
        rows: Option<&Bound<'_, PyAny>>,
        channels: Option<&Bound<'_, PyAny>>,
        polarizations: Option<&Bound<'_, PyAny>>,
        data: Option<&str>,
        threads: Option<usize>,
    ) -> PyResult<()> {
        Mode::named(self.observation.get().mode())?.check()?;
        let part = &*self.part;
        let (selection, stays) = self.selection(rows, channels, polarizations, data)?;
        let threads = threads.unwrap_or_else(pool::available);
        let mut inputs = Vec::new();
        for (name, value) in values {
            let quantity = self.quantity(&name.extract::<String>()?, selection.data)?;
            let shape = shape_of(part, quantity, &selection, stays);
            let given = Given::of(&value)?.with(part.dtype(quantity, selection.data), &shape, threads);
            inputs.push((
                quantity,
                given.map_err(|error| {
                    if error.is_instance_of::<PyValueError>(py) {
                        PyValueError::new_err(format!("{name}: {}", error.value(py)))
                    } else {
                        error
                    }
                })?,
            ));
        }
        Ok(away(py, || {
            let bytes = inputs.iter().map(|(quantity, given)| Ok((*quantity, given.bytes()?)));
            part.write(&selection, bytes.collect::<bolide_base::Result<_>>()?, threads)
        })?)
    }

    /// Read some rows, or all of them, as a dictionary of tensors.
    ///
    /// Args:
    ///     rows: a number, a slice, or a list or tensor of numbers or booleans.
    ///     channels: a number or a slice.
    ///     polarizations: a number, a slice, a name or a list of names.
    ///     quantities: any of vis, flags, weights, uvw, time, integration_time, antenna1, antenna2, field, scan and
    ///         direction.
    ///         Without this it is the first four, or those of them that the file has.
    ///     data: which visibilities, by their name in `data`. Without this it is the first name there.
    ///     dtypes: a type for each quantity that should not have the type of the file, as in {"uvw": "float32"}.
    ///     out: a dictionary of tensors of any library for the results, in the memory of the CPU.
    ///     library: torch, jax or numpy, if it is not the one that the observation was opened with.
    ///     device: where tensors of PyTorch go, such as "cuda", if it is not the memory of the CPU.
    ///     threads: at most so many.
    #[pyo3(signature = (rows=None, channels=None, polarizations=None, *, quantities=None, data=None, dtypes=None,
                        out=None, library=None, device=None, threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn read<'py>(
        &self,
        py: Python<'py>,
        rows: Option<&Bound<'py, PyAny>>,
        channels: Option<&Bound<'py, PyAny>>,
        polarizations: Option<&Bound<'py, PyAny>>,
        quantities: Option<Vec<String>>,
        data: Option<&str>,
        dtypes: Option<&Bound<'py, PyDict>>,
        out: Option<&Bound<'py, PyDict>>,
        library: Option<Library>,
        device: Option<Bound<'py, PyAny>>,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let goal = Goal::new(library.unwrap_or(self.library), device)?;
        let part = &*self.part;
        let (selection, stays) = self.selection(rows, channels, polarizations, data)?;
        let data = selection.data;
        let names = match (quantities, out) {
            (Some(names), _) => names,
            (None, Some(out)) => out.keys().extract()?,
            (None, None) => {
                let usual = QUANTITIES[..USUAL]
                    .iter()
                    .filter(|(_, quantity)| part.has(*quantity, data));
                usual.map(|(name, _)| name.to_string()).collect()
            }
        };
        check_names(&names, dtypes, out)?;
        let threads = threads.unwrap_or_else(pool::available);
        let (mut made, mut givens) = (Vec::new(), Vec::new());
        for name in &names {
            let quantity = self.quantity(name, data)?;
            let shape = shape_of(part, quantity, &selection, stays);
            let given = out.map(|out| out.get_item(name)).transpose()?.flatten();
            let view = given.as_ref().map(View::of).transpose()?;
            let wanted = dtypes.map(|dtypes| dtypes.get_item(name)).transpose()?.flatten();
            let dtype = match (wanted, &view) {
                (Some(wanted), _) => dtype_of(&wanted)?,
                (None, Some(view)) => view.dtype(),
                (None, None) => part.dtype(quantity, data),
            };
            let target = match view {
                Some(view) => {
                    select::check_out(&view, dtype, &shape)?;
                    Target::Given(view)
                }
                None => Target::Own(py.detach(|| Array::new(dtype, &shape))?),
            };
            made.push((quantity, dtype, target));
            givens.push(given);
        }
        away(py, || {
            let mut outputs = Vec::new();
            for (quantity, dtype, target) in &mut made {
                let bytes = match target {
                    Target::Given(view) => view.bytes_mut()?,
                    Target::Own(array) => array.bytes_mut(),
                };
                outputs.push((*quantity, *dtype, bytes));
            }
            check_places(&outputs)?;
            part.read(&selection, outputs, threads)
        })?;
        let result = PyDict::new(py);
        for ((name, given), (.., target)) in names.iter().zip(givens).zip(made) {
            match target {
                Target::Own(array) => result.set_item(name, goal.give(py, array)?)?,
                Target::Given(_) => result.set_item(name, given)?,
            }
        }
        Ok(result)
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let module = py.import("torchvisibility._core")?;
        (module.getattr("_part")?, (self.observation.clone_ref(py), self.i)).into_pyobject(py)
    }

    fn __repr__(&self) -> String {
        let part = &self.part;
        let (first, last) = (part.frequencies.first(), part.frequencies.last());
        let megahertz = |frequency: Option<&f64>| frequency.map_or(f64::NAN, |f| f / 1e6);
        format!(
            "Part({} rows, {} channels from {:.6} to {:.6} MHz, {})",
            part.rows,
            part.channels(),
            megahertz(first),
            megahertz(last),
            part.polarizations.join(" ")
        )
    }
}

/// Rows, channels and polarizations from what somebody writes between brackets.
fn axes<'py>(key: &Bound<'py, PyAny>) -> PyResult<[Option<Bound<'py, PyAny>>; 3]> {
    const AXES: usize = 3;
    let keys: Vec<_> = match key.cast::<PyTuple>() {
        Ok(tuple) => tuple.iter().collect(),
        Err(_) => vec![key.clone()],
    };
    let is_rest = |key: &Bound<'_, PyAny>| key.is_instance_of::<PyEllipsis>();
    let rest = keys.iter().filter(|key| is_rest(key)).count();
    if rest > 1 || keys.len() - rest > AXES {
        return Err(PyIndexError::new_err("a part has rows, channels and polarizations"));
    }
    // Three dots stand for all axes that nobody names.
    let missing = AXES + rest - keys.len();
    let mut keys = keys.into_iter().flat_map(|key| match is_rest(&key) {
        true => vec![None; missing],
        false => vec![Some(key)],
    });
    Ok(std::array::from_fn(|_| keys.next().flatten()))
}

/// The shape of a quantity, without the axes that do not stay.
fn shape_of(
    part: &Part,
    quantity: Quantity,
    selection: &Selection,
    [rows, channels, polarizations]: [bool; 3],
) -> Vec<usize> {
    let whole = part.shape(quantity, selection);
    let mut stays = vec![rows];
    stays.extend(match whole.len() {
        3 => vec![channels, polarizations],
        n => vec![true; n - 1],
    });
    let axes = whole.into_iter().zip(stays);
    axes.filter(|axis| axis.1).map(|axis| axis.0).collect()
}

/// What `pickle` calls to get a part again.
#[pyfunction]
#[pyo3(name = "_part")]
pub fn part(observation: &Bound<'_, PyObservation>, i: usize) -> PyResult<PyPart> {
    let parts = PyObservation::parts(observation);
    let part = parts.into_iter().nth(i);
    part.ok_or_else(|| PyIndexError::new_err(format!("there is no part {i} any more")))
}

/// Where a result goes.
enum Target {
    Given(View),
    Own(Array),
}

impl PyPart {
    /// What somebody selects, and which of the three axes stay.
    fn selection(
        &self,
        rows: Option<&Bound<'_, PyAny>>,
        channels: Option<&Bound<'_, PyAny>>,
        polarizations: Option<&Bound<'_, PyAny>>,
        data: Option<&str>,
    ) -> PyResult<(Selection<'static>, [bool; 3])> {
        let (rows, is_single) = select::rows(rows, self.part.rows)?;
        let (channels, keeps_channels) = select::axis(channels, self.part.channels())?;
        let (polarizations, keeps_polarizations) = self.polarization_span(polarizations)?;
        let data = data.map_or(Ok(0), |data| self.data_named(data))?;
        let selection = Selection {
            data,
            rows,
            channels,
            polarizations,
        };
        Ok((selection, [!is_single, keeps_channels, keeps_polarizations]))
    }

    fn quantity(&self, name: &str, data: usize) -> PyResult<Quantity> {
        let found = QUANTITIES.iter().find(|(other, _)| *other == name);
        let Some(&(_, quantity)) = found else {
            let names: Vec<_> = QUANTITIES.iter().map(|(name, _)| *name).collect();
            let text = format!("there is no quantity {name}, but {}", names.join(", "));
            return Err(PyValueError::new_err(text));
        };
        if !self.part.has(quantity, data) {
            return Err(PyValueError::new_err(format!("the file has no {name} for this part")));
        }
        Ok(quantity)
    }

    fn data_named(&self, name: &str) -> PyResult<usize> {
        let names = &self.part.data;
        let place = names.iter().position(|other| other == name);
        place.ok_or_else(|| PyValueError::new_err(format!("there are no visibilities {name}, but {names:?}")))
    }

    /// Polarizations can also be chosen by their names, if they are equally far from each other in the file.
    fn polarization_span(&self, object: Option<&Bound<'_, PyAny>>) -> PyResult<(Span, bool)> {
        let names = &self.part.polarizations;
        let place = |name: &String| {
            let place = names.iter().position(|other| other == name);
            place.ok_or_else(|| PyValueError::new_err(format!("there is no polarization {name}, but {names:?}")))
        };
        let Some(object) = object else {
            return select::axis(None, names.len());
        };
        if let Ok(name) = object.extract::<String>() {
            let start = place(&name)?;
            return Ok((
                Span {
                    start,
                    count: 1,
                    step: 1,
                },
                false,
            ));
        }
        let Ok(wanted) = object.extract::<Vec<String>>() else {
            return select::axis(Some(object), names.len());
        };
        let places = wanted.iter().map(place).collect::<PyResult<Vec<_>>>()?;
        let step = match places[..] {
            [first, second, ..] => second.wrapping_sub(first),
            _ => 1,
        };
        if step == 0 || step > names.len() || places.windows(2).any(|pair| pair[1].wrapping_sub(pair[0]) != step) {
            let text = format!("{wanted:?} have to follow each other in equal steps in {names:?}");
            return Err(PyValueError::new_err(text));
        }
        let (start, count) = (places.first().copied().unwrap_or(0), places.len());
        Ok((Span { start, count, step }, true))
    }
}

/// Nothing that somebody asks for may be passed over, such as a name with a mistake in it.
fn check_names(names: &[String], dtypes: Option<&Bound<'_, PyDict>>, out: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    if let Some(twice) = (1..names.len()).find(|&i| names[..i].contains(&names[i])) {
        return Err(PyValueError::new_err(format!("{} is there twice", names[twice])));
    }
    for name in out.into_iter().flat_map(|out| out.keys()) {
        let name = name.extract::<String>()?;
        if !names.contains(&name) {
            let text = format!("there is a tensor for {name}, which is not among the quantities");
            return Err(PyValueError::new_err(text));
        }
    }
    // Types can be the same for all files, also for those that do not have every quantity.
    for name in dtypes.into_iter().flat_map(|dtypes| dtypes.keys()) {
        let name = name.extract::<String>()?;
        if !QUANTITIES.iter().any(|(other, _)| *other == name) {
            return Err(PyValueError::new_err(format!(
                "there is a type for {name}, which is no quantity"
            )));
        }
    }
    Ok(())
}

/// Two results in the same memory would destroy each other, while several threads write to them.
fn check_places(outputs: &[(Quantity, DType, &mut [u8])]) -> bolide_base::Result<()> {
    let mut places: Vec<_> = outputs.iter().map(|(.., bytes)| bytes.as_ptr_range()).collect();
    places.retain(|place| !place.is_empty());
    places.sort_by_key(|place| place.start);
    match places.windows(2).any(|pair| pair[1].start < pair[0].end) {
        true => Err(Error::Argument("two of the tensors in out share their memory".into())),
        false => Ok(()),
    }
}

/// A type by its name, or as `torch.float32`, `jax.numpy.float32` or `numpy.float32`.
fn dtype_of(object: &Bound<'_, PyAny>) -> PyResult<DType> {
    let name = match object.extract::<String>() {
        Ok(name) => name,
        Err(_) => match object.getattr_opt("__name__")? {
            Some(name) => name.extract()?,
            None => object.str()?.to_string(),
        },
    };
    let dtype = DType::named(name.rsplit('.').next().unwrap_or_default());
    dtype.ok_or_else(|| PyTypeError::new_err(format!("there is no type {name}")))
}

fn tensor<'py, T: Element>(
    py: Python<'py>,
    numbers: &[T],
    shape: &[usize],
    library: Library,
) -> PyResult<Bound<'py, PyAny>> {
    let array = Array::of(numbers, shape)?;
    array.into_python(py, library)
}
