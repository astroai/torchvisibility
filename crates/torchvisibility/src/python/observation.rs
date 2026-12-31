//! `Observation` and `Part`: visibilities of any format.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bolide_base::python::{Goal, Library, View};
use bolide_base::{Array, DType, Element, Error, pool};
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyEllipsis, PyList, PyTuple};

use super::dysco::PyDysco;
use super::far::{Name, Source, away, name};
use super::select;
use super::table::Mode;
use super::values::Given;
use crate::{
    About, Antennas, Field, Format, Observation, Options, Part, Quantity, Selection, Setup, Span, Values, Writing,
};

/// What one gets without asking for anything: the first ones of all quantities, if the file has them.
const USUAL: usize = 4;

/// A file with visibilities, or a folder of files, in any format that this library knows.
#[pyclass(frozen, name = "Observation", module = "torchvisibility")]
pub struct PyObservation {
    observation: Observation,
    library: Library,
    options: Options,
    /// What it was opened from, if that was no path.
    source: Option<Py<PyAny>>,
    /// What makes it again in another process, if no file has it: something to call, and all that it takes.
    made: Option<Py<PyTuple>>,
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
            made: None,
        })
    }

    /// See `torchvisibility.from_tensors`.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn from_tensors(
        py: Python<'_>,
        parts: Vec<Bound<'_, PyDict>>,
        antenna_names: Vec<String>,
        antenna_positions: &Bound<'_, PyAny>,
        antenna_diameters: Option<Bound<'_, PyAny>>,
        antenna_mounts: Option<Vec<String>>,
        field_names: Vec<String>,
        field_directions: Option<Bound<'_, PyAny>>,
        field_frames: Vec<String>,
        telescope: String,
        time_scale: String,
        scan_names: Vec<String>,
        library: Library,
    ) -> PyResult<PyObservation> {
        let floats = |object: &Bound<'_, PyAny>, name, shape: &[usize]| {
            let given = named(
                name,
                Given::of(object).and_then(|given| given.with(DType::Float64, shape, 1)),
            )?;
            Ok::<_, PyErr>(given.into_array()?.numbers::<f64>().to_vec())
        };
        let arguments = (
            &parts,
            &antenna_names,
            antenna_positions,
            &antenna_diameters,
            &antenna_mounts,
            &field_names,
            &field_directions,
            &field_frames,
            &telescope,
            &time_scale,
            &scan_names,
            word(library),
        );
        let function = py.get_type::<PyObservation>().getattr("from_tensors")?;
        let made = (function, arguments).into_pyobject(py)?.unbind();
        let (count, fields) = (antenna_names.len(), field_names.len());
        let diameters = antenna_diameters.map(|all| floats(&all, "antenna_diameters", &[count]));
        let directions = match &field_directions {
            Some(directions) => floats(directions, "field_directions", &[fields, 2])?,
            None if fields == 0 => Vec::new(),
            None => return Err(PyValueError::new_err("the fields have names, but no directions")),
        };
        if field_frames.len() != fields {
            return Err(PyValueError::new_err("not every field has a frame"));
        }
        let fields = field_names.into_iter().zip(directions.as_chunks().0).zip(field_frames);
        let fields: Vec<_> = fields
            .map(|((name, &angles), frame)| Field::new(name, angles, frame))
            .collect();
        let about = About {
            telescope,
            antennas: Antennas {
                positions: floats(antenna_positions, "antenna_positions", &[count, 3])?,
                names: antenna_names,
                diameters: diameters.transpose()?.unwrap_or_default(),
                mounts: antenna_mounts.unwrap_or_default(),
            },
            scan_names,
            time_scale,
        };
        let parts = parts
            .iter()
            .map(|part| Ok(Arc::new(part_of(part)?)))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyObservation {
            observation: Observation::from_parts(about, Arc::new(fields.into()), &parts)?,
            library,
            options: Options::default(),
            source: None,
            made: Some(made),
        })
    }

    /// The same observation with these parts, which `part.select` and `part.replace` can have made. Together with `write`
    /// that is a new file with other numbers.
    ///
    /// Args:
    ///     parts: any parts of observations that have the same antennas and fields as this one.
    fn with_parts(slf: &Bound<'_, Self>, parts: Vec<Bound<'_, PyPart>>) -> PyResult<PyObservation> {
        let (py, this) = (slf.py(), slf.get());
        let arguments = (PyList::new(py, &parts)?,);
        let made = (slf.getattr("with_parts")?, arguments).into_pyobject(py)?.unbind();
        for part in &parts {
            let other = part.get().observation.get();
            let is_same = away(py, || {
                let (mine, other) = (&this.observation, &other.observation);
                Ok(Arc::ptr_eq(&mine.fields, &other.fields)
                    || mine.antennas == other.antennas && mine.fields.get()? == other.fields.get()?)
            })?;
            if !is_same {
                let text = "a part is from an observation with other antennas or fields";
                return Err(PyValueError::new_err(text));
            }
        }
        let parts: Vec<_> = parts.iter().map(|part| part.get().part.clone()).collect();
        let observation = &this.observation;
        let about = About {
            telescope: observation.telescope.clone(),
            antennas: observation.antennas.clone(),
            scan_names: observation.scan_names.clone(),
            time_scale: observation.time_scale.clone(),
        };
        Ok(PyObservation {
            observation: Observation::from_parts(about, observation.fields.clone(), &parts)?,
            library: this.library,
            options: this.options,
            source: None,
            made: Some(made),
        })
    }

    /// Write everything into a new file, in any format that this library knows. It gets its name when all of it is there.
    ///
    /// It has what the observation and its parts tell. What some formats have besides, such as pointings and the weather,
    /// stays behind.
    ///
    /// Args:
    ///     path: where the file goes. Measurement Sets are folders.
    ///     format: what `Observation.format` says of such files. Without this it is what the ending of the name says: `.ms`,
    ///         `.zarr` or `.ps`, `.uvfits` or `.fits`, and `.uvh5` or `.h5`.
    ///     overwrite: whether it takes the place of an observation that is there.
    ///     data: which visibilities, by their name in `Part.data`. Without this it is all of them for Measurement Sets, and
    ///         the first ones for the other formats, which have room for one.
    ///     compress: a `Dysco` to round visibilities, and weights that every channel has, in a Measurement Set v2. Those that
    ///         are flagged are not kept.
    ///     threads: at most so many.
    #[pyo3(signature = (path, format=None, *, overwrite=false, data=None, compress=None, threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn write(
        &self,
        py: Python<'_>,
        path: PathBuf,
        format: Option<&str>,
        overwrite: bool,
        data: Option<&str>,
        compress: Option<PyRef<'_, PyDysco>>,
        threads: Option<usize>,
    ) -> PyResult<()> {
        let found = match format {
            Some(name) => Format::ALL.into_iter().find(|format| format.name() == name),
            None => Format::of_name(&path),
        };
        let format = found.ok_or_else(|| {
            let names = Format::ALL.map(Format::name).join(", ");
            PyValueError::new_err(format!("what is it to be? format is one of: {names}"))
        })?;
        let how = Writing {
            format,
            replaces: overwrite,
            threads: threads.unwrap_or_else(pool::available),
            rounded: compress.map(|dysco| [dysco.vis, dysco.weights]),
        };
        away(py, || match data {
            Some(name) => self.observation.with_data(name)?.write(path, how),
            None => self.observation.write(path, how),
        })
    }

    /// None if the numbers are from tensors.
    #[getter]
    fn path(&self) -> Option<Name> {
        place(&self.observation.path)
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

    /// How the antennas stand and turn, by the names of casacore, such as `ALT-AZ`, or None if the file does not say. The
    /// name of one that nobody knows is empty.
    #[getter]
    fn antenna_mounts(&self) -> Option<Vec<String>> {
        let mounts = &self.observation.antennas.mounts;
        (!mounts.is_empty()).then(|| mounts.clone())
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
            origin: Origin::Place(i),
            part: part.clone(),
            library: this.library,
        };
        this.observation.parts.iter().enumerate().map(part).collect()
    }

    // Processes that load data get the path, and open the file themselves.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let this = slf.get();
        if let Some(made) = &this.made {
            return Ok(made.bind(slf.py()).clone());
        }
        let source = match &this.source {
            Some(source) => source.clone_ref(slf.py()),
            None => name(&this.observation.path).into_pyobject(slf.py())?.unbind(),
        };
        let options = (source, word(this.library), this.options.while_written, this.mode());
        (slf.get_type(), options).into_pyobject(slf.py())
    }

    fn __repr__(&self) -> String {
        let (path, parts) = (
            self.observation.path.display().to_string(),
            self.observation.parts.len(),
        );
        let parts = format!("{parts} parts");
        let all = [&path, self.format(), self.telescope(), &parts];
        let known: Vec<_> = all.into_iter().filter(|text| !text.is_empty()).collect();
        format!("Observation({})", known.join(", "))
    }
}

/// Rows with the same frequencies and polarizations. Every row is one pair of antennas at one time.
///
/// `part[rows]` and `part[rows, channels, polarizations]` are short for `part.read(...)`.
#[pyclass(frozen, name = "Part", module = "torchvisibility")]
pub struct PyPart {
    observation: Py<PyObservation>,
    origin: Origin,
    part: Arc<Part>,
    library: Library,
}

/// How another process gets the same part.
enum Origin {
    /// Its place in the observation.
    Place(usize),
    /// Something to call, and all that it takes.
    Made(Py<PyTuple>),
}

#[pymethods]
impl PyPart {
    /// Where the file has it. In a Measurement Set v4 that is a folder for this part. `Group` opens it, and has what lies
    /// beside the visibilities, such as pointings and the weather. None if no file has it.
    #[getter]
    fn path(&self) -> Option<Name> {
        place(&self.part.path)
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
        let has = |quantity: &&Quantity| self.part.has(**quantity, 0);
        Quantity::ALL
            .iter()
            .filter(has)
            .map(|quantity| quantity.name())
            .collect()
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

    /// A part with only some of the rows, channels and polarizations. Nothing is read before somebody reads from it.
    ///
    /// Args:
    ///     rows, channels, polarizations: the same as for `read`. A number is the same as a list with this number.
    ///     data: only these visibilities, by their name in `data`. Without this it is all of them.
    #[pyo3(signature = (rows=None, channels=None, polarizations=None, data=None))]
    fn select(
        slf: &Bound<'_, Self>,
        rows: Option<&Bound<'_, PyAny>>,
        channels: Option<&Bound<'_, PyAny>>,
        polarizations: Option<&Bound<'_, PyAny>>,
        data: Option<&str>,
    ) -> PyResult<PyPart> {
        let made = (slf.getattr("select")?, (rows, channels, polarizations, data));
        let this = slf.get();
        let (selection, _) = this.selection(rows, channels, polarizations, data)?;
        Ok(PyPart {
            observation: this.observation.clone_ref(slf.py()),
            origin: Origin::Made(made.into_pyobject(slf.py())?.unbind()),
            part: Arc::new(this.part.selected(&selection, data.is_none())?),
            library: this.library,
        })
    }

    /// The same part with these numbers in the place of those in the file, or besides them. The file stays as it is, and
    /// everything else still comes from it. `Observation.with_parts(...).write(...)` makes a file of it.
    ///
    /// Args:
    ///     values: a dictionary with a tensor of any library on any device for each quantity, in the shape that `read`
    ///         returns, or in one that fits as in all libraries, such as a single number. `vis` can be a dictionary with a
    ///         tensor for each name, such as {"DATA": ..., "MODEL_DATA": ...}. These are all visibilities of the new part.
    fn replace(slf: &Bound<'_, Self>, values: &Bound<'_, PyDict>) -> PyResult<PyPart> {
        let made = (slf.getattr("replace")?, (values,));
        let this = slf.get();
        let name = this.part.data.first().map_or("DATA", String::as_str);
        let is_complex = this.part.has(Quantity::Vis, 0)
            && matches!(this.part.dtype(Quantity::Vis, 0), DType::Complex64 | DType::Complex128);
        let shape = [
            this.part.rows as usize,
            this.part.channels(),
            this.part.polarizations.len(),
        ];
        Ok(PyPart {
            observation: this.observation.clone_ref(slf.py()),
            origin: Origin::Made(made.into_pyobject(slf.py())?.unbind()),
            part: Arc::new(this.part.replaced(values_of(values, name, is_complex, shape)?)?),
            library: this.library,
        })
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
            inputs.push((quantity, named(quantity.name(), given)?));
        }
        away(py, || {
            let bytes = inputs.iter().map(|(quantity, given)| Ok((*quantity, given.bytes()?)));
            part.write(&selection, bytes.collect::<bolide_base::Result<_>>()?, threads)
        })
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
                let usual = Quantity::ALL[..USUAL]
                    .iter()
                    .filter(|&&quantity| part.has(quantity, data));
                usual.map(|quantity| quantity.name().to_owned()).collect()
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
        let i = match &self.origin {
            Origin::Place(i) => i,
            Origin::Made(made) => return Ok(made.bind(py).clone()),
        };
        let module = py.import("torchvisibility._core")?;
        (module.getattr("_part")?, (self.observation.clone_ref(py), i)).into_pyobject(py)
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

fn quantity_named(name: &str) -> PyResult<Quantity> {
    let found = Quantity::ALL.into_iter().find(|quantity| quantity.name() == name);
    found.ok_or_else(|| {
        let names = Quantity::ALL.map(Quantity::name).join(", ");
        PyValueError::new_err(format!("there is no quantity {name}, but {names}"))
    })
}

fn place(path: &Path) -> Option<Name> {
    (!path.as_os_str().is_empty()).then(|| name(path))
}

/// The name of a library, as somebody writes it.
fn word(library: Library) -> Option<&'static str> {
    match library {
        Library::Nobody => None,
        Library::PyTorch => Some("torch"),
        Library::Jax => Some("jax"),
        Library::NumPy => Some("numpy"),
    }
}

/// An error about a value says which one it is.
fn named<T>(name: &str, result: PyResult<T>) -> PyResult<T> {
    result.map_err(|error| {
        Python::attach(|py| match error.is_instance_of::<PyValueError>(py) {
            true => PyValueError::new_err(format!("{name}: {}", error.value(py))),
            false => error,
        })
    })
}

/// Tensors for the quantities of a part with so many rows, channels and polarizations. `name` is for visibilities that have
/// none, and `is_complex` says what those were that these replace.
fn values_of(values: &Bound<'_, PyDict>, name: &str, is_complex: bool, shape: [usize; 3]) -> PyResult<Values> {
    let mut all = Values::new();
    for (key, value) in values {
        let key = key.extract::<String>()?;
        let quantity = quantity_named(&key)?;
        if quantity == Quantity::Vis {
            let several = match value.cast::<PyDict>() {
                Ok(several) => several
                    .iter()
                    .map(|(name, value)| Ok((name.extract()?, value)))
                    .collect(),
                Err(_) => Ok(vec![(name.to_owned(), value)]),
            };
            let several = several.and_then(|several: Vec<(String, _)>| {
                let given = |(name, value)| Ok((name, Given::of(&value)?));
                several.into_iter().map(given).collect::<PyResult<Vec<_>>>()
            })?;
            // Numbers without an imaginary part stay so for a single dish, but not beside others that have one.
            let is_real = |(_, given): &(_, Given)| matches!(given.dtype(), DType::Float32 | DType::Float64);
            let all_real = !is_complex && several.iter().all(is_real);
            for (name, given) in several {
                let dtype = match given.dtype() {
                    dtype @ (DType::Complex64 | DType::Complex128) => dtype,
                    dtype @ (DType::Float32 | DType::Float64) if all_real => dtype,
                    _ => DType::Complex64,
                };
                let array = named(&name, given.with(dtype, &shape, pool::available()))?.into_array()?;
                all.push((quantity, Some(name), array));
            }
            continue;
        }
        let (dtype, shape) = match quantity {
            Quantity::Flags => (DType::Bool, &shape[..]),
            Quantity::Weights => (DType::Float32, &shape[..]),
            Quantity::Uvw => (DType::Float64, &[shape[0], 3][..]),
            Quantity::Time | Quantity::IntegrationTime => (DType::Float64, &shape[..1]),
            _ => (DType::Int32, &shape[..1]),
        };
        let given = named(&key, Given::of(&value)?.with(dtype, shape, pool::available()))?;
        all.push((quantity, None, given.into_array()?));
    }
    Ok(all)
}

/// A part from tensors, and from what else belongs to one.
fn part_of(about: &Bound<'_, PyDict>) -> PyResult<Part> {
    let values = about.copy()?;
    let take = |name: &str| {
        let value = values.get_item(name)?;
        if value.is_some() {
            values.del_item(name)?;
        }
        Ok::<_, PyErr>(value)
    };
    let missing = |name| PyValueError::new_err(format!("a part has no {name}"));
    let frequencies = take("frequencies")?.ok_or_else(|| missing("frequencies"))?;
    let frequencies = Given::of(&frequencies)?;
    let count = frequencies.shape().first().copied().unwrap_or(1);
    let floats = |name, given: Given| {
        let given = named(name, given.with(DType::Float64, &[count], 1))?;
        Ok::<_, PyErr>(given.into_array()?.numbers::<f64>().to_vec())
    };
    let widths = take("channel_widths")?.ok_or_else(|| missing("channel_widths"))?;
    let mixed = take("mixed_polarizations")?.map(|mixed| mixed.extract::<HashMap<(i32, i32), Vec<String>>>());
    let mixed = mixed.transpose()?.unwrap_or_default().into_iter();
    let mut mixed: Vec<_> = mixed.map(|((a, b), names)| ([a, b], names)).collect();
    mixed.sort();
    let setup = Setup {
        frequencies: floats("frequencies", frequencies)?,
        channel_widths: floats("channel_widths", Given::of(&widths)?)?,
        frequency_frame: take("frequency_frame")?.map_or(Ok(String::new()), |frame| frame.extract())?,
        polarizations: take("polarizations")?
            .ok_or_else(|| missing("polarizations"))?
            .extract()?,
        mixed_polarizations: mixed,
    };
    let time = values.get_item("time")?.ok_or_else(|| missing("time"))?;
    let rows = Given::of(&time)?.shape().first().copied();
    let rows = rows.ok_or_else(|| PyValueError::new_err("time: every row has one, so it has to have an axis"))?;
    let shape = [rows, count, setup.polarizations.len()];
    Ok(Part::from_arrays(setup, values_of(&values, "DATA", false, shape)?)?)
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
        let quantity = quantity_named(name)?;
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
        if quantity_named(&name).is_err() {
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
