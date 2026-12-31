//! `Group` and `Variable`: any store of Zarr.

use bolide_base::python::{Goal, Library, View};
use bolide_base::{Array, pool};
use pyo3::exceptions::{PyIndexError, PyKeyError, PyOSError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyEllipsis, PyList, PyTuple};
use torchzarr::{Group, Kind, Value};

use super::far::{Name, Source, away, name};
use super::select;
use crate::convert::span;

/// A folder of Zarr with variables and other groups, such as a processing set of the Measurement Set v4.
#[pyclass(frozen, name = "Group", module = "torchvisibility")]
pub struct PyGroup(Group);

#[pymethods]
impl PyGroup {
    #[new]
    fn new(path: &Bound<'_, PyAny>) -> PyResult<PyGroup> {
        let source = Source::of(path)?;
        let open = || match source {
            Source::Disk(path) => Group::open(path),
            Source::Far(store, name) => Group::open_from(store, name),
        };
        Ok(PyGroup(away(path.py(), open)?))
    }

    #[getter]
    fn path(&self) -> Name {
        name(self.0.path())
    }

    #[getter]
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        dictionary(py, self.0.attributes())
    }

    /// The names of the variables.
    #[getter]
    fn variables(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        away(py, || self.names(false))
    }

    /// The names of the groups in this one.
    #[getter]
    fn groups(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        away(py, || self.names(true))
    }

    /// A variable or a group by its name, which can have several parts, as in `antenna_xds/ANTENNA_POSITION`.
    fn __getitem__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        enum Found {
            Group(Group),
            Array(Box<torchzarr::Array>),
            Nothing,
        }
        let find = || match self.0.has(name) {
            false => Ok(Found::Nothing),
            true if self.0.has_group(name) => self.0.group(name).map(Found::Group),
            true => self.0.array(name).map(|array| Found::Array(Box::new(array))),
        };
        match away(py, find)? {
            Found::Group(group) => Ok(Py::new(py, PyGroup(group))?.into_any()),
            Found::Array(array) => Ok(Py::new(py, PyVariable(*array))?.into_any()),
            Found::Nothing => {
                let text = format!("{} has nothing with the name {name}", self.0.path().display());
                Err(PyKeyError::new_err(text))
            }
        }
    }

    fn __contains__(&self, py: Python<'_>, name: &str) -> bool {
        py.detach(|| self.0.has(name))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let path = self.0.path().display();
        let count = || PyResult::Ok((self.variables(py)?.len(), self.groups(py)?.len()));
        match count() {
            Ok((variables, groups)) => Ok(format!("Group({path}, {variables} variables, {groups} groups)")),
            // Not every server says what it has.
            Err(error) if error.is_instance_of::<PyOSError>(py) => Ok(format!("Group({path})")),
            Err(error) => Err(error),
        }
    }
}

impl PyGroup {
    fn names(&self, are_groups: bool) -> bolide_base::Result<Vec<String>> {
        let mut names = self.0.names()?;
        names.retain(|name| self.0.has_group(name) == are_groups);
        Ok(names)
    }
}

/// An array in a group. `variable[...]` reads from it, as from a tensor.
#[pyclass(frozen, name = "Variable", module = "torchvisibility")]
pub struct PyVariable(torchzarr::Array);

#[pymethods]
impl PyVariable {
    #[getter]
    fn path(&self) -> Name {
        name(self.0.path())
    }

    /// The type of the numbers, `string`, or `record` and `bytes`, for which torchzarr is.
    #[getter]
    fn dtype(&self) -> &'static str {
        match self.0.form.kind {
            Kind::Number(dtype) => dtype.name(),
            Kind::Record(_) => "record",
            Kind::Blobs => "bytes",
            _ => "string",
        }
    }

    /// What the numbers are if they stand for times or durations, such as `datetime64[ns]`.
    #[getter]
    fn time(&self) -> Option<&str> {
        self.0.form.time.as_deref()
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.0.shape)
    }

    /// The names of the axes, if the file has them.
    #[getter]
    fn dimensions(&self) -> Vec<String> {
        self.0.dimensions.clone()
    }

    #[getter]
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        dictionary(py, &self.0.attributes)
    }

    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let key = match key.cast::<PyTuple>() {
            Ok(tuple) => tuple.clone(),
            Err(_) => PyTuple::new(py, [key])?,
        };
        self.read(py, Some(&key), None, Library::PyTorch, None, None)
    }

    /// Read a part of the array, or all of it. Text comes as a list, or as lists in lists.
    ///
    /// Args:
    ///     section: numbers and slices for the axes.
    ///     out: a tensor of any library for the result, in the memory of the CPU.
    ///     library: torch, jax or numpy, or None for an array that any of them takes over.
    ///     device: where tensors of PyTorch go, such as "cuda", if it is not the memory of the CPU.
    ///     threads: at most so many.
    #[pyo3(signature = (section=None, *, out=None, library=Library::PyTorch, device=None, threads=None))]
    fn read<'py>(
        &self,
        py: Python<'py>,
        section: Option<&Bound<'_, PyTuple>>,
        out: Option<&Bound<'_, PyAny>>,
        library: Library,
        device: Option<Bound<'py, PyAny>>,
        threads: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let goal = Goal::new(library, device)?;
        let array = &self.0;
        let Kind::Number(dtype) = array.form.kind else {
            if matches!(self.dtype(), "record" | "bytes") {
                array.dtype()?;
            }
            if out.is_some() {
                return Err(PyTypeError::new_err("text comes as a list, and not in a tensor"));
            }
            let texts = PyList::new(py, away(py, || array.texts())?)?;
            let texts = super::nested(texts, &array.shape)?.into_any();
            // Lists know numbers and slices, but nothing of several axes.
            return match section.map(|section| section.iter().collect::<Vec<_>>()).as_deref() {
                None => Ok(texts.unbind()),
                Some([key]) if key.is_instance_of::<PyEllipsis>() => Ok(texts.unbind()),
                Some([key]) => Ok(texts.get_item(key)?.unbind()),
                Some(_) => Err(PyIndexError::new_err(
                    "text takes a number or a slice for its first axis only",
                )),
            };
        };
        let (spans, stays) = select::spans(section, &array.shape)?;
        let spans: Vec<_> = spans.into_iter().map(span).collect();
        let axes = spans.iter().zip(stays).filter(|axis| axis.1);
        let shape: Vec<_> = axes.map(|axis| axis.0.count).collect();
        let threads = threads.unwrap_or_else(pool::available);
        if let Some(out) = out {
            let mut view = View::of(out)?;
            select::check_out(&view, dtype, &shape)?;
            let bytes = view.bytes_mut()?;
            away(py, || array.read(&spans, bytes, threads))?;
            return Ok(out.clone().unbind());
        }
        let made = away(py, || {
            let mut made = Array::new(dtype, &shape)?;
            array.read(&spans, made.bytes_mut(), threads)?;
            Ok(made)
        })?;
        Ok(goal.give(py, made)?.unbind())
    }

    fn __len__(&self) -> usize {
        self.0.shape.first().copied().unwrap_or(0)
    }

    fn __bool__(&self) -> bool {
        true
    }

    fn __repr__(&self) -> String {
        format!(
            "Variable({}, {}, {:?})",
            self.0.path().display(),
            self.dtype(),
            self.0.shape
        )
    }
}

fn dictionary<'py>(py: Python<'py>, map: &torchzarr::Map) -> PyResult<Bound<'py, PyDict>> {
    let made = PyDict::new(py);
    for (name, value) in map {
        made.set_item(name, object(py, value)?)?;
    }
    Ok(made)
}

fn object<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match value {
        Value::Null => py.None().into_bound(py),
        Value::Bool(value) => value.into_pyobject(py)?.to_owned().into_any(),
        Value::Number(number) => match (number.as_i64(), number.as_u64()) {
            (Some(number), _) => number.into_pyobject(py)?.into_any(),
            (_, Some(number)) => number.into_pyobject(py)?.into_any(),
            _ => number.as_f64().into_pyobject(py)?,
        },
        Value::String(text) => text.into_pyobject(py)?.into_any(),
        Value::Array(values) => {
            let values: PyResult<Vec<_>> = values.iter().map(|value| object(py, value)).collect();
            PyList::new(py, values?)?.into_any()
        }
        Value::Object(map) => dictionary(py, map)?.into_any(),
    })
}
