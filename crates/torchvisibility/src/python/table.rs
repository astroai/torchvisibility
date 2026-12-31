//! `Table` and `Column`: any table of casacore.

use std::sync::Arc;

use bolide_base::python::{Library, View};
use bolide_base::{Array, DType, Error, pool};
use casatable::{Column, DataType, Far, Folder, Record, Rows, Section, Table, Value, Values};
use pyo3::exceptions::{PyKeyError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyDict, PyEllipsis, PyList, PyTuple};

use super::far::{Name, Source, away, name};
use super::goal::Goal;
use super::select;

/// A table of casacore, such as a Measurement Set, one of its subtables, a calibration table or an image of CASA.
#[pyclass(frozen, name = "Table", module = "torchvisibility")]
pub struct PyTable(Table);

#[pymethods]
impl PyTable {
    #[new]
    fn new(path: &Bound<'_, PyAny>) -> PyResult<PyTable> {
        let source = Source::of(path)?;
        let table = away(path.py(), || match source {
            Source::Disk(path) => Table::open(path),
            Source::Far(store, name) => {
                let folder = Far::new(store, name);
                folder.prepare(&[""]);
                Table::open_in(Arc::new(folder))
            }
        });
        Ok(PyTable(table?))
    }

    #[getter]
    fn path(&self) -> Name {
        name(self.0.path())
    }

    /// The names of the columns.
    #[getter]
    fn columns(&self) -> Vec<&str> {
        self.0.columns().map(|column| column.name.as_str()).collect()
    }

    /// The names of the subtables, such as `ANTENNA`.
    #[getter]
    fn subtables(&self) -> Vec<&str> {
        self.0.subtables().collect()
    }

    #[getter]
    fn keywords<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        dictionary(py, self.0.keywords())
    }

    fn subtable(&self, py: Python<'_>, name: &str) -> PyResult<PyTable> {
        Ok(PyTable(away(py, || self.0.subtable(name))?))
    }

    fn __getitem__(&self, name: &str) -> PyResult<PyColumn> {
        if !self.0.has_column(name) {
            let text = format!("{} has no column {name}", self.0.path().display());
            return Err(PyKeyError::new_err(text));
        }
        Ok(PyColumn {
            column: self.0.column(name)?,
            rows: self.0.rows(),
        })
    }

    fn __contains__(&self, name: &str) -> bool {
        self.0.has_column(name)
    }

    fn __len__(&self) -> usize {
        self.0.rows() as usize
    }

    // An empty table is still a table.
    fn __bool__(&self) -> bool {
        true
    }

    fn __repr__(&self) -> String {
        let (path, rows) = (self.0.path().display(), self.0.rows());
        format!("Table({path}, {rows} rows, {} columns)", self.0.columns().count())
    }
}

/// A column of a table. `column[rows, ...]` reads from it, as from a tensor.
#[pyclass(frozen, name = "Column", module = "torchvisibility")]
pub struct PyColumn {
    column: Column,
    rows: u64,
}

#[pymethods]
impl PyColumn {
    #[getter]
    fn name(&self) -> &str {
        &self.column.description().name
    }

    #[getter]
    fn comment(&self) -> &str {
        &self.column.description().comment
    }

    /// The type of the numbers, `string`, or `record`, which cannot be read.
    #[getter]
    fn dtype(&self) -> &'static str {
        match self.column.description().dtype {
            DataType::String => "string",
            dtype => dtype.dtype().map_or("record", DType::name),
        }
    }

    #[getter]
    fn is_array(&self) -> bool {
        self.column.description().is_array
    }

    #[getter]
    fn keywords<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        dictionary(py, &self.column.description().keywords)
    }

    /// How casacore has written the column, such as `TiledShapeStMan`.
    #[getter]
    fn manager(&self) -> Option<&str> {
        self.column.manager()
    }

    /// The shape of the cell in a row, or None if nobody wrote it.
    fn shape<'py>(&self, py: Python<'py>, row: u64) -> PyResult<Option<Bound<'py, PyTuple>>> {
        let shape = away(py, || self.column.shape(row))?;
        shape.map(|shape| PyTuple::new(py, shape)).transpose()
    }

    fn __len__(&self) -> usize {
        self.rows as usize
    }

    fn __bool__(&self) -> bool {
        true
    }

    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let key = match key.cast::<PyTuple>() {
            Ok(tuple) => tuple.clone(),
            Err(_) => PyTuple::new(py, [key])?,
        };
        let (rows, section) = match key.iter().next() {
            // Three dots in front stand for the rows as well.
            Some(first) if !first.is_instance_of::<PyEllipsis>() => (Some(first), key.get_slice(1, key.len())),
            _ => (None, key),
        };
        self.read(py, rows.as_ref(), Some(&section), None, Library::PyTorch, None, None)
    }

    /// Read some rows, or all of them.
    ///
    /// Args:
    ///     rows: a number, a slice, or a list or tensor of numbers or booleans.
    ///     section: which part of every cell, as a tuple of numbers and slices.
    ///     out: a tensor of any library for the result, in the memory of the CPU.
    ///     library: torch, jax or numpy, or None for an array that any of them takes over.
    ///     device: where tensors of PyTorch go, such as "cuda", if it is not the memory of the CPU.
    ///     threads: at most so many.
    #[pyo3(signature = (rows=None, section=None, *, out=None, library=Library::PyTorch, device=None, threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn read<'py>(
        &self,
        py: Python<'py>,
        rows: Option<&Bound<'_, PyAny>>,
        section: Option<&Bound<'_, PyTuple>>,
        out: Option<&Bound<'_, PyAny>>,
        library: Library,
        device: Option<Bound<'py, PyAny>>,
        threads: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let goal = Goal::new(py, library, device)?;
        let (rows, is_single) = select::rows(rows, self.rows)?;
        if self.is_text() {
            let is_whole =
                |section: &Bound<'_, PyTuple>| section.iter().all(|item| item.is_instance_of::<PyEllipsis>());
            if out.is_some() || !section.is_none_or(is_whole) {
                let text = "text comes as a list. It takes rows, but no parts of cells, and no tensor for the result";
                return Err(PyTypeError::new_err(text));
            }
            return self.read_text(py, &rows, is_single);
        }
        let cell = away(py, || self.cell_shape(&rows))?;
        let (spans, stays) = select::spans(section, &cell)?;
        let section = Section::new(&cell, spans)?;
        let counts = section.counts();
        let axes = counts.into_iter().zip(stays).filter(|axis| axis.1).map(|axis| axis.0);
        let shape: Vec<_> = (!is_single).then_some(rows.len()).into_iter().chain(axes).collect();
        let (dtype, threads) = (self.column.dtype()?, threads.unwrap_or_else(pool::available));
        if let Some(out) = out {
            let mut view = View::of(out)?;
            select::check_out(&view, dtype, &shape)?;
            let bytes = view.bytes_mut()?;
            away(py, || self.column.read(&rows, &section, bytes, threads))?;
            return Ok(out.clone().unbind());
        }
        let array = away(py, || {
            let mut array = Array::new(dtype, &shape)?;
            self.column.read(&rows, &section, array.bytes_mut(), threads)?;
            Ok::<_, Error>(array)
        })?;
        Ok(goal.give(array)?.unbind())
    }

    fn __repr__(&self) -> String {
        format!("Column({}, {}, {} rows)", self.name(), self.dtype(), self.rows)
    }
}

impl PyColumn {
    fn is_text(&self) -> bool {
        self.column.description().dtype == DataType::String
    }

    /// The shape of the cells in these rows, which is the one of the first. Reading checks the others. When there is no
    /// row, it is what one would expect from the column.
    fn cell_shape(&self, rows: &Rows) -> bolide_base::Result<Vec<usize>> {
        let row = if rows.is_empty() { 0 } else { rows.get(0) };
        let shape = if row < self.rows { self.column.shape(row)? } else { None };
        let description = self.column.description();
        if let (None, true) = (&shape, rows.is_empty()) {
            let unknown = || vec![0; description.ndim.unwrap_or(0)];
            return Ok(description.shape.clone().unwrap_or_else(unknown));
        }
        shape.ok_or_else(|| {
            let (path, name) = (self.column.table().path().display(), self.name());
            Error::Argument(format!(
                "{path}, column {name}: nobody has written the cell in row {row}"
            ))
        })
    }

    /// A string for each row, or a list of them if the cells are arrays. PyTorch and JAX have no tensors of strings.
    fn read_text(&self, py: Python<'_>, rows: &Rows, is_single: bool) -> PyResult<Py<PyAny>> {
        let cells = away(py, || self.column.strings(rows))?;
        let cells = if self.is_array() {
            cells.into_pyobject(py)?
        } else {
            cells.concat().into_pyobject(py)?
        };
        Ok(if is_single { cells.get_item(0)? } else { cells }.unbind())
    }
}

fn dictionary<'py>(py: Python<'py>, record: &Record) -> PyResult<Bound<'py, PyDict>> {
    let made = PyDict::new(py);
    for (name, value) in &record.fields {
        made.set_item(name, object(py, value)?)?;
    }
    Ok(made)
}

/// Arrays become lists in lists, because keywords are small.
fn object<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match value {
        Value::Scalar(_, values) => list(py, values)?.get_item(0)?,
        Value::Array { shape, values, .. } => super::nested(list(py, values)?, shape)?.into_any(),
        Value::Table(name) => name.into_pyobject(py)?.into_any(),
        Value::Record(record) => dictionary(py, record)?.into_any(),
    })
}

fn list<'py>(py: Python<'py>, values: &Values) -> PyResult<Bound<'py, PyList>> {
    match values {
        Values::Bool(values) => PyList::new(py, values),
        Values::Int(values) => PyList::new(py, values),
        Values::Float(values) => PyList::new(py, values),
        Values::Complex(values) => PyList::new(py, values.iter().map(|&(re, im)| PyComplex::from_doubles(py, re, im))),
        Values::String(values) => PyList::new(py, values),
    }
}
