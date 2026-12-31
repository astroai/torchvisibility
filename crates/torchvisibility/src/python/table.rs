//! `Table` and `Column`: any table of casacore.

use std::collections::HashMap;
use std::sync::Arc;

use bolide_base::lock::Lock;
use bolide_base::python::{Goal, Library, View};
use bolide_base::{Array, DType, Error, pool};
use casatable::{
    Cells, Column, DataType, Far, Folder, NewColumn, NewTable, Record, Rows, Section, Table, Value, Values,
};
use pyo3::exceptions::{PyIndexError, PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyComplex, PyDict, PyEllipsis, PyFloat, PyInt, PyList, PySlice, PyTuple};

use super::dysco::PyDysco;
use super::far::{Name, Source, away, name};
use super::select;
use super::values::{Given, numbers};
use crate::convert::Number;

/// How a table was opened.
#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Read,
    /// To write into it as well.
    Change,
}

impl Mode {
    pub fn named(name: &str) -> PyResult<Mode> {
        match name {
            "r" => Ok(Mode::Read),
            "r+" => Ok(Mode::Change),
            _ => Err(PyValueError::new_err(format!(
                "mode is \"r\" or \"r+\", and not {name:?}"
            ))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Read => "r",
            Mode::Change => "r+",
        }
    }

    /// Whether somebody wants to change it.
    pub fn check(self) -> bolide_base::Result<()> {
        match self {
            Mode::Read => Err(Error::Argument(
                "it is open to read. Open it with mode=\"r+\" to change it".into(),
            )),
            Mode::Change => Ok(()),
        }
    }
}

/// A table of casacore, such as a Measurement Set, one of its subtables, a calibration table or an image of CASA.
#[pyclass(frozen, name = "Table", module = "torchvisibility")]
pub struct PyTable {
    now: Arc<Now>,
    mode: Mode,
}

/// The table as it is after the last change of its rows and columns, for itself and for its columns.
struct Now {
    first: Table,
    /// This one counts when there is one.
    newer: Lock<Option<Table>>,
}

impl Now {
    fn get(&self) -> Table {
        self.newer.lock().clone().unwrap_or_else(|| self.first.clone())
    }

    fn set(&self, table: Table) {
        *self.newer.lock() = Some(table);
    }
}

impl PyTable {
    fn table(&self) -> Table {
        self.now.get()
    }

    fn of(table: Table, mode: Mode) -> PyTable {
        PyTable {
            now: Arc::new(Now {
                first: table,
                newer: Lock::default(),
            }),
            mode,
        }
    }
}

#[pymethods]
impl PyTable {
    #[new]
    #[pyo3(signature = (path, mode="r"))]
    fn new(path: &Bound<'_, PyAny>, mode: &str) -> PyResult<PyTable> {
        let (source, mode) = (Source::of(path)?, Mode::named(mode)?);
        let table = away(path.py(), || match source {
            Source::Disk(path) => Table::open(path),
            Source::Far(store, name) => {
                let folder = Far::new(store, name);
                folder.prepare(&[""]);
                Table::open_in(Arc::new(folder))
            }
        });
        Ok(PyTable::of(table?, mode))
    }

    /// Write a new table.
    ///
    /// Args:
    ///     path: where it will be.
    ///     columns: a tensor with the rows as its first axis for each name, or a list with a string, a tensor, a list of
    ///         strings or None for each row.
    ///     keywords: numbers, strings, lists and dictionaries by their names.
    ///     column_keywords: the same for the columns that have some.
    ///     kind: what the table is, such as "Calibration".
    ///     overwrite: whether it takes the place of a table that is there.
    #[staticmethod]
    #[pyo3(signature = (path, columns, *, keywords=None, column_keywords=None, kind="", overwrite=false))]
    fn create(
        py: Python<'_>,
        path: std::path::PathBuf,
        columns: &Bound<'_, PyDict>,
        keywords: Option<&Bound<'_, PyDict>>,
        column_keywords: Option<&Bound<'_, PyDict>>,
        kind: &str,
        overwrite: bool,
    ) -> PyResult<PyTable> {
        let mut rows = None;
        let mut new = NewTable {
            kind: kind.to_owned(),
            keywords: keywords.map(record).transpose()?.unwrap_or_default(),
            ..NewTable::default()
        };
        let mut large = Vec::new();
        for (name, values) in columns {
            let name: String = name.extract()?;
            let (cells, count, values) = cells(&values)?;
            if *rows.get_or_insert(count) != count {
                let text = format!(
                    "{name} has {count} rows, and the columns before have {}",
                    rows.unwrap_or(0)
                );
                return Err(PyValueError::new_err(text));
            }
            let mut column = NewColumn::new(&name, cells);
            let about = column_keywords.map(|all| all.get_item(&name)).transpose()?.flatten();
            if let Some(about) = about {
                column.keywords = record(about.cast()?)?;
            }
            large.extend(values.map(|values| (name, values)));
            new.columns.push(column);
        }
        for name in column_keywords.into_iter().flat_map(|all| all.keys()) {
            if !columns.contains(&name)? {
                return Err(PyValueError::new_err(format!(
                    "there are keywords for {name}, which is no column"
                )));
            }
        }
        new.rows = rows.unwrap_or(0);
        let table = away(py, || {
            let draft = new.create(&path, overwrite)?;
            let table = draft.table()?;
            for (name, values) in &large {
                let all = Rows::Range(0..new.rows);
                table.column(name)?.write(
                    &all,
                    &Section::all(&values.shape()[1..]),
                    values.bytes()?,
                    pool::available(),
                )?;
            }
            draft.publish()?;
            Table::open(&path)
        })?;
        Ok(PyTable::of(table, Mode::Change))
    }

    #[getter]
    fn path(&self) -> Name {
        name(self.table().path())
    }

    /// "r" to read, or "r+" to change it as well.
    #[getter]
    fn mode(&self) -> &'static str {
        self.mode.name()
    }

    /// The names of the columns.
    #[getter]
    fn columns(&self) -> Vec<String> {
        self.table().columns().map(|column| column.name.clone()).collect()
    }

    /// The names of the subtables, such as `ANTENNA`.
    #[getter]
    fn subtables(&self) -> Vec<String> {
        self.table().subtables().map(str::to_owned).collect()
    }

    #[getter]
    fn keywords<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        dictionary(py, self.table().keywords())
    }

    fn subtable(&self, py: Python<'_>, name: &str) -> PyResult<PyTable> {
        let table = self.table();
        Ok(PyTable::of(away(py, || table.subtable(name))?, self.mode))
    }

    /// Add a column. Nobody else sees it before all of its values are there.
    ///
    /// Args:
    ///     name: such as "CORRECTED_DATA".
    ///     values: a tensor with the rows as its first axis, or a list of strings. Without any, all numbers are zero.
    ///     like: the name of a column that has the same shapes, type, unit and other keywords.
    ///     comment: what it is.
    ///     keywords: numbers, strings, lists and dictionaries by their names.
    ///     replace: whether it takes the place of a column that is there.
    ///     compress: a `Dysco` to round visibilities or weights to a few bits.
    ///     threads: at most so many.
    #[pyo3(signature = (name, values=None, *, like=None, comment=None, keywords=None, replace=false, compress=None,
                        threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn add_column(
        &self,
        py: Python<'_>,
        name: &str,
        values: Option<&Bound<'_, PyAny>>,
        like: Option<&str>,
        comment: Option<&str>,
        keywords: Option<&Bound<'_, PyDict>>,
        replace: bool,
        compress: Option<PyRef<'_, PyDysco>>,
        threads: Option<usize>,
    ) -> PyResult<PyColumn> {
        self.mode.check()?;
        let (table, threads) = (self.table(), threads.unwrap_or_else(pool::available));
        let like = like.map(|like| table.column(like)).transpose()?;
        let mut column = NewColumn::new(name, Cells::Strings(Vec::new()));
        if let Some(like) = &like {
            let about = like.description();
            (column.comment, column.keywords) = (about.comment.clone(), about.keywords.clone());
        }
        column.comment = comment.map_or(column.comment, str::to_owned);
        column.keywords = keywords.map_or(Ok(column.keywords), record)?;
        let dtype = like.as_ref().map(Column::dtype).transpose()?;
        let given = match (values, &like) {
            (Some(values), _) => {
                let (cells, count, given) = self::cells(values)?;
                if count != table.rows() {
                    let text = format!("{name} has {count} rows, and the table {}", table.rows());
                    return Err(PyValueError::new_err(text));
                }
                column.cells = cells;
                given
            }
            (None, None) => {
                return Err(PyTypeError::new_err(
                    "a new column needs values, or another one that it is like",
                ));
            }
            (None, Some(like)) => {
                column.cells = away(py, || zeros(like))?;
                None
            }
        };
        let dtype = match (&compress, &given) {
            (Some(_), Some(given)) => Some(PyDysco::dtype(dtype.unwrap_or(given.dtype()))),
            _ => dtype,
        };
        let given = match (given, dtype) {
            (Some(given), Some(dtype)) => {
                let shape = given.shape().to_vec();
                Some(given.with(dtype, &shape, threads)?)
            }
            (given, _) => given,
        };
        match &mut column.cells {
            Cells::Tiles { dtype: here, .. } | Cells::Same { dtype: here, .. } if given.is_some() => {
                let dtype = given.as_ref().map(Given::dtype).expect("it is there");
                *here = data_type(dtype)?;
            }
            _ => (),
        }
        if let Some(dysco) = &compress {
            column.cells = dysco.cells(column.cells, &table)?;
        }
        let table = away(py, || {
            let values = given.as_ref().map(Given::bytes).transpose()?.unwrap_or_default();
            if let Cells::Same { values: own, .. } = &mut column.cells
                && !values.is_empty()
            {
                *own = values.to_vec();
                return table.with_column(&column, &[], replace, threads);
            }
            table.with_column(&column, values, replace, threads)
        })?;
        self.now.set(table);
        self.__getitem__(name)
    }

    /// Add rows at the end. Their numbers are zero, and their strings empty. Columns of IncrementalStMan have the value of
    /// the row before.
    ///
    /// Args:
    ///     count: how many.
    ///     like: the row whose arrays have the shapes that those of the new rows get. The last one, if nobody says.
    ///     shapes: other shapes for some columns, by their names.
    ///
    /// Returns:
    ///     A slice with the new rows, such as for `table["DATA"][rows] = values`.
    #[pyo3(signature = (count, *, like=None, shapes=None))]
    fn add_rows<'py>(
        &self,
        py: Python<'py>,
        count: u64,
        like: Option<i64>,
        shapes: Option<HashMap<String, Vec<usize>>>,
    ) -> PyResult<Bound<'py, PySlice>> {
        self.mode.check()?;
        let table = self.table();
        let before = table.rows();
        let row = |like: i64| match u64::try_from(like) {
            Ok(like) => Ok(like),
            Err(_) => before.checked_sub(like.unsigned_abs()).ok_or_else(|| {
                PyIndexError::new_err(format!("there is no row {like}, because the table has {before} rows"))
            }),
        };
        let like = like.map(row).transpose()?;
        let shapes: Vec<_> = shapes.into_iter().flatten().collect();
        let table = away(py, || table.with_rows(count, like, &shapes))?;
        // Another program can have added some as well.
        let after = table.rows() as isize;
        self.now.set(table);
        Ok(PySlice::new(py, after - count as isize, after, 1))
    }

    fn __getitem__(&self, name: &str) -> PyResult<PyColumn> {
        let table = self.table();
        if !table.has_column(name) {
            let text = format!("{} has no column {name}", table.path().display());
            return Err(PyKeyError::new_err(text));
        }
        Ok(PyColumn {
            table: self.now.clone(),
            name: name.to_owned(),
            mode: self.mode,
        })
    }

    fn __contains__(&self, name: &str) -> bool {
        self.table().has_column(name)
    }

    fn __len__(&self) -> usize {
        self.table().rows() as usize
    }

    // An empty table is still a table.
    fn __bool__(&self) -> bool {
        true
    }

    fn __repr__(&self) -> String {
        let table = self.table();
        let (path, rows) = (table.path().display(), table.rows());
        format!("Table({path}, {rows} rows, {} columns)", table.columns().count())
    }
}

/// A column of a table. `column[rows, ...]` reads from it, as from a tensor. It has the new rows of its table as well.
#[pyclass(frozen, name = "Column", module = "torchvisibility")]
pub struct PyColumn {
    table: Arc<Now>,
    name: String,
    mode: Mode,
}

#[pymethods]
impl PyColumn {
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    #[getter]
    fn comment(&self) -> PyResult<String> {
        Ok(self.column()?.description().comment.clone())
    }

    /// The type of the numbers, `string`, or `record`, which cannot be read.
    #[getter]
    fn dtype(&self) -> PyResult<&'static str> {
        Ok(match self.column()?.description().dtype {
            DataType::String => "string",
            dtype => dtype.dtype().map_or("record", DType::name),
        })
    }

    #[getter]
    fn is_array(&self) -> PyResult<bool> {
        Ok(self.column()?.description().is_array)
    }

    #[getter]
    fn keywords<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        dictionary(py, &self.column()?.description().keywords)
    }

    /// How casacore has written the column, such as `TiledShapeStMan`.
    #[getter]
    fn manager(&self) -> PyResult<Option<String>> {
        Ok(self.column()?.manager().map(str::to_owned))
    }

    /// The shape of the cell in a row, or None if nobody wrote it.
    fn shape<'py>(&self, py: Python<'py>, row: u64) -> PyResult<Option<Bound<'py, PyTuple>>> {
        let shape = away(py, || self.column()?.shape(row))?;
        shape.map(|shape| PyTuple::new(py, shape)).transpose()
    }

    fn __len__(&self) -> usize {
        self.table.get().rows() as usize
    }

    fn __bool__(&self) -> bool {
        true
    }

    fn __setitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>, values: &Bound<'_, PyAny>) -> PyResult<()> {
        let (rows, section) = split(key)?;
        self.write(py, values, rows.as_ref(), Some(&section), None)
    }

    /// Write numbers into some rows, or into all of them. The cells have to be there already.
    ///
    /// Args:
    ///     values: a tensor of any library on any device, or a number for all places.
    ///     rows: a number, a slice, or a list or tensor of numbers or booleans.
    ///     section: which part of every cell, as a tuple of numbers and slices.
    ///     threads: at most so many.
    #[pyo3(signature = (values, rows=None, section=None, *, threads=None))]
    fn write(
        &self,
        py: Python<'_>,
        values: &Bound<'_, PyAny>,
        rows: Option<&Bound<'_, PyAny>>,
        section: Option<&Bound<'_, PyTuple>>,
        threads: Option<usize>,
    ) -> PyResult<()> {
        self.mode.check()?;
        let column = self.column()?;
        let (rows, is_single) = select::rows(rows, column.table().rows())?;
        let (dtype, threads) = (column.dtype()?, threads.unwrap_or_else(pool::available));
        let cell = away(py, || cell_shape(&column, &rows))?;
        let (spans, stays) = select::spans(section, &cell)?;
        let section = Section::new(&cell, spans)?;
        let axes = section.counts().into_iter().zip(stays).filter(|axis| axis.1);
        let shape: Vec<_> = (!is_single)
            .then_some(rows.len())
            .into_iter()
            .chain(axes.map(|axis| axis.0))
            .collect();
        let given = Given::of(values)?.with(dtype, &shape, threads)?;
        away(py, || column.write(&rows, &section, given.bytes()?, threads))
    }

    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let (rows, section) = split(key)?;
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
        let goal = Goal::new(library, device)?;
        let column = self.column()?;
        let (rows, is_single) = select::rows(rows, column.table().rows())?;
        if column.description().dtype == DataType::String {
            let is_whole =
                |section: &Bound<'_, PyTuple>| section.iter().all(|item| item.is_instance_of::<PyEllipsis>());
            if out.is_some() || !section.is_none_or(is_whole) {
                let text = "text comes as a list. It takes rows, but no parts of cells, and no tensor for the result";
                return Err(PyTypeError::new_err(text));
            }
            return read_text(py, &column, &rows, is_single);
        }
        let cell = away(py, || cell_shape(&column, &rows))?;
        let (spans, stays) = select::spans(section, &cell)?;
        let section = Section::new(&cell, spans)?;
        let counts = section.counts();
        let axes = counts.into_iter().zip(stays).filter(|axis| axis.1).map(|axis| axis.0);
        let shape: Vec<_> = (!is_single).then_some(rows.len()).into_iter().chain(axes).collect();
        let (dtype, threads) = (column.dtype()?, threads.unwrap_or_else(pool::available));
        if out.is_none() {
            goal.check(py, dtype)?;
        }
        if let Some(out) = out {
            let mut view = View::of(out)?;
            select::check_out(&view, dtype, &shape)?;
            let bytes = view.bytes_mut()?;
            away(py, || column.read(&rows, &section, bytes, threads))?;
            return Ok(out.clone().unbind());
        }
        let array = away(py, || {
            let mut array = Array::new(dtype, &shape)?;
            column.read(&rows, &section, array.bytes_mut(), threads)?;
            Ok::<_, Error>(array)
        })?;
        Ok(goal.give(py, array)?.unbind())
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(format!(
            "Column({}, {}, {} rows)",
            self.name,
            self.dtype()?,
            self.__len__()
        ))
    }
}

impl PyColumn {
    fn column(&self) -> bolide_base::Result<Column> {
        self.table.get().column(&self.name)
    }
}

/// The shape of the cells in these rows, which is the one of the first. Reading checks the others. When there is no row, it
/// is what one would expect from the column.
fn cell_shape(column: &Column, rows: &Rows) -> bolide_base::Result<Vec<usize>> {
    let row = if rows.is_empty() { 0 } else { rows.get(0) };
    let shape = if row < column.table().rows() {
        column.shape(row)?
    } else {
        None
    };
    let description = column.description();
    if let (None, true) = (&shape, rows.is_empty()) {
        let unknown = || vec![0; description.ndim.unwrap_or(0)];
        return Ok(description.shape.clone().unwrap_or_else(unknown));
    }
    shape.ok_or_else(|| {
        let (path, name) = (column.table().path().display(), &description.name);
        Error::Argument(format!(
            "{path}, column {name}: nobody has written the cell in row {row}"
        ))
    })
}

/// A string for each row, or a list of them if the cells are arrays. PyTorch and JAX have no tensors of strings.
fn read_text(py: Python<'_>, column: &Column, rows: &Rows, is_single: bool) -> PyResult<Py<PyAny>> {
    let cells = away(py, || column.strings(rows))?;
    let cells = if column.description().is_array {
        cells.into_pyobject(py)?
    } else {
        cells.concat().into_pyobject(py)?
    };
    Ok(if is_single { cells.get_item(0)? } else { cells }.unbind())
}

/// The rows, and the rest of what somebody writes between brackets.
fn split<'py>(key: &Bound<'py, PyAny>) -> PyResult<(Option<Bound<'py, PyAny>>, Bound<'py, PyTuple>)> {
    let key = match key.cast::<PyTuple>() {
        Ok(tuple) => tuple.clone(),
        Err(_) => PyTuple::new(key.py(), [key])?,
    };
    Ok(match key.iter().next() {
        // Three dots in front stand for the rows as well.
        Some(first) if !first.is_instance_of::<PyEllipsis>() => (Some(first), key.get_slice(1, key.len())),
        _ => (None, key),
    })
}

fn data_type(dtype: DType) -> PyResult<DataType> {
    DataType::of(dtype).ok_or_else(|| {
        let text = format!("tables of casacore have no numbers of the type {}", dtype.name());
        PyTypeError::new_err(text)
    })
}

/// Zeros in the shapes and the type that another column has.
fn zeros(like: &Column) -> bolide_base::Result<Cells> {
    let about = like.description();
    let dtype = about.dtype;
    if !about.is_array {
        return Ok(Cells::Same {
            dtype,
            shape: Vec::new(),
            values: Vec::new(),
        });
    }
    let shapes = like.shapes()?;
    let mut lengths = shapes.iter().filter_map(|(_, shape)| Some(shape.as_ref()?.len()));
    let ndim = lengths.next().or(about.ndim).unwrap_or(1);
    if lengths.any(|other| other != ndim) {
        let text = format!("the cells of {} have different numbers of axes", about.name);
        return Err(Error::Unsupported(text));
    }
    Ok(Cells::Tiles { dtype, ndim, shapes })
}

/// What the cells of a column are for these values, the number of rows, and the values if they are to be written later.
fn cells(values: &Bound<'_, PyAny>) -> PyResult<(Cells, u64, Option<Given>)> {
    if let Ok(list) = values.cast::<PyList>() {
        let rows = list.len() as u64;
        if let Ok(strings) = list.extract::<Vec<String>>() {
            return Ok((Cells::Strings(strings), rows, None));
        }
        let is_text = |item: Bound<'_, PyAny>| item.is_none() || item.extract::<Vec<String>>().is_ok();
        if !list.is_empty() && list.iter().all(is_text) {
            let texts = list.iter().map(|item| match item.is_none() {
                true => Ok(None),
                false => item
                    .extract::<Vec<String>>()
                    .map(|texts| Some((vec![texts.len()], texts))),
            });
            let values = texts.collect::<PyResult<Vec<_>>>()?;
            return Ok((Cells::Texts { ndim: Some(1), values }, rows, None));
        }
        let is_number = |item: Bound<'_, PyAny>| item.is_instance_of::<PyInt>() || item.is_instance_of::<PyFloat>();
        if !list.iter().all(is_number) {
            let (mut all, mut dtype, mut ndim) = (Vec::new(), None, None);
            for item in list {
                if item.is_none() {
                    all.push(None);
                    continue;
                }
                let item = Given::of(&item)?;
                let shape = item.shape().to_vec();
                if *dtype.get_or_insert(item.dtype()) != item.dtype() || *ndim.get_or_insert(shape.len()) != shape.len()
                {
                    let text = "all cells of a column have the same type and the same number of axes";
                    return Err(PyTypeError::new_err(text));
                }
                all.push(Some((shape, item.bytes()?.to_vec())));
            }
            let dtype = data_type(dtype.unwrap_or(DType::Float64))?;
            return Ok((
                Cells::Any {
                    dtype,
                    ndim,
                    values: all,
                },
                rows,
                None,
            ));
        }
        let numbers = Given::Ours(numbers(list)?);
        return cells_of(numbers);
    }
    cells_of(Given::of(values)?)
}

fn cells_of(given: Given) -> PyResult<(Cells, u64, Option<Given>)> {
    let dtype = data_type(given.dtype())?;
    let Some((&rows, cell)) = given.shape().split_first() else {
        return Err(PyValueError::new_err("the first axis of a column are its rows"));
    };
    let rows = rows as u64;
    let cells = if cell.is_empty() {
        Cells::Same {
            dtype,
            shape: Vec::new(),
            values: Vec::new(),
        }
    } else {
        Cells::Tiles {
            dtype,
            ndim: cell.len(),
            shapes: vec![(rows, Some(cell.to_vec()))],
        }
    };
    Ok((cells, rows, Some(given)))
}

/// Keywords from a dictionary.
fn record(dictionary: &Bound<'_, PyDict>) -> PyResult<Record> {
    let mut record = Record::default();
    for (name, value) in dictionary {
        let name: String = name.extract()?;
        record.set(&name, value_of(&value)?);
    }
    Ok(record)
}

fn value_of(object: &Bound<'_, PyAny>) -> PyResult<Value> {
    let scalar = |dtype, values| Ok(Value::Scalar(dtype, values));
    if let Ok(text) = object.extract::<String>() {
        return Ok(Value::text(text));
    }
    if object.is_instance_of::<PyBool>() {
        return scalar(DataType::Bool, Values::Bool(vec![object.extract()?]));
    }
    if object.is_instance_of::<PyInt>() {
        let number: i64 = object.extract()?;
        let dtype = if i32::try_from(number).is_ok() {
            DataType::Int
        } else {
            DataType::Int64
        };
        return scalar(dtype, Values::Int(vec![number]));
    }
    if object.is_instance_of::<PyFloat>() {
        return scalar(DataType::Double, Values::Float(vec![object.extract()?]));
    }
    if let Ok(dictionary) = object.cast::<PyDict>() {
        return Ok(Value::Record(record(dictionary)?));
    }
    if let Ok(texts) = object.extract::<Vec<String>>() {
        return Ok(Value::texts(texts));
    }
    let array = match object.cast::<PyList>() {
        Ok(list) => numbers(list)?,
        Err(_) => Given::of(object)?.into_array()?,
    };
    let (dtype, shape) = (data_type(array.dtype())?, array.shape().to_vec());
    let pairs = |numbers: Vec<f64>| numbers.as_chunks().0.iter().map(|&[re, im]| (re, im)).collect();
    let values = match array.dtype() {
        DType::Bool => Values::Bool(array.bytes().iter().map(|&byte| byte != 0).collect()),
        DType::Float32 | DType::Float64 => Values::Float(f64::all(&array).unwrap_or_default()),
        DType::Complex128 => Values::Complex(pairs(floats(array.bytes(), f64::from_ne_bytes))),
        DType::Complex64 => Values::Complex(pairs(floats(array.bytes(), |bytes| f32::from_ne_bytes(bytes).into()))),
        _ => Values::Int(i64::all(&array).unwrap_or_default()),
    };
    Ok(match shape[..] {
        [] => Value::Scalar(dtype, values),
        _ => Value::Array { dtype, shape, values },
    })
}

fn floats<const N: usize>(bytes: &[u8], float: impl Fn([u8; N]) -> f64) -> Vec<f64> {
    bytes.as_chunks::<N>().0.iter().map(|&bytes| float(bytes)).collect()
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
