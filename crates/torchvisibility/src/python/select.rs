//! What somebody writes between brackets: numbers, slices, and lists or tensors of numbers.

use std::borrow::Cow;

use bolide_base::python::View;
use bolide_base::{DType, Error};
use casatable::{Rows, Span};
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyEllipsis, PyInt, PySlice, PyTuple};

/// The place that a number means on an axis of this length. Negative numbers count from the end.
fn place(number: i64, length: u64) -> PyResult<u64> {
    let counted = if number < 0 {
        length.checked_add_signed(number)
    } else {
        Some(number as u64)
    };
    counted
        .filter(|&place| place < length)
        .ok_or_else(|| PyIndexError::new_err(format!("{number} is outside of an axis with the length {length}")))
}

/// The start, the count and the step of a slice on an axis of this length.
fn span(slice: &Bound<'_, PySlice>, length: u64) -> PyResult<(u64, usize, usize)> {
    let length = isize::try_from(length).map_err(|_| PyValueError::new_err("the axis is too long"))?;
    let indices = slice.indices(length)?;
    let step = usize::try_from(indices.step)
        .map_err(|_| PyValueError::new_err("slices that go backwards are not supported, as in PyTorch"))?;
    Ok((indices.start as u64, indices.slicelength, step))
}

/// Rows, and whether it was a single number, which takes the axis away.
pub fn rows(object: Option<&Bound<'_, PyAny>>, length: u64) -> PyResult<(Rows<'static>, bool)> {
    let Some(object) = object.filter(|object| !object.is_none()) else {
        return Ok((Rows::Range(0..length), false));
    };
    if let Ok(slice) = object.cast::<PySlice>() {
        let (start, count, step) = span(slice, length)?;
        return Ok(if step == 1 {
            (Rows::Range(start..start + count as u64), false)
        } else {
            let rows = (0..count as u64).map(|i| start + i * step as u64);
            (Rows::List(rows.collect()), false)
        });
    }
    if let Some(number) = number(object)? {
        let row = place(number, length)?;
        return Ok((Rows::Range(row..row + 1), true));
    }
    let rows: PyResult<Vec<_>> = numbers(object, length)?
        .into_iter()
        .map(|number| place(number, length))
        .collect();
    Ok((Rows::List(Cow::Owned(rows?)), false))
}

/// A single whole number. A tensor with one number is none if it has an axis, or a result would lose its axis just
/// because a batch is small. PyTorch would take such a tensor for a number.
fn number(object: &Bound<'_, PyAny>) -> PyResult<Option<i64>> {
    // Lists can have many of these.
    if object.is_exact_instance_of::<PyInt>() {
        return Ok(object.extract().ok());
    }
    let axes = object
        .getattr_opt("ndim")?
        .and_then(|axes| axes.extract::<usize>().ok());
    if axes.is_some_and(|axes| axes > 0) {
        return Ok(None);
    }
    let is_bool = || View::of(object).is_ok_and(|view| view.dtype() == DType::Bool);
    if object.is_instance_of::<PyBool>() || axes.is_some() && is_bool() {
        return Err(PyTypeError::new_err("a single boolean is no place on an axis"));
    }
    Ok(object.extract().ok())
}

/// The numbers in a list or a tensor. Booleans say of every row whether it is wanted.
fn numbers(object: &Bound<'_, PyAny>, length: u64) -> PyResult<Vec<i64>> {
    let is_list = object.getattr_opt("ndim")?.is_none();
    if is_list && let Ok(items) = object.extract::<Vec<Bound<'_, PyAny>>>() {
        // For Python, `True` is also the number 1.
        if items.first().is_some_and(|item| item.extract::<bool>().is_ok()) {
            let choices: PyResult<Vec<bool>> = items.iter().map(|item| item.extract()).collect();
            return chosen(choices?.into_iter(), length);
        }
        let numbers = items.iter().map(|item| match number(item)? {
            Some(number) => Ok(number),
            None => Err(PyTypeError::new_err("a list of rows has whole numbers or booleans")),
        });
        return numbers.collect();
    }
    let view = View::of(object)?;
    if view.shape().len() != 1 {
        let text = format!("rows are a list with one axis, and not {}", view.shape().len());
        return Err(PyValueError::new_err(text));
    }
    let size = view.dtype().size();
    let mut bytes = vec![0; view.shape()[0] * size];
    view.copy_to(&mut bytes);
    if view.is_swapped() {
        bytes.chunks_mut(size).for_each(<[u8]>::reverse);
    }
    Ok(match view.dtype() {
        DType::Bool => chosen(bytes.iter().map(|&byte| byte != 0), length)?,
        DType::Int64 => each(&bytes, i64::from_ne_bytes),
        DType::Int32 => each(&bytes, |bytes| i32::from_ne_bytes(bytes).into()),
        DType::Int16 => each(&bytes, |bytes| i16::from_ne_bytes(bytes).into()),
        DType::Int8 => each(&bytes, |bytes| i8::from_ne_bytes(bytes).into()),
        // What is too large for the other type is also too large for any table.
        DType::UInt64 => each(&bytes, |bytes| u64::from_ne_bytes(bytes).try_into().unwrap_or(i64::MAX)),
        DType::UInt32 => each(&bytes, |bytes| u32::from_ne_bytes(bytes).into()),
        DType::UInt16 => each(&bytes, |bytes| u16::from_ne_bytes(bytes).into()),
        DType::UInt8 => bytes.into_iter().map(i64::from).collect(),
        // A tensor of nothing has the type of its library for numbers with a point.
        _ if bytes.is_empty() => Vec::new(),
        dtype => {
            let text = format!("rows are whole numbers or booleans, and not {}", dtype.name());
            return Err(PyTypeError::new_err(text));
        }
    })
}

/// The rows that somebody wants, when there is a choice for each of them.
fn chosen(choices: impl ExactSizeIterator<Item = bool>, length: u64) -> PyResult<Vec<i64>> {
    if choices.len() as u64 != length {
        let text = format!("there are {length} rows, and a choice for {} of them", choices.len());
        return Err(PyValueError::new_err(text));
    }
    let wanted = choices.zip(0..).filter(|(is_wanted, _)| *is_wanted);
    Ok(wanted.map(|(_, row)| row).collect())
}

fn each<const N: usize>(bytes: &[u8], number: impl Fn([u8; N]) -> i64) -> Vec<i64> {
    bytes.as_chunks::<N>().0.iter().map(|&bytes| number(bytes)).collect()
}

/// A part of every axis of a cell, and for each axis whether it stays. Axes that are not named are taken whole.
pub fn spans(section: Option<&Bound<'_, PyTuple>>, shape: &[usize]) -> PyResult<(Vec<Span>, Vec<bool>)> {
    let whole = |&count: &usize| Span {
        start: 0,
        count,
        step: 1,
    };
    let (mut spans, mut stays): (Vec<_>, Vec<_>) = (shape.iter().map(whole).collect(), vec![true; shape.len()]);
    let items: Vec<_> = section.into_iter().flatten().collect();
    let is_rest = |item: &Bound<'_, PyAny>| item.is_instance_of::<PyEllipsis>();
    let named = items.iter().filter(|item| !is_rest(item)).count();
    if named > shape.len() || items.len() > named + 1 {
        let text = format!("a cell has {} axes, and this names {}", shape.len(), items.len());
        return Err(PyIndexError::new_err(text));
    }
    let mut axis = 0;
    for item in &items {
        if is_rest(item) {
            axis += shape.len() - named;
            continue;
        }
        let length = shape[axis] as u64;
        let (start, count, step) = if let Ok(slice) = item.cast::<PySlice>() {
            span(slice, length)?
        } else {
            let number = number(item)?;
            let number = number.ok_or_else(|| {
                PyTypeError::new_err(
                    "only rows can be a list or a tensor. All other \
                axes take a number or a slice",
                )
            })?;
            stays[axis] = false;
            (place(number, length)?, 1, 1)
        };
        spans[axis] = Span {
            start: start as usize,
            count,
            step,
        };
        axis += 1;
    }
    Ok((spans, stays))
}

/// A part of a single axis, and whether the axis stays.
pub fn axis(object: Option<&Bound<'_, PyAny>>, length: usize) -> PyResult<(Span, bool)> {
    let section = object.filter(|object| !object.is_none());
    let section = section.map(|object| PyTuple::new(object.py(), [object])).transpose()?;
    let (spans, stays) = spans(section.as_ref(), &[length])?;
    Ok((spans[0], stays[0]))
}

/// A tensor of the caller for a result of this type and shape.
pub fn check_out(view: &View, dtype: DType, shape: &[usize]) -> PyResult<()> {
    if view.dtype() == dtype && view.shape() == shape && !view.is_swapped() {
        return Ok(());
    }
    Err(Error::Argument(format!(
        "out is a tensor of {} with the shape {:?}, and has to be one of {} with the shape {shape:?}",
        view.dtype().name(),
        view.shape(),
        dtype.name()
    )))?
}
