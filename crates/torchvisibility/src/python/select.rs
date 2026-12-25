//! What somebody writes between brackets: numbers, slices, and lists or tensors of numbers.

use std::borrow::Cow;

use bolide_base::python::View;
use bolide_base::{DType, Error};
use casatable::{Rows, Span};
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyEllipsis, PySlice, PyTuple};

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
    if let Ok(number) = object.extract::<i64>() {
        let row = place(number, length)?;
        return Ok((Rows::Range(row..row + 1), true));
    }
    let numbers = numbers(object, length)?;
    let rows: PyResult<Vec<_>> = numbers.iter().map(|&number| place(number, length)).collect();
    Ok((Rows::List(Cow::Owned(rows?)), false))
}

/// The numbers in a list or a tensor. A tensor of booleans says of every row whether it is wanted.
fn numbers(object: &Bound<'_, PyAny>, length: u64) -> PyResult<Vec<i64>> {
    if let Ok(list) = object.extract::<Vec<i64>>() {
        return Ok(list);
    }
    let view = View::of(object)?;
    if view.shape().len() != 1 {
        let text = format!("rows are a list with one axis, and not {}", view.shape().len());
        return Err(PyValueError::new_err(text));
    }
    let mut bytes = vec![0; view.shape()[0] * view.dtype().size()];
    view.copy_to(&mut bytes);
    Ok(match (view.dtype(), view.is_swapped()) {
        (DType::Bool, _) if bytes.len() as u64 == length => {
            let wanted = bytes.iter().zip(0..).filter(|(is_wanted, _)| **is_wanted != 0);
            wanted.map(|(_, row)| row).collect()
        }
        (DType::Bool, _) => {
            let text = format!("there are {length} rows, and a choice for {} of them", bytes.len());
            return Err(PyValueError::new_err(text));
        }
        (DType::Int64, false) => each(&bytes, i64::from_ne_bytes),
        (DType::Int32, false) => each(&bytes, |bytes| i32::from_ne_bytes(bytes).into()),
        (dtype, _) => {
            let text = format!("rows are of the type int64, int32 or bool, and not {}", dtype.name());
            return Err(PyTypeError::new_err(text));
        }
    })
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
            let number = item
                .extract::<i64>()
                .map_err(|_| PyTypeError::new_err("an axis of a cell takes a number or a slice"))?;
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
