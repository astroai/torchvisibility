//! What somebody writes between brackets: numbers, slices, and lists or tensors of numbers.

use std::borrow::Cow;

use bolide_base::python::View;
use bolide_base::python::index::{Pick, pick};
use bolide_base::{DType, Error};
use casatable::{Rows, Span};
use pyo3::exceptions::{PyIndexError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyEllipsis, PyTuple};

/// Rows, and whether it was a single number, which takes the axis away.
pub fn rows(object: Option<&Bound<'_, PyAny>>, length: u64) -> PyResult<(Rows<'static>, bool)> {
    let Some(object) = object.filter(|object| !object.is_none()) else {
        return Ok((Rows::Range(0..length), false));
    };
    Ok(match pick(object, length, 0)? {
        Pick::Number(row) => (Rows::Range(row..row + 1), true),
        Pick::Span(span) if span.step == 1 => (Rows::Range(span.start..span.start + span.count as u64), false),
        Pick::Span(span) => (Rows::List(span.places().collect()), false),
        Pick::List(rows) => (Rows::List(Cow::Owned(rows)), false),
    })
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
        // For whoever reads the error, rows are the first axis.
        spans[axis] = match pick(item, shape[axis] as u64, axis + 1)? {
            Pick::Span(span) => Span {
                start: span.start as usize,
                count: span.count,
                step: span.step as usize,
            },
            Pick::Number(place) => {
                stays[axis] = false;
                Span {
                    start: place as usize,
                    count: 1,
                    step: 1,
                }
            }
            Pick::List(_) => {
                return Err(PyTypeError::new_err(
                    "only rows can be a list or a tensor. All other axes take a number or a slice",
                ));
            }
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
