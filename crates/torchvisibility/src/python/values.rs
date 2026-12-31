//! Numbers that somebody gives to have them written: tensors of any library, on any device, and single numbers.

use bolide_base::python::View;
use bolide_base::{Array, DType, Error};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyComplex, PyFloat, PyInt, PyList};

use crate::convert::{Number, convert};

/// Numbers in the type and the shape in which they are written.
pub enum Given {
    /// They are the ones of the caller.
    Theirs(View),
    Ours(Array),
}

impl Given {
    /// Any object with numbers, as they are.
    pub fn of(object: &Bound<'_, PyAny>) -> PyResult<Given> {
        if let Some(array) = single(object)? {
            return Ok(Given::Ours(array));
        }
        if let Ok(list) = object.cast::<PyList>() {
            return Ok(Given::Ours(numbers(list)?));
        }
        let view = View::fetch(object)?;
        if view.is_contiguous() && !view.is_swapped() {
            return Ok(Given::Theirs(view));
        }
        let mut array = Array::new(view.dtype(), view.shape())?;
        view.copy_to(array.bytes_mut());
        if view.is_swapped() {
            let unit = view.dtype().unit();
            array.bytes_mut().chunks_mut(unit).for_each(<[u8]>::reverse);
        }
        Ok(Given::Ours(array))
    }

    /// The same as `wanted`, repeated along axes that it does not have or that have the length 1, as in all libraries.
    /// Digits can get lost in a shorter type, but nothing else.
    pub fn with(self, wanted: DType, shape: &[usize], threads: usize) -> PyResult<Given> {
        let given = if self.dtype() == wanted {
            self
        } else {
            Given::Ours(self.cast(wanted, threads)?)
        };
        if given.shape() == shape {
            return Ok(given);
        }
        let text = || format!("numbers of the shape {:?} do not go into {shape:?}", given.shape());
        let missing = shape
            .len()
            .checked_sub(given.shape().len())
            .ok_or_else(|| PyValueError::new_err(text()))?;
        let here: Vec<_> = std::iter::repeat_n(1, missing)
            .chain(given.shape().iter().copied())
            .collect();
        if here.iter().zip(shape).any(|(&here, &there)| here != there && here != 1) {
            return Err(PyValueError::new_err(text()));
        }
        // From the last axis on, everything that is there comes as often as it has to.
        let mut bytes = given.bytes()?.to_vec();
        let mut length = wanted.size();
        for (&here, &there) in here.iter().zip(shape).rev() {
            if here != there {
                bytes = bytes
                    .chunks(length.max(1))
                    .flat_map(|part| part.repeat(there))
                    .collect();
            }
            length *= there;
        }
        let mut array = Array::new(wanted, shape)?;
        array.bytes_mut().copy_from_slice(&bytes);
        Ok(Given::Ours(array))
    }

    pub fn dtype(&self) -> DType {
        match self {
            Given::Theirs(view) => view.dtype(),
            Given::Ours(array) => array.dtype(),
        }
    }

    pub fn shape(&self) -> &[usize] {
        match self {
            Given::Theirs(view) => view.shape(),
            Given::Ours(array) => array.shape(),
        }
    }

    pub fn bytes(&self) -> bolide_base::Result<&[u8]> {
        match self {
            Given::Theirs(view) => view.native_bytes(),
            Given::Ours(array) => Ok(array.bytes()),
        }
    }

    pub fn into_array(self) -> bolide_base::Result<Array> {
        match self {
            Given::Theirs(view) => view.into_array(),
            Given::Ours(array) => Ok(array),
        }
    }

    fn cast(self, wanted: DType, threads: usize) -> PyResult<Array> {
        use DType::*;
        let (from, shape) = (self.dtype(), self.shape().to_vec());
        let cannot = || {
            let text = format!("numbers of the type {} do not go into {}", from.name(), wanted.name());
            PyTypeError::new_err(text)
        };
        let array = self.into_array()?;
        let is_whole = |dtype| matches!(dtype, Int8 | Int16 | Int32 | Int64 | UInt8 | UInt16 | UInt32 | UInt64);
        let to = |array: &Array, dtype| {
            let mut made = Array::new(dtype, &shape)?;
            convert(array.bytes(), array.dtype(), made.bytes_mut(), dtype, threads)?;
            Ok::<_, Error>(made)
        };
        match wanted {
            Bool if is_whole(from) => Ok(to(&array, wanted)?),
            Float32 | Float64 if is_whole(from) => {
                let array = Array::of(&f64::all(&array).ok_or_else(cannot)?, &shape)?;
                Ok(if wanted == Float64 { array } else { to(&array, wanted)? })
            }
            Float32 | Float64 if matches!(from, Float16 | Float32 | Float64) => Ok(to(&array, wanted)?),
            Complex64 | Complex128 if matches!(from, Complex64 | Complex128) => Ok(to(&array, wanted)?),
            Complex64 | Complex128 if matches!(from, Float16 | Float32 | Float64) || is_whole(from) => {
                let real = Given::Ours(array).with(Float64, &shape, threads)?.into_array()?;
                let numbers: Vec<f64> = real.numbers::<f64>().iter().flat_map(|&re| [re, 0.0]).collect();
                let pairs = Array::of(&numbers, &[numbers.len()])?;
                let mut made = Array::new(wanted, &shape)?;
                if wanted == Complex128 {
                    made.bytes_mut().copy_from_slice(pairs.bytes());
                } else {
                    convert(pairs.bytes(), Complex128, made.bytes_mut(), wanted, threads)?;
                }
                Ok(made)
            }
            _ if is_whole(wanted) && (is_whole(from) || from == Bool) => {
                let numbers = match from {
                    Bool => array.bytes().iter().map(|&byte| byte.into()).collect(),
                    _ => i64::all(&array).ok_or_else(cannot)?,
                };
                let mut made = Array::new(wanted, &shape)?;
                for (number, out) in numbers.iter().zip(made.bytes_mut().chunks_mut(wanted.size())) {
                    let fits = match wanted {
                        Int8 => i8::try_from(*number).map(|n| out.copy_from_slice(&n.to_ne_bytes())),
                        Int16 => i16::try_from(*number).map(|n| out.copy_from_slice(&n.to_ne_bytes())),
                        Int32 => i32::try_from(*number).map(|n| out.copy_from_slice(&n.to_ne_bytes())),
                        UInt8 => u8::try_from(*number).map(|n| out.copy_from_slice(&n.to_ne_bytes())),
                        UInt16 => u16::try_from(*number).map(|n| out.copy_from_slice(&n.to_ne_bytes())),
                        UInt32 => u32::try_from(*number).map(|n| out.copy_from_slice(&n.to_ne_bytes())),
                        UInt64 => u64::try_from(*number).map(|n| out.copy_from_slice(&n.to_ne_bytes())),
                        _ => {
                            out.copy_from_slice(&number.to_ne_bytes());
                            Ok(())
                        }
                    };
                    fits.map_err(|_| PyValueError::new_err(format!("{number} is too large for {}", wanted.name())))?;
                }
                Ok(made)
            }
            _ => Err(cannot()),
        }
    }
}

/// A number of Python, or None if the object is something else.
fn single(object: &Bound<'_, PyAny>) -> PyResult<Option<Array>> {
    Ok(Some(if object.is_instance_of::<PyBool>() {
        let mut array = Array::new(DType::Bool, &[])?;
        array.bytes_mut()[0] = u8::from(object.extract::<bool>()?);
        array
    } else if object.is_instance_of::<PyInt>() {
        Array::of(&[object.extract::<i64>()?], &[])?
    } else if object.is_instance_of::<PyFloat>() {
        Array::of(&[object.extract::<f64>()?], &[])?
    } else if let Ok(number) = object.cast_exact::<PyComplex>() {
        use pyo3::types::PyComplexMethods;
        let mut array = Array::new(DType::Complex128, &[])?;
        let parts = [number.real(), number.imag()].map(f64::to_ne_bytes);
        array.bytes_mut().copy_from_slice(parts.as_flattened());
        array
    } else {
        return Ok(None);
    }))
}

/// Numbers in lists in lists, in the first type that has all of them. casacore mostly has whole numbers with 32 bits.
pub fn numbers(list: &Bound<'_, PyList>) -> PyResult<Array> {
    let mut shape = vec![list.len()];
    let mut all: Vec<_> = list.iter().collect();
    while !all.is_empty() && all.iter().all(|item| item.is_instance_of::<PyList>()) {
        let inner: Vec<Vec<_>> = all.iter().map(|item| item.extract()).collect::<PyResult<_>>()?;
        let length = inner[0].len();
        if inner.iter().any(|item| item.len() != length) {
            return Err(PyValueError::new_err("the lists have different lengths"));
        }
        shape.push(length);
        all = inner.into_iter().flatten().collect();
    }
    let all = PyList::new(list.py(), all)?;
    if let Ok(numbers) = all.extract::<Vec<bool>>()
        && !numbers.is_empty()
    {
        let mut array = Array::new(DType::Bool, &shape)?;
        let bytes: Vec<_> = numbers.into_iter().map(u8::from).collect();
        array.bytes_mut().copy_from_slice(&bytes);
        return Ok(array);
    }
    if let Ok(numbers) = all.extract::<Vec<i32>>() {
        return Ok(Array::of(&numbers, &shape)?);
    }
    if let Ok(numbers) = all.extract::<Vec<i64>>() {
        return Ok(Array::of(&numbers, &shape)?);
    }
    let numbers = all.extract::<Vec<f64>>()?;
    Ok(Array::of(&numbers, &shape)?)
}
