//! Whose tensors are made, and on which device they are.

use bolide_base::Array;
use bolide_base::python::Library;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

pub struct Goal<'py> {
    py: Python<'py>,
    library: Library,
    /// A device of PyTorch, or None for the memory of this computer.
    device: Option<Bound<'py, PyAny>>,
}

impl<'py> Goal<'py> {
    pub fn new(py: Python<'py>, library: Library, device: Option<Bound<'py, PyAny>>) -> PyResult<Goal<'py>> {
        if device.is_some() && library != Library::PyTorch {
            return Err(PyTypeError::new_err(
                "device is for tensors of PyTorch. jax.device_put brings arrays of JAX to a GPU",
            ));
        }
        let of_torch = |device| py.import("torch")?.getattr("device")?.call1((device,));
        let device = device.map(of_torch).transpose()?;
        Ok(Goal { py, library, device })
    }

    pub fn give(&self, array: Array) -> PyResult<Bound<'py, PyAny>> {
        match &self.device {
            Some(device) => array.into_torch_on(device),
            None => array.into_python(self.py, self.library),
        }
    }
}
