//! The module `torchvisibility._core`.

mod dysco;
mod far;
mod observation;
mod select;
mod table;
mod values;
mod zarr;

use pyo3::prelude::*;
use pyo3::types::PyList;

/// Adds all classes to a module, which can be part of any wheel.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bolide_base::python::register(module)?;
    module.add_class::<observation::PyObservation>()?;
    module.add_class::<observation::PyPart>()?;
    module.add_class::<dysco::PyDysco>()?;
    module.add_function(wrap_pyfunction!(observation::part, module)?)?;
    module.add_class::<table::PyTable>()?;
    module.add_class::<table::PyColumn>()?;
    module.add_class::<zarr::PyGroup>()?;
    module.add_class::<zarr::PyVariable>()?;
    module.add_function(wrap_pyfunction!(keep_unpacked, module)?)
}

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register(module)
}

/// Keep no more bytes than this of blocks that were unpacked more than once, for whoever wants other rows of the same
/// ones. At first that is 256 MB for each process.
#[pyfunction]
fn keep_unpacked(bytes: usize) {
    bolide_base::recent::limit(bytes);
}

/// Lists in lists, from the values one after the other.
fn nested<'py>(mut values: Bound<'py, PyList>, shape: &[usize]) -> PyResult<Bound<'py, PyList>> {
    for &n in shape.iter().skip(1).rev() {
        let parts = values.len().checked_div(n).unwrap_or(0);
        let parts = (0..parts).map(|i| values.get_slice(i * n, (i + 1) * n));
        values = PyList::new(values.py(), parts.collect::<Vec<_>>())?;
    }
    Ok(values)
}
