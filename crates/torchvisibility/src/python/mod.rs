//! The module `torchvisibility._core`.

mod observation;
mod select;
mod table;

use pyo3::prelude::*;

/// Adds all classes to a module, which can be part of any wheel.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bolide_base::python::register(module)?;
    module.add_class::<observation::PyObservation>()?;
    module.add_class::<observation::PyPart>()?;
    module.add_function(wrap_pyfunction!(observation::part, module)?)?;
    module.add_class::<table::PyTable>()?;
    module.add_class::<table::PyColumn>()
}

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register(module)
}
