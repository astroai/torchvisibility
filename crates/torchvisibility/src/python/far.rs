//! What Python can open: a path, or an address of a server and everything else that only Python can read.

use std::path::{MAIN_SEPARATOR, Path, PathBuf};
use std::sync::Arc;

use bolide_far::Store;
use bolide_far::python::Given;
pub use bolide_far::python::away;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

pub enum Source {
    Disk(PathBuf),
    /// With its name.
    Far(Arc<dyn Store>, PathBuf),
}

impl Source {
    pub fn of(source: &Bound<'_, PyAny>) -> PyResult<Source> {
        match Given::of(source)? {
            Given::Path(path) => Ok(Source::Disk(path)),
            Given::Store(store, name) => Ok(Source::Far(store, name.into())),
            Given::Bytes(_) => {
                let text = "it takes a path, an address such as s3://bucket/data.ps.zarr, or a file that is open. \
                            io.BytesIO makes one of bytes";
                Err(PyTypeError::new_err(text))
            }
        }
    }
}

/// A path as Python has it, or an address as text.
#[derive(IntoPyObject)]
pub enum Name {
    Path(PathBuf),
    Address(String),
}

pub fn name(path: &Path) -> Name {
    match path.to_str() {
        // The path of something in a store has the signs of this system between its parts.
        Some(address) if address.contains("://") => Name::Address(address.replace(MAIN_SEPARATOR, "/")),
        _ => Name::Path(path.to_owned()),
    }
}
