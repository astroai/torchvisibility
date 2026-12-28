//! What Python can open: a path, or an address of a server and everything else that fsspec knows.

use std::path::{MAIN_SEPARATOR, Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use bolide_base::array::Shared;
use bolide_base::{Error, Result};
use pyo3::exceptions::{PyFileNotFoundError, PyKeyboardInterrupt, PyMemoryError, PyPermissionError, PyTypeError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use zarray::far::{Answer, Part, Store, Wanted};

/// Somebody has pressed Ctrl-C while we waited for a server. Errors of Rust cannot carry that.
static INTERRUPT: Mutex<Option<PyErr>> = Mutex::new(None);

pub enum Source {
    Disk(PathBuf),
    /// With its name.
    Far(Arc<dyn Store>, PathBuf),
}

impl Source {
    pub fn of(source: &Bound<'_, PyAny>) -> PyResult<Source> {
        if let Ok(path) = source.extract::<PathBuf>()
            && !is_address(&path)
        {
            return Ok(Source::Disk(path));
        }
        if !source.is_instance_of::<pyo3::types::PyString>() && !source.hasattr("fs")? {
            let text = "it takes a path, an address such as s3://bucket/data.ps.zarr, or a mapper of fsspec";
            return Err(PyTypeError::new_err(text));
        }
        let module = source.py().import("torchvisibility.far")?;
        let store = module.getattr("Store")?.call1((source,))?;
        let name: String = store.getattr("name")?.extract()?;
        Ok(Source::Far(Arc::new(PyStore(store.unbind())), name.into()))
    }
}

fn is_address(path: &Path) -> bool {
    path.to_str().is_some_and(|path| path.contains("://"))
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
        Some(address) if is_address(path) => Name::Address(address.replace(MAIN_SEPARATOR, "/")),
        _ => Name::Path(path.to_owned()),
    }
}

/// Do what needs no Python, and may wait for a server.
pub fn away<T: Send>(py: Python<'_>, work: impl FnOnce() -> Result<T> + Send) -> PyResult<T> {
    let interrupt = || INTERRUPT.lock().unwrap_or_else(PoisonError::into_inner).take();
    py.detach(work)
        .map_err(|error| interrupt().unwrap_or_else(|| error.into()))
}

/// An object of the class `Store` in `far.py`.
struct PyStore(Py<PyAny>);

/// What it answers: a future.
struct PyAnswer(Option<Py<PyAny>>);

impl Store for PyStore {
    fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Box<dyn Answer>>> {
        let parts = wanted.iter().map(|wanted| {
            let (start, end) = match wanted.part {
                // One byte more than there may be shows whether there are more. S3 looks up the size of a file before it
                // sends it, unless one asks for a part.
                Part::Whole(most) => (0, Some(most as i64 + 1)),
                Part::Last(count) => (-(count as i64), None),
                Part::Between(start, end) => (start as i64, Some(end as i64)),
            };
            (&*wanted.path, start, end)
        });
        let parts: Vec<_> = parts.collect();
        let ask = |py: Python<'_>| {
            let futures = self.0.bind(py).call_method1("ask", (parts,))?;
            let futures = futures.try_iter()?.map(|future| {
                let answer: Box<dyn Answer> = Box::new(PyAnswer(Some(future?.unbind())));
                Ok(answer)
            });
            futures.collect::<PyResult<Vec<_>>>()
        };
        Python::attach(|py| ask(py).map_err(|error| explained(py, error)))
    }

    fn size(&self) -> Result<u64> {
        Python::attach(|py| {
            let size = self.0.bind(py).call_method0("size").and_then(|size| size.extract());
            let size: Option<u64> = size.map_err(|error| explained(py, error))?;
            size.ok_or_else(|| Error::File("the server does not say how long this file is".into()))
        })
    }

    fn folders(&self, path: &str) -> Result<Vec<String>> {
        Python::attach(|py| {
            let names = self.0.bind(py).call_method1("folders", (path,));
            names
                .and_then(|names| names.extract())
                .map_err(|error| explained(py, error))
        })
    }
}

impl Answer for PyAnswer {
    fn wait(mut self: Box<Self>) -> Result<Option<Shared>> {
        let Some(future) = self.0.take() else {
            return Err(Error::Internal("nobody has asked for this".into()));
        };
        Python::attach(|py| {
            let answer = future.bind(py).call_method0("result");
            let answer = answer.map_err(|error| explained(py, error))?;
            if answer.is_none() {
                return Ok(None);
            }
            let bytes = answer.extract::<PyBackedBytes>();
            let bytes = bytes.map_err(|_| Error::File(format!("this is what fsspec gives for bytes: {answer}")))?;
            Ok(Some(Arc::new(bytes) as Shared))
        })
    }
}

impl Drop for PyAnswer {
    /// Nobody needs the answer any more, so it does not have to come.
    fn drop(&mut self) {
        if let Some(future) = self.0.take() {
            Python::try_attach(|py| drop(future.bind(py).call_method0("cancel")));
        }
    }
}

/// What Python says is wrong, with the name of the error, because the text alone may say little.
fn explained(py: Python<'_>, error: PyErr) -> Error {
    let text = match error.get_type(py).name() {
        Ok(name) => format!("{name}: {}", error.value(py)),
        Err(_) => error.to_string(),
    };
    if error.is_instance_of::<PyKeyboardInterrupt>(py) {
        *INTERRUPT.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
        return Error::File(text);
    }
    match error {
        _ if error.is_instance_of::<PyFileNotFoundError>(py) => Error::Missing(text),
        _ if error.is_instance_of::<PyPermissionError>(py) => Error::Forbidden(text),
        _ if error.is_instance_of::<PyMemoryError>(py) => Error::Memory(text),
        _ => Error::File(text),
    }
}
