//! How to round visibilities for smaller files.

use bolide_base::DType;
use casatable::{Cells, DataType, Distribution, Dysco, Normalization, Table, Together};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Visibilities and weights in a few bits, as LOFAR and the MWA keep them. What is lost is lost, and is less than the noise
/// with enough bits.
///
/// Args:
///     bits: for the real part of a visibility, and for the imaginary part. One of 2, 3, 4, 6, 8, 10, 12 and 16.
///     weight_bits: for a weight, which all polarizations have in common.
///     normalization: what visibilities have factors for: "RF" for each row and each channel, "AF" for each antenna and
///         each channel, or "Row" for each row.
///     distribution: how often numbers of each size are expected: "TruncatedGaussian", "Gaussian", "Uniform" or
///         "StudentT".
///     truncation: where the truncated distribution ends, in standard deviations.
///     nu: the degrees of freedom of Student's t distribution.
#[pyclass(frozen, name = "Dysco", module = "torchvisibility")]
pub struct PyDysco {
    pub vis: Dysco,
    pub weights: Dysco,
}

const NORMALIZATIONS: [(&str, Normalization); 3] = [
    ("RF", Normalization::Rows),
    ("AF", Normalization::Antennas),
    ("Row", Normalization::WholeRows),
];

#[pymethods]
impl PyDysco {
    #[new]
    #[pyo3(signature = (bits=10, weight_bits=12, *, normalization="RF", distribution="TruncatedGaussian", truncation=2.5,
                        nu=None))]
    fn new(
        bits: u8,
        weight_bits: u8,
        normalization: &str,
        distribution: &str,
        truncation: f64,
        nu: Option<f64>,
    ) -> PyResult<PyDysco> {
        let known = NORMALIZATIONS.iter().find(|(name, _)| *name == normalization);
        let &(_, normalization) = known.ok_or_else(|| {
            let names = NORMALIZATIONS.map(|(name, _)| name).join(", ");
            PyValueError::new_err(format!("the normalization {normalization} is none of {names}"))
        })?;
        let distribution = match (distribution, nu) {
            ("TruncatedGaussian", _) => Distribution::TruncatedGaussian { end: truncation },
            ("Gaussian", _) => Distribution::Gaussian,
            ("Uniform", _) => Distribution::Uniform,
            ("StudentT", Some(nu)) => Distribution::StudentT { nu },
            ("StudentT", None) => return Err(PyValueError::new_err("StudentT needs its degrees of freedom in nu")),
            _ => {
                let text = format!(
                    "the distribution {distribution} is none of TruncatedGaussian, Gaussian, Uniform, StudentT"
                );
                return Err(PyValueError::new_err(text));
            }
        };
        let with = |bits| Dysco {
            bits,
            distribution,
            normalization,
        };
        let (vis, weights) = (with(bits), with(weight_bits));
        vis.check()?;
        weights.check()?;
        Ok(PyDysco { vis, weights })
    }

    fn __repr__(&self) -> String {
        let normalization = NORMALIZATIONS
            .iter()
            .find(|(_, other)| *other == self.vis.normalization);
        let distribution = match self.vis.distribution {
            Distribution::TruncatedGaussian { end } => format!("\"TruncatedGaussian\", truncation={end}"),
            Distribution::StudentT { nu } => format!("\"StudentT\", nu={nu}"),
            other => format!("\"{other:?}\""),
        };
        format!(
            "Dysco({}, {}, normalization=\"{}\", distribution={distribution})",
            self.vis.bits,
            self.weights.bits,
            normalization.map_or("", |(name, _)| name)
        )
    }
}

impl PyDysco {
    /// The type that numbers of another one get here.
    pub fn dtype(from: DType) -> DType {
        match from {
            DType::Complex128 => DType::Complex64,
            DType::Float16 | DType::Float64 => DType::Float32,
            other => other,
        }
    }

    /// The same cells, but rounded.
    pub fn cells(&self, cells: Cells, table: &Table) -> bolide_base::Result<Cells> {
        let Cells::Tiles { dtype, shapes, .. } = &cells else {
            let text = "Dysco is for columns with channels and polarizations in each cell";
            return Err(bolide_base::Error::Argument(text.to_owned()));
        };
        let mut found = shapes.iter().map(|(_, shape)| shape);
        let shape = match (found.next(), found.next()) {
            (Some(Some(shape)), None) => shape.clone(),
            _ => {
                let text = "Dysco has the same channels and polarizations in all rows, and here they are different";
                return Err(bolide_base::Error::Argument(text.to_owned()));
            }
        };
        let dtype = match dtype {
            DataType::DComplex => DataType::Complex,
            DataType::Double => DataType::Float,
            other => *other,
        };
        Ok(Cells::Rounded {
            dtype,
            how: if dtype == DataType::Float {
                self.weights
            } else {
                self.vis
            },
            together: Together::of(table, &shape)?,
            shape,
        })
    }
}
