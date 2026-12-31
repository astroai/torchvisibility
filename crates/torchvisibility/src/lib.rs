//! Radio visibilities of all common formats, straight into tensors.
//!
//! [`Observation::open`] finds out which format a file has. An observation has [`Part`]s, each with one set of
//! frequencies and polarizations, so that everything in a part fits into one tensor.

mod convert;
mod error;
mod fits;
mod motion;
mod ms2;
mod ms4;
mod observation;
#[cfg(feature = "python")]
pub mod python;
mod sky;
mod uvfits;
mod uvh5;
mod views;
mod write;

pub use casatable::{Rows, Span};
pub use observation::{Antennas, Field, Format, Later, Observation, Options, Part, Quantity, Selection};
pub use views::{About, Setup, Values};
pub use write::Writing;
