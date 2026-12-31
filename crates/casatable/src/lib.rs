//! Reads the tables of casacore: Measurement Sets, calibration tables and images of CASA. It is all in Rust, without
//! casacore.
//!
//! ```no_run
//! use casatable::{Rows, Section, Table};
//!
//! let table = Table::open("observation.ms")?;
//! let data = table.column("DATA")?;
//! let shape = data.shape(0)?.expect("the first row has data"); // [channels, polarizations]
//! let (rows, section) = (Rows::Range(0..table.rows()), Section::all(&shape));
//! let mut bytes = vec![0; rows.len() * section.len() * data.dtype()?.size()];
//! data.read(&rows, &section, &mut bytes, 4)?;
//! # Ok::<_, bolide_base::Error>(())
//! ```

mod aips;
mod arrays;
mod cells;
mod compact;
mod create;
mod description;
mod distribution;
mod dysco;
mod engines;
mod error;
mod far;
mod folder;
mod incremental;
mod lock;
mod lofar;
mod manager;
mod put;
mod record;
mod rounding;
mod sisco;
mod standard;
mod table;
mod tiled;
mod tiled_header;
mod together;
mod whole;

pub use cells::{Rows, Section, Span};
pub use create::{Cells, Draft, NewColumn, NewTable};
pub use description::ColumnDescription;
pub use distribution::Distribution;
pub use dysco::{Dysco, Together};
pub use far::Far;
pub use folder::{Directory, Folder};
pub use record::{DataType, Record, Value, Values};
pub use rounding::Normalization;
pub use table::{Column, Table};
