//! Numbers of one type as numbers of another.

use bolide_base::{DType, Error, Result, pool};

use crate::error::unsupported;

/// So many numbers are the work of one thread at a time.
const PART: usize = 1 << 18;

/// Write the numbers in `from` to `to` in another type. Some digits get lost in a shorter one.
pub fn convert(from: &[u8], from_type: DType, to: &mut [u8], to_type: DType, threads: usize) -> Result<()> {
    use DType::*;
    let work: &(dyn Fn(&[u8], &mut [u8]) + Sync) = match (from_type, to_type) {
        (Float64, Float32) | (Complex128, Complex64) => &each::<8, 4>(|x| (f64::from_ne_bytes(x) as f32).to_ne_bytes()),
        (Float32, Float64) | (Complex64, Complex128) => {
            &each::<4, 8>(|x| f64::from(f32::from_ne_bytes(x)).to_ne_bytes())
        }
        (Int32, Int64) => &each::<4, 8>(|x| i64::from(i32::from_ne_bytes(x)).to_ne_bytes()),
        _ => return Err(unsupported!("{} cannot become {}", from_type.name(), to_type.name())),
    };
    // Both have the same number of values, so parts of so many values belong together.
    let (from_size, to_size) = (from_type.size() * PART, to_type.size() * PART);
    let parts = from.chunks(from_size).zip(to.chunks_mut(to_size)).collect();
    pool::run_each(parts, threads, |(from, to)| {
        work(from, to);
        Ok::<_, Error>(())
    })
}

fn each<const A: usize, const B: usize>(one: impl Fn([u8; A]) -> [u8; B] + Sync) -> impl Fn(&[u8], &mut [u8]) + Sync {
    move |from, to| {
        for (from, to) in from.as_chunks::<A>().0.iter().zip(to.as_chunks_mut::<B>().0) {
            *to = one(*from);
        }
    }
}

/// The same part of an axis, for arrays of Zarr.
pub fn span(span: casatable::Span) -> zarray::Span {
    zarray::Span {
        start: span.start,
        count: span.count,
        step: span.step,
    }
}
