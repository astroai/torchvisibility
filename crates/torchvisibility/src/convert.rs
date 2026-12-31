//! Numbers of one type as numbers of another.

use bolide_base::{Array, DType, Element, Error, Result, pool};
use half::f16;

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
        (Float16, Float32) => &each::<2, 4>(|x| from_half(x).to_ne_bytes()),
        (Float32, Float16) => &each::<4, 2>(|x| f16::from_f32(f32::from_ne_bytes(x)).to_ne_bytes()),
        (Float64, Float16) => &each::<8, 2>(|x| f16::from_f64(f64::from_ne_bytes(x)).to_ne_bytes()),
        (Float16, Float64) => &each::<2, 8>(|x| f64::from(from_half(x)).to_ne_bytes()),
        (Int8 | UInt8, Bool) => &each::<1, 1>(is_any),
        (Int16 | UInt16, Bool) => &each::<2, 1>(is_any),
        (Int32 | UInt32, Bool) => &each::<4, 1>(is_any),
        (Int64 | UInt64, Bool) => &each::<8, 1>(is_any),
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

fn is_any<const N: usize>(number: [u8; N]) -> [u8; 1] {
    [u8::from(number != [0; N])]
}

/// A number of 16 bits. Its exponent counts from another one, so its bits are those of a number that is 2^112 times too
/// small, with zeros behind them.
fn from_half(number: [u8; 2]) -> f32 {
    let bits = u32::from(u16::from_ne_bytes(number));
    let (sign, rest) = (bits >> 15 << 31, (bits & 0x7fff) << 13);
    let size = f32::from_bits(rest) * f32::from_bits((127 + 112) << 23);
    // The largest exponent is that of infinity and of what is no number.
    let special = if bits & 0x7c00 == 0x7c00 { 0x7f80_0000 } else { 0 };
    f32::from_bits(size.to_bits() | sign | special)
}

/// A type in which small arrays with numbers about a file are easy to use.
pub trait Number: Element {
    /// All numbers of an array, or None if its type does not fit into this one.
    fn all(array: &Array) -> Option<Vec<Self>>;
}

macro_rules! all {
    ($array:ident as $to:ty, $($dtype:ident: $from:ty),*) => {
        match $array.dtype() {
            $(DType::$dtype => Some($array.numbers::<$from>().iter().map(|&number| number as $to).collect()),)*
            _ => None,
        }
    };
}

impl Number for f64 {
    fn all(array: &Array) -> Option<Vec<f64>> {
        all!(array as f64, Float64: f64, Float32: f32, Int64: i64, Int32: i32, Int16: i16, Int8: i8,
            UInt64: u64, UInt32: u32, UInt16: u16, UInt8: u8)
    }
}

impl Number for i64 {
    fn all(array: &Array) -> Option<Vec<i64>> {
        all!(array as i64, Int64: i64, Int32: i32, Int16: i16, Int8: i8, UInt32: u32, UInt16: u16, UInt8: u8)
    }
}

/// The same part of an axis, for arrays of Zarr.
pub fn span(span: casatable::Span) -> torchzarr::Span {
    torchzarr::Span {
        start: span.start,
        count: span.count,
        step: span.step,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_of_16_bits() {
        for bits in 0..=u16::MAX {
            let (exponent, digits) = (i32::from(bits >> 10 & 31), f32::from(bits & 1023));
            let size = match exponent {
                0 => digits * 2_f32.powi(-24),
                31 if digits == 0.0 => f32::INFINITY,
                31 => f32::NAN,
                _ => (1024.0 + digits) * 2_f32.powi(exponent - 25),
            };
            let (found, sign) = (from_half(bits.to_ne_bytes()), if bits >> 15 == 1 { -1.0 } else { 1.0 });
            assert!(
                found == sign * size || found.is_nan() && size.is_nan(),
                "{bits:x} is {found}"
            );
            assert_eq!(found.is_sign_negative(), bits >> 15 == 1);
        }
    }
}
