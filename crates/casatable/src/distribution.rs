//! Where the values of a distribution lie: for each of `n` parts of equal probability, the value in its middle. Dysco
//! rounds visibilities to these values.

use std::f64::consts::{PI, SQRT_2};

use bolide_base::Result;

use crate::error::damaged;

/// How often Dysco expects numbers of each size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Distribution {
    Gaussian,
    Uniform,
    StudentT {
        nu: f64,
    },
    /// Without what is further away from 0 than this.
    TruncatedGaussian {
        end: f64,
    },
}

/// Dysco makes the first two so wide, with this number in 32 bits. The files do not say that.
const WIDTH: f32 = 1.732_050_8;

impl Distribution {
    /// The values in order. They are the same on both sides of 0, and `n` is odd.
    pub(crate) fn values(self, n: usize) -> Result<Vec<f32>> {
        let half = n / 2;
        let probability = |i: usize| (i as f64 + 0.5) / n as f64;
        let mut values = vec![0.0; n];
        let below: &mut dyn Iterator<Item = f64> = match self {
            Distribution::Uniform => &mut (0..half).map(|i| (2.0 * probability(i) - 1.0) * f64::from(WIDTH)),
            Distribution::Gaussian => &mut gaussian((0..half).map(probability)).map(|x| x * f64::from(WIDTH)),
            Distribution::TruncatedGaussian { end } if end > 0.0 => {
                let outside = below_gaussian(-end);
                &mut gaussian((0..half).map(move |i| outside + probability(i) * (1.0 - 2.0 * outside)))
            }
            Distribution::StudentT { nu } if nu > 0.0 && nu.is_finite() => {
                &mut (0..half).map(move |i| student(nu, probability(i)))
            }
            _ => return Err(damaged!("Dysco cannot use the distribution {self:?}")),
        };
        for (i, value) in below.enumerate() {
            (values[i], values[n - 1 - i]) = (value as f32, -value as f32);
        }
        Ok(values)
    }
}

/// The part of a normal distribution below `x`.
fn below_gaussian(x: f64) -> f64 {
    0.5 * libm::erfc(-x / SQRT_2)
}

/// Where the parts of a normal distribution end that have these probabilities. They are in order, and not above 0.5.
fn gaussian(probabilities: impl Iterator<Item = f64>) -> impl Iterator<Item = f64> {
    // The first one is far out, and each of the others is close to the one before.
    let mut x = -1.0;
    probabilities.map(move |probability| {
        for _ in 0..100 {
            // Newton's method for the logarithm, which is nearly a parabola, so that no step goes too far.
            let below = below_gaussian(x);
            let density = (-0.5 * x * x).exp() / (2.0 * PI).sqrt();
            let step = (below / probability).ln() * below / density;
            x -= step;
            if step.abs() <= 4.0 * f64::EPSILON * x.abs() {
                break;
            }
        }
        x
    })
}

/// The same for Student's t distribution with `nu` degrees of freedom.
fn student(nu: f64, probability: f64) -> f64 {
    // The part below -t is half of an incomplete beta function of x = nu / (nu + t * t).
    let (mut low, mut high) = (0.0_f64, 1.0_f64);
    // If x is close to 1, all digits of t come from 1 - x, so whichever is smaller is what we look for.
    let is_far = 0.5 * beta(0.5, 0.5, 0.5 * nu) > probability;
    let below = |small: f64| match is_far {
        true => 0.5 * beta(small, 1.0 - small, 0.5 * nu),
        false => 0.5 * beta(1.0 - small, small, 0.5 * nu),
    };
    for _ in 0..1100 {
        let middle = 0.5 * (low + high);
        if middle <= low || middle >= high {
            break;
        }
        if (below(middle) < probability) == is_far {
            low = middle;
        } else {
            high = middle;
        }
    }
    let small = 0.5 * (low + high);
    let (x, rest) = if is_far {
        (small, 1.0 - small)
    } else {
        (1.0 - small, small)
    };
    -(nu * rest / x).sqrt()
}

/// The regularized incomplete beta function of `x` for `a` and 1/2. `rest` is `1 - x`, with all of its digits.
fn beta(x: f64, rest: f64, a: f64) -> f64 {
    const B: f64 = 0.5;
    if x <= 0.0 || rest <= 0.0 {
        return if x <= 0.0 { 0.0 } else { 1.0 };
    }
    let front = libm::lgamma(a + B) - libm::lgamma(a) - libm::lgamma(B) + a * x.ln() + B * rest.ln();
    if x < (a + 1.0) / (a + B + 2.0) {
        front.exp() * fraction(x, a, B) / a
    } else {
        1.0 - front.exp() * fraction(rest, B, a) / B
    }
}

/// Its continued fraction, by the method of Lentz.
fn fraction(x: f64, a: f64, b: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let not_zero = |x: f64| if x.abs() < TINY { TINY } else { x };
    let (mut c, mut d) = (1.0, 1.0 / not_zero(1.0 - (a + b) * x / (a + 1.0)));
    let mut all = d;
    for i in 1..10_000 {
        let m = f64::from(i);
        let even = m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m));
        let odd = -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0));
        let mut last = 1.0;
        for term in [even, odd] {
            d = 1.0 / not_zero(1.0 + term * d);
            c = not_zero(1.0 + term / c);
            last = c * d;
            all *= last;
        }
        if (last - 1.0).abs() < f64::EPSILON {
            break;
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers from tables, to the last digit that they have.
    #[test]
    fn known_quantiles() {
        let near = |a: f64, b: f64| assert!((a / b - 1.0).abs() < 1e-12, "{a} and {b}");
        let found: Vec<_> = gaussian([1e-12, 0.001, 0.025, 0.3].into_iter()).collect();
        for (found, known) in found.into_iter().zip([
            -7.034_483_825_301_131,
            -3.090_232_306_167_813,
            -1.959_963_984_540_054,
            -0.524_400_512_708_040_7,
        ]) {
            near(found, known);
        }
        // With one degree of freedom this is the distribution of Cauchy, and with two there is a formula as well.
        for p in [1e-6, 0.01, 0.2, 0.4, 0.499] {
            near(student(1.0, p), -1.0 / (PI * p).tan());
            near(student(2.0, p), (2.0 * p - 1.0) / (2.0 * p * (1.0 - p)).sqrt());
        }
    }

    #[test]
    fn values_are_in_order_and_the_same_on_both_sides() {
        for distribution in [
            Distribution::Gaussian,
            Distribution::Uniform,
            Distribution::StudentT { nu: 3.5 },
            Distribution::TruncatedGaussian { end: 2.5 },
            Distribution::TruncatedGaussian { end: 40.0 },
        ] {
            for n in [3, 255, 4095] {
                let values = distribution.values(n).unwrap();
                assert!(values.windows(2).all(|pair| pair[0] < pair[1]), "{distribution:?}");
                assert!(values.iter().rev().zip(&values).all(|(a, b)| *a == -b) && values[n / 2] == 0.0);
            }
        }
        for wrong in [f64::NAN, 0.0, -1.0, f64::INFINITY] {
            assert!(Distribution::StudentT { nu: wrong }.values(3).is_err());
            if !wrong.is_infinite() {
                assert!(Distribution::TruncatedGaussian { end: wrong }.values(3).is_err());
            }
        }
    }
}
