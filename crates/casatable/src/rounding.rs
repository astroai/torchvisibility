//! What Dysco rounds visibilities to: the choice of factors for a block, and of a number for each value.
//!
//! A value divided by its factor has to be between the first and the last value of a [distribution](Distribution). These
//! lie close together in the middle and far apart at the ends. So the best factor is often larger than the smallest one
//! that brings everything in between, and here the loss itself decides.
//!
//! Which of its two neighbours a value becomes is up to chance, and the closer one has the better chance. That way the
//! mean of many values is right, also for a signal that is smaller than the distance between both.

use bolide_base::Result;

use crate::distribution::Distribution;
use crate::error::argument;

/// What the factors of visibilities belong to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Normalization {
    /// Each channel, and each of the two antennas.
    Antennas,
    /// Each channel, and each row.
    Rows,
    /// Each row, whatever the polarization is.
    WholeRows,
}

/// Factors are so many times as large as they have to be: 2 to the power of 0, 1/4, 2/4 and so on.
const SCALES: usize = 9;
/// So many numbers say which of them is the best for a row or a channel.
const SAMPLE: usize = 64;
/// The loss is known for so many parts of each power of 2, from this one on. In front of it, it is the same.
const PARTS: u32 = 4;
const FIRST: u32 = (127 - 8) << PARTS;
const LOSSES: usize = 26 << PARTS;
/// New factors for a whole block take the place of others that have more than this loss in comparison.
const WORSE: f64 = 2.0;
/// It is an error if new values lose so much more because of others that are there.
const LOST: f64 = 100.0;
/// Autocorrelations can be so many times stronger than all others beside them.
const STRONGER: f64 = 4.0;

/// The values that numbers stand for.
#[derive(Clone)]
pub(crate) struct Symbols {
    /// In order. Behind them is one more, for everything that is not finite.
    pub values: Vec<f32>,
    /// How many of them are in front of each step from the first one to the last one. All steps are of the same size, and
    /// so many fit into 1.
    steps: Vec<u32>,
    in_one: f32,
    /// The mean square of what rounding does to numbers of some size.
    losses: Vec<f32>,
    /// Each scale from 1 to 1/4, and the inverse of its square.
    scales: [(f32, f32); SCALES],
}

impl Symbols {
    pub fn new(distribution: Distribution, bits: usize) -> Result<Symbols> {
        let mut values = distribution.values((1 << bits) - 1)?;
        let loss = |i: usize| {
            let middle = f32::from_bits((i as u32 + FIRST) << (23 - PARTS) | 1 << (22 - PARTS));
            let next = values.partition_point(|&value| value <= middle).min(values.len() - 1);
            (values[next] - values[next - 1]).powi(2) / 6.0
        };
        let losses = (0..LOSSES).map(loss).collect();
        let (count, largest) = ((values.len() * 4).min(1 << 16), values[values.len() - 1]);
        let in_one = count as f32 / (2.0 * largest);
        let step = |i: usize| values.partition_point(|&value| value <= i as f32 / in_one - largest) as u32;
        let steps = (0..=count).map(step).collect();
        values.push(f32::NAN);
        Ok(Symbols {
            values,
            steps,
            in_one,
            losses,
            scales: std::array::from_fn(|i| ((i as f32 / -4.0).exp2(), (i as f32 / 2.0).exp2())),
        })
    }

    fn largest(&self) -> f64 {
        self.values[self.values.len() - 2].into()
    }

    fn loss(&self, value: f32) -> f32 {
        let place = (value.to_bits() >> (23 - PARTS)).saturating_sub(FIRST) as usize;
        self.losses[place.min(LOSSES - 1)]
    }

    /// How much larger a factor should be with which these numbers just fit. They are not negative.
    fn scale(&self, numbers: impl Iterator<Item = f32>) -> f64 {
        let mut sums = [0.0; SCALES];
        for number in numbers.filter(|&number| number > 0.0) {
            for (sum, (scale, square)) in sums.iter_mut().zip(self.scales) {
                *sum += self.loss(number * scale) * square;
            }
        }
        let best = (0..SCALES).min_by(|&a, &b| sums[a].total_cmp(&sums[b]));
        f64::from(self.scales[best.unwrap_or(0)].0).recip()
    }

    /// The number that stands for a value which its factor has divided. `chance` has 32 random bits.
    fn number(&self, value: f64, chance: u32) -> u16 {
        let last = self.values.len() - 2;
        if !value.is_finite() {
            return last as u16 + 1;
        }
        // Factors have 32 bits, so that something can be a little outside.
        let value = (value as f32).clamp(self.values[0], self.values[last]);
        let step = ((value - self.values[0]) * self.in_one) as usize;
        // One more on both sides, because this is rounded as well.
        let start = self.steps[step.saturating_sub(1)] as usize;
        let end = self.steps[(step + 2).min(self.steps.len() - 1)] as usize;
        let near = &self.values[start..end];
        let next = (start + near.partition_point(|&other| other <= value)).clamp(1, last);
        let (below, above) = (self.values[next - 1], self.values[next]);
        let is_above = (chance >> 8) as f32 * (above - below) < (value - below) * (1 << 24) as f32;
        (next - 1 + usize::from(is_above)) as u16
    }
}

/// Numbers that look random, and are the same for everybody who begins with the same one (SplitMix64).
pub(crate) struct Chance(pub u64);

impl Chance {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let bits = (self.0 ^ self.0 >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let bits = (bits ^ bits >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        bits ^ bits >> 31
    }
}

/// `a / b`, or 0 where nobody has anything.
fn ratio(a: f64, b: f64) -> f64 {
    if a > 0.0 { a / b } else { 0.0 }
}

/// The visibilities of a block.
pub(crate) struct Visibilities<'a> {
    pub normalization: Normalization,
    pub channels: usize,
    pub polarizations: usize,
    /// Real and imaginary parts, of row after row.
    pub values: &'a [f32],
    /// For [`Normalization::Antennas`], how many antennas there are, and which ones each row has.
    pub antennas: usize,
    pub pairs: &'a [[usize; 2]],
}

impl Visibilities<'_> {
    fn width(&self) -> usize {
        self.channels * self.polarizations
    }

    fn rows(&self) -> usize {
        self.values.len() / (2 * self.width())
    }

    /// Real and imaginary parts of a row.
    fn row(&self, row: usize) -> &[[f32; 2]] {
        &self.values.as_chunks().0[row * self.width()..][..self.width()]
    }

    /// The larger part of each value in a row, or 0 where it is not finite.
    fn sizes(&self, row: usize) -> impl Iterator<Item = f64> + Clone {
        let size = |part: f32| if part.is_finite() { part.abs() } else { 0.0 };
        let row = self.row(row).iter();
        row.map(move |parts| f64::from(size(parts[0]).max(size(parts[1]))))
    }

    /// Real and imaginary parts of the values from one on, `step` of them apart.
    fn parts(&self, row: usize, from: usize, step: usize) -> impl Iterator<Item = f32> {
        let values = self.row(row)[from..].iter().step_by(step);
        values
            .flatten()
            .map(|part| if part.is_finite() { part.abs() } else { 0.0 })
    }

    /// How many factors are in front of those for rows or antennas.
    pub fn shared(&self) -> usize {
        match self.normalization {
            Normalization::WholeRows => 0,
            _ => self.width(),
        }
    }

    /// The factors of a row, for each polarization.
    fn of_row(&self, factors: &[f32], row: usize) -> impl Iterator<Item = f64> + Clone {
        let own = &factors[self.shared()..];
        (0..self.polarizations).map(move |p| match self.normalization {
            Normalization::Antennas => {
                let [a, b] = self.pairs[row].map(|antenna| f64::from(own[p * self.antennas + antenna]));
                a * b
            }
            Normalization::Rows => own[row * self.polarizations + p].into(),
            Normalization::WholeRows => own[row].into(),
        })
    }

    /// The factor of each value in a row.
    fn factors(&self, factors: &[f32], row: usize) -> impl Iterator<Item = f64> {
        let of_channels = factors[..self.shared()].iter().map(|&factor| f64::from(factor));
        let of_channels = of_channels.chain(std::iter::repeat(1.0));
        let of_row = self.of_row(factors, row).cycle();
        of_channels.zip(of_row).map(|(a, b)| a * b)
    }

    /// Factors for all rows, in the order of the file.
    pub fn fit(&self, symbols: &Symbols) -> Result<Vec<f32>> {
        if self.normalization == Normalization::Antennas {
            return self.fit_antennas(symbols);
        }
        let mut factors = self.fit_channels();
        factors.resize(factors.len() + self.rows() * self.of_each_row(), 0.0);
        self.fit_rows(symbols, &mut factors, 0..self.rows());
        Ok(factors)
    }

    fn of_each_row(&self) -> usize {
        match self.normalization {
            Normalization::Rows => self.polarizations,
            _ => 1,
        }
    }

    /// How strong each channel is, in comparison with the others of its rows.
    fn fit_channels(&self) -> Vec<f32> {
        let n = self.polarizations;
        let mut of_channels = vec![1.0; self.shared()];
        if of_channels.is_empty() {
            return Vec::new();
        }
        for _ in 0..2 {
            let mut all = vec![(0.0, 0u32); self.width()];
            for row in 0..self.rows() {
                let relative = self
                    .sizes(row)
                    .zip(&of_channels)
                    .map(|(size, &factor)| ratio(size, factor));
                let mut powers = vec![0.0; n];
                relative.enumerate().for_each(|(i, size)| powers[i % n] += size * size);
                let powers = powers.iter().map(|power| power / self.channels as f64).cycle();
                for ((all, size), power) in all.iter_mut().zip(self.sizes(row)).zip(powers) {
                    if size > 0.0 {
                        *all = (all.0 + size * size / power, all.1 + 1);
                    }
                }
            }
            of_channels = all
                .iter()
                .map(|&(power, count)| ratio(power, count.into()).sqrt())
                .collect();
        }
        of_channels.iter().map(|&factor| factor as f32).collect()
    }

    /// Choose the factors of these rows for those that the channels have. False if that cannot be done.
    fn fit_rows(&self, symbols: &Symbols, factors: &mut [f32], rows: impl Iterator<Item = usize>) -> bool {
        let (shared, each) = (self.shared(), self.of_each_row());
        let (of_channels, own) = factors.split_at_mut(shared);
        let channel = |i: usize| of_channels.get(i).map_or(1.0, |&factor| f64::from(factor));
        // If polarizations share a factor, all of them have a say.
        let n = if each == 1 { self.polarizations } else { 1 };
        let meets_all = |step: &usize| (2..=n).all(|part| n % part > 0 || !step.is_multiple_of(part));
        let step = (self.width() / each / (SAMPLE / 2)).max(1);
        let step = (step..).find(meets_all).unwrap_or(1) * each;
        for row in rows {
            let own = &mut own[row * each..][..each];
            let mut largest = vec![0f64; each];
            for (i, size) in self.sizes(row).enumerate() {
                if size > 0.0 && channel(i) == 0.0 {
                    return false;
                }
                largest[i % each] = largest[i % each].max(ratio(size, channel(i)));
            }
            for (p, (factor, largest)) in own.iter_mut().zip(largest).enumerate() {
                let least = largest / symbols.largest();
                let parts = self.parts(row, p, step).zip((p..).step_by(step).flat_map(|i| [i; 2]));
                let numbers = parts.map(|(part, i)| ratio(part.into(), least * channel(i)) as f32);
                *factor = (least * symbols.scale(numbers)) as f32;
            }
        }
        true
    }

    /// Factors for channels and antennas. Those of a pair of antennas are a product, as for noise.
    fn fit_antennas(&self, symbols: &Symbols) -> Result<Vec<f32>> {
        let (n, rows, width) = (self.polarizations, self.rows(), self.width());
        let is_auto = |row: &usize| self.pairs[*row][0] == self.pairs[*row][1];
        // Those of an antenna with itself are much stronger, and say nothing about the others.
        let crosses: Vec<usize> = (0..rows).filter(|row| !is_auto(row)).collect();
        let rows_to_fit = if crosses.is_empty() {
            (0..rows).collect()
        } else {
            crosses
        };
        let place = |antenna: usize, p: usize| p * self.antennas + antenna;
        let mut of_channels = vec![1.0; width];
        let mut powers = vec![1.0; n * self.antennas];
        let of_pair = |powers: &[f64], row: usize, p: usize| {
            let [a, b] = self.pairs[row].map(|antenna| powers[place(antenna, p)]);
            a * b
        };
        for _ in 0..2 {
            let mut of_rows = vec![0.0; rows * n];
            for &row in &rows_to_fit {
                for (i, (size, &factor)) in self.sizes(row).zip(&of_channels).enumerate() {
                    of_rows[row * n + i % n] += ratio(size, factor).powi(2) / self.channels as f64;
                }
            }
            for _ in 0..6 {
                let mut sums = vec![(0.0, 0.0); n * self.antennas];
                for &row in &rows_to_fit {
                    let [a, b] = self.pairs[row];
                    for p in (0..n).filter(|p| of_rows[row * n + p] > 0.0) {
                        for (one, other) in [(a, b), (b, a)] {
                            let (sum, power) = (&mut sums[place(one, p)], powers[place(other, p)]);
                            *sum = (sum.0 + of_rows[row * n + p] * power, sum.1 + power * power);
                        }
                    }
                }
                for (power, (sum, square)) in powers.iter_mut().zip(sums) {
                    *power = (*power * ratio(sum, square)).sqrt();
                }
            }
            let mut sums = vec![(0.0, 0u32); width];
            for &row in &rows_to_fit {
                for (i, (sum, size)) in sums
                    .iter_mut()
                    .zip(self.sizes(row))
                    .enumerate()
                    .filter(|one| one.1.1 > 0.0)
                {
                    *sum = (sum.0 + size * size / of_pair(&powers, row, i % n), sum.1 + 1);
                }
            }
            of_channels = sums
                .iter()
                .map(|&(power, count)| ratio(power, count.into()).sqrt())
                .collect();
        }
        for row in (0..rows).filter(is_auto) {
            let mut largest = vec![0f64; n];
            self.sizes(row)
                .enumerate()
                .for_each(|(i, size)| largest[i % n] = largest[i % n].max(size));
            for (p, largest) in largest.into_iter().enumerate() {
                let power = &mut powers[place(self.pairs[row][0], p)];
                // Without any other antenna, it is as strong as it is.
                if *power == 0.0 && largest > 0.0 {
                    *power = 1.0;
                }
            }
        }
        // From here on, everything has to be in its range.
        let mut antennas: Vec<f64> = powers.iter().map(|power| power.sqrt()).collect();
        let largest = |antennas: &[f64], rows: &mut dyn Iterator<Item = usize>| {
            let mut all = vec![0f64; width];
            for row in rows {
                for (i, (all, size)) in all.iter_mut().zip(self.sizes(row)).enumerate() {
                    *all = all.max(ratio(size, of_pair(antennas, row, i % n) * symbols.largest()));
                }
            }
            all
        };
        of_channels = largest(&antennas, &mut rows_to_fit.iter().copied());
        let mut of_rows = vec![0f64; rows * n];
        for &row in &rows_to_fit {
            for (i, (size, &factor)) in self.sizes(row).zip(&of_channels).enumerate() {
                of_rows[row * n + i % n] = of_rows[row * n + i % n].max(ratio(size, factor * symbols.largest()));
            }
        }
        let mut of_antenna = vec![Vec::new(); self.antennas];
        for &row in &rows_to_fit {
            let [a, b] = self.pairs[row];
            of_antenna[a].push(row);
            if a != b {
                of_antenna[b].push(row);
            }
        }
        for (antenna, rows) in of_antenna.iter().enumerate() {
            for p in 0..n {
                let room = |&row: &usize| {
                    let used = ratio(of_rows[row * n + p], of_pair(&antennas, row, p));
                    if is_auto(&row) { used.sqrt() } else { used }
                };
                let used = rows.iter().map(room).fold(0.0, f64::max);
                if used > 0.0 {
                    antennas[place(antenna, p)] *= used;
                }
            }
        }
        of_channels = largest(&antennas, &mut rows_to_fit.iter().copied());
        let step = rows_to_fit.len().div_ceil(SAMPLE);
        for (i, factor) in of_channels.iter_mut().enumerate() {
            let numbers = rows_to_fit.iter().step_by(step).flat_map(|&row| {
                let least = *factor * of_pair(&antennas, row, i % n);
                let parts = self.parts(row, i, width);
                parts.map(move |part| ratio(part.into(), least) as f32)
            });
            *factor *= symbols.scale(numbers);
        }
        for (factor, needed) in of_channels.iter_mut().zip(largest(&antennas, &mut (0..rows))) {
            if needed > *factor * STRONGER {
                return Err(argument!(
                    "the correlations of an antenna with itself are {:.0} times too strong for the normalization AF, which \
                     would lose either these or all others. Leave them out, or choose RF",
                    needed / *factor
                ));
            }
            *factor = factor.max(needed);
        }
        Ok(of_channels
            .into_iter()
            .chain(antennas)
            .map(|factor| factor as f32)
            .collect())
    }

    /// Factors that leave all rows but these as they are, with the ones that the block has. Nothing if they are bad for the
    /// new values, in comparison with the `best` ones.
    pub fn keep(&self, symbols: &Symbols, old: &[f32], best: &[f32], rows: &[usize]) -> Option<Vec<f32>> {
        let mut factors = old.to_vec();
        if self.normalization != Normalization::Antennas {
            if !self.fit_rows(symbols, &mut factors, rows.iter().copied()) {
                return None;
            }
        } else {
            let fits = |&row: &usize| {
                let mut both = self.sizes(row).zip(self.factors(&factors, row));
                both.all(|(size, factor)| size <= factor * symbols.largest() * 1.000_001)
            };
            if !rows.iter().all(fits) {
                return None;
            }
        }
        (self.loss(symbols, &factors, rows) <= WORSE * self.loss(symbols, best, rows)).then_some(factors)
    }

    /// What rounding does to these rows with some factors.
    fn loss(&self, symbols: &Symbols, factors: &[f32], rows: &[usize]) -> f64 {
        let step = (rows.len() * self.width()).div_ceil(1 << 12).max(1);
        let of_row = |&row: &usize| {
            let both = self.sizes(row).zip(self.factors(factors, row)).step_by(step);
            let both = both.filter(|&(size, factor)| size > 0.0 && factor > 0.0);
            both.map(|(size, factor)| f64::from(symbols.loss((size / factor) as f32)) * factor * factor)
                .sum::<f64>()
        };
        rows.iter().map(of_row).sum()
    }

    /// Whether these rows would be much better off without the others, which have factors of antennas in common with them.
    pub fn are_lost(&self, symbols: &Symbols, factors: &[f32], rows: &[usize]) -> Result<bool> {
        if self.normalization != Normalization::Antennas {
            return Ok(false);
        }
        let pairs: Vec<_> = rows.iter().map(|&row| self.pairs[row]).collect();
        let values: Vec<f32> = rows
            .iter()
            .flat_map(|&row| self.row(row).as_flattened())
            .copied()
            .collect();
        let alone = Visibilities {
            values: &values,
            pairs: &pairs,
            ..*self
        };
        let every: Vec<usize> = (0..rows.len()).collect();
        let best = alone.loss(symbols, &alone.fit(symbols)?, &every);
        Ok(self.loss(symbols, factors, rows) > LOST * best)
    }

    /// The numbers of a row.
    pub fn numbers(&self, symbols: &Symbols, factors: &[f32], row: usize, chance: &mut Chance, out: &mut [u16]) {
        let values = self.row(row).iter().zip(self.factors(factors, row));
        for ((parts, factor), out) in values.zip(out.as_chunks_mut::<2>().0) {
            let chance = chance.next();
            // Where a factor is 0, everything is, or not a number.
            let inverse = if factor > 0.0 { factor.recip() } else { 0.0 };
            let [re, im] = parts.map(|part| f64::from(part) * inverse);
            *out = [
                symbols.number(re, chance as u32),
                symbols.number(im, (chance >> 32) as u32),
            ];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_becomes_one_of_its_neighbours_and_the_mean_is_right() {
        for bits in [2, 3, 4, 8, 12, 16] {
            let symbols = Symbols::new(Distribution::TruncatedGaussian { end: 2.5 }, bits).unwrap();
            let count = symbols.values.len() - 1;
            let (values, largest) = (&symbols.values[..count], symbols.largest());
            for i in 0..1000 {
                let value = (f64::from(i) / 499.5 - 1.0) * largest;
                let mut chance = Chance(i as u64);
                let mut sum = 0.0;
                let mut distance = 0.0;
                for _ in 0..256 {
                    let number = symbols.number(value, chance.next() as u32) as usize;
                    let next = values
                        .partition_point(|&other| other <= value as f32)
                        .clamp(1, count - 1);
                    assert!(
                        number == next || number == next - 1,
                        "{bits} bits: {value} became {number}"
                    );
                    sum += f64::from(values[number]);
                    distance = f64::from(values[next] - values[next - 1]);
                }
                // The mean of 256 is off by a 32nd part of the distance at most, times 6 for the rarest cases.
                assert!(
                    (sum / 256.0 - value).abs() <= distance * 6.0 / 32.0 + 1e-6,
                    "{bits} bits: {value}"
                );
            }
            // What is a number of the table stays that number, and what is none becomes the last one.
            for (i, &value) in values.iter().enumerate() {
                assert_eq!(symbols.number(value.into(), u32::MAX) as usize, i);
            }
            assert_eq!(symbols.number(f64::NAN, 0) as usize, count);
            assert_eq!(symbols.number(1e9, 0) as usize, count - 1);
        }
    }
}
