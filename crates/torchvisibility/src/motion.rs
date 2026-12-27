//! Where in the sky something is that moves, such as a planet.

use std::f64::consts::PI;
use std::sync::Arc;

use bolide_base::{Error, Result};

use crate::error::damaged;

/// How the direction of a field changes. All times are in seconds since the Modified Julian Date 0.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Motion {
    /// The file has a direction for each of its times, and for no others.
    Each(Directions),
    /// Radians per second to the power of 1, 2 and so on, from this time on.
    Rates { start: f64, rates: Vec<[f64; 2]> },
    /// The way of something in the sky, and how far beside it the telescope looks.
    Beside { path: Arc<Ephemeris>, offset: [f64; 2] },
    /// The file should say it, but something is wrong with that.
    Unknown(Error),
}

/// In the order of the times.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Directions {
    times: Vec<f64>,
    angles: Vec<[f64; 2]>,
}

/// Positions at some times, in the order of these. Between them, everything moves along straight lines.
#[derive(Debug, PartialEq)]
pub(crate) struct Ephemeris {
    times: Vec<f64>,
    positions: Vec<[f64; 3]>,
}

impl Motion {
    /// The direction of something that is at `first` where its motion starts.
    pub fn at(&self, first: [f64; 2], time: f64) -> Result<[f64; 2]> {
        match self {
            Motion::Each(directions) => directions.at(time),
            Motion::Rates { start, rates } => {
                let (mut angles, mut factor) = (first, 1.0);
                for rate in rates {
                    factor *= time - start;
                    angles = [angles[0] + factor * rate[0], angles[1] + factor * rate[1]];
                }
                Ok(angles)
            }
            Motion::Beside { path, offset } => Ok(beside(path.at(time)?, *offset)),
            Motion::Unknown(error) => Err(error.clone()),
        }
    }
}

impl Directions {
    /// Several directions for one time have to be the same.
    pub fn new(mut all: Vec<(f64, [f64; 2])>) -> Option<Directions> {
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        all.dedup_by(|a, b| a == b);
        let is_known = all.windows(2).all(|two| two[0].0 < two[1].0);
        is_known.then(|| {
            let (times, angles) = all.into_iter().unzip();
            Directions { times, angles }
        })
    }

    /// Those of both, unless they contradict each other.
    pub fn and(&self, other: &Directions) -> Option<Directions> {
        if self == other {
            return Some(self.clone());
        }
        let all = |some: &Directions| {
            let all = some.times.iter().copied().zip(some.angles.iter().copied());
            all.collect::<Vec<_>>()
        };
        Directions::new([all(self), all(other)].concat())
    }

    fn at(&self, time: f64) -> Result<[f64; 2]> {
        let place = self.times.binary_search_by(|other| other.total_cmp(&time));
        let place = place.map_err(|_| damaged!("there is no direction for the time {time}"))?;
        Ok(self.angles[place])
    }
}

impl Ephemeris {
    /// From times, directions in radians, and distances in any unit.
    pub fn new(times: Vec<f64>, directions: &[[f64; 2]], distances: &[f64]) -> Result<Ephemeris> {
        let is_right = times.len() == directions.len()
            && times.len() == distances.len()
            && times.iter().all(|time| time.is_finite())
            && times.windows(2).all(|two| two[0] < two[1])
            && distances.iter().all(|&distance| distance > 0.0);
        if !is_right {
            return Err(damaged!("the times or distances of an ephemeris make no sense"));
        }
        let position = |(angles, distance): (&[f64; 2], &f64)| point(*angles).map(|axis| axis * distance);
        Ok(Ephemeris {
            times,
            positions: directions.iter().zip(distances).map(position).collect(),
        })
    }

    fn at(&self, time: f64) -> Result<[f64; 2]> {
        let after = self.times.partition_point(|&other| other <= time);
        // The last time is still part of the way.
        let before = match after {
            n if n > 0 && self.times[n - 1] == time => return Ok(angles(self.positions[n - 1])),
            n if n > 0 && n < self.times.len() => n - 1,
            _ => return Err(damaged!("the ephemeris does not reach the time {time}")),
        };
        let part = (time - self.times[before]) / (self.times[after] - self.times[before]);
        let (from, to) = (self.positions[before], self.positions[after]);
        Ok(angles(std::array::from_fn(|axis| {
            from[axis] * (1.0 - part) + to[axis] * part
        })))
    }
}

fn point([longitude, latitude]: [f64; 2]) -> [f64; 3] {
    let from_axis = latitude.cos();
    [from_axis * longitude.cos(), from_axis * longitude.sin(), latitude.sin()]
}

fn angles([x, y, z]: [f64; 3]) -> [f64; 2] {
    [y.atan2(x), z.atan2(x.hypot(y))]
}

/// What lies beside a direction. The offset is true, as on a sphere that is turned until its longitude and latitude 0 are
/// at this direction. So near the poles, a small one is a large change of the longitude.
fn beside([longitude, latitude]: [f64; 2], offset: [f64; 2]) -> [f64; 2] {
    if offset == [0.0; 2] {
        return [longitude, latitude];
    }
    let [x, y, z] = point(offset);
    let (sin, cos) = latitude.sin_cos();
    let [around, latitude] = angles([x * cos - z * sin, y, x * sin + z * cos]);
    let longitude = longitude + around;
    // From minus to plus half a turn, as all others.
    let turns = ((longitude + PI) / (2.0 * PI)).floor();
    [longitude - 2.0 * PI * turns, latitude]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_close(a: [f64; 2], b: [f64; 2]) -> bool {
        (a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12
    }

    #[test]
    fn beside_a_direction() {
        assert!(is_close(beside([1.0, 0.0], [0.1, 0.2]), [1.1, 0.2]));
        assert!(is_close(beside([1.0, 0.5], [0.0, 0.2]), [1.0, 0.7]));
        // Over the pole and down on the other side.
        assert!(is_close(beside([1.0, 1.5], [0.0, 0.2]), [1.0 - PI, PI - 1.7]));
        assert!(is_close(beside([3.1, 0.0], [0.1, 0.0]), [3.2 - 2.0 * PI, 0.0]));
        let [longitude, _] = beside([0.0, 1.0], [1e-6, 0.0]);
        assert!((longitude * 1.0_f64.cos() - 1e-6).abs() < 1e-12);
    }

    #[test]
    fn along_a_path() -> Result<()> {
        let path = Ephemeris::new(vec![10.0, 20.0], &[[3.1, 0.1], [-3.1, 0.1]], &[1.0, 1.0])?;
        assert!(is_close(path.at(10.0)?, [3.1, 0.1]));
        assert!(is_close(path.at(20.0)?, [-3.1, 0.1]));
        assert!((path.at(15.0)?[0].abs() - PI).abs() < 1e-12);
        for time in [9.9, 20.1, f64::NAN] {
            assert!(path.at(time).is_err());
        }
        assert!(Ephemeris::new(vec![], &[], &[])?.at(0.0).is_err());
        assert!(Ephemeris::new(vec![20.0, 10.0], &[[0.0; 2]; 2], &[1.0; 2]).is_err());
        assert!(Ephemeris::new(vec![10.0], &[[0.0; 2]], &[f64::NAN]).is_err());
        Ok(())
    }

    #[test]
    fn with_rates() -> Result<()> {
        let motion = Motion::Rates {
            start: 100.0,
            rates: vec![[0.01, 0.0], [0.001, -0.002]],
        };
        assert!(is_close(motion.at([1.0, 0.5], 110.0)?, [1.2, 0.3]));
        Ok(())
    }

    #[test]
    fn directions_of_several_parts() {
        let some = |all: &[(f64, [f64; 2])]| Directions::new(all.to_vec());
        let (a, b) = ((1.0, [0.1, 0.2]), (2.0, [0.3, 0.4]));
        let (first, both) = (some(&[a]).unwrap(), some(&[b, a, b]).unwrap());
        assert_eq!(first.and(&some(&[b]).unwrap()), Some(both.clone()));
        assert_eq!(both.and(&first), Some(both.clone()));
        assert_eq!(first.and(&some(&[(1.0, [0.1, 0.3])]).unwrap()), None);
        assert_eq!(both.at(2.0).ok(), Some([0.3, 0.4]));
        assert!(both.at(1.5).is_err());
    }
}
