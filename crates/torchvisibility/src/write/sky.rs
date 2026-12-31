//! Where in the sky something seems to be, for files that want to know it.
//!
//! The axis of the Earth moves, and the telescope moves with the Earth. What is here is right to 0.1 seconds of arc, which
//! is less than what nobody can tell without tables of measurements: how the Earth wobbles around its axis.

use std::f64::consts::{PI, TAU};

use crate::uvh5::{DAY, EARTH};

/// Radians.
const ARCSECOND: f64 = PI / 648_000.0;
/// The Modified Julian Date of the epoch J2000, from which all formulas count.
const J2000: f64 = 51544.5;
/// Seconds of the clock TT more than UTC. A minute makes no difference.
const TT: f64 = 69.184;
/// The largest terms of the nutation IAU 2000A. How often each of five angles is in it, and how much it changes the
/// longitude and the obliquity, in thousandths of a second of arc. The rest is less than 0.05 seconds of arc.
const NUTATION: [([f64; 5], [f64; 2]); 13] = [
    ([0.0, 0.0, 0.0, 0.0, 1.0], [-17206.4, 9205.2]),
    ([-2.0, 0.0, 0.0, 2.0, 2.0], [-1317.1, 573.0]),
    ([0.0, 0.0, 0.0, 2.0, 2.0], [-227.6, 97.8]),
    ([0.0, 0.0, 0.0, 0.0, 2.0], [207.5, -89.7]),
    ([0.0, 1.0, 0.0, 0.0, 0.0], [147.6, 7.4]),
    ([0.0, 0.0, 1.0, 0.0, 0.0], [71.1, -0.7]),
    ([-2.0, 1.0, 0.0, 2.0, 2.0], [-51.7, 22.4]),
    ([0.0, 0.0, 0.0, 2.0, 1.0], [-38.7, 20.1]),
    ([0.0, 0.0, 1.0, 2.0, 2.0], [-30.1, 12.9]),
    ([-2.0, -1.0, 0.0, 2.0, 2.0], [21.6, -9.6]),
    ([-2.0, 0.0, 1.0, 0.0, 0.0], [-15.7, 0.0]),
    ([-2.0, 0.0, 0.0, 2.0, 1.0], [12.8, -6.9]),
    ([0.0, 0.0, -1.0, 2.0, 2.0], [12.3, -5.3]),
];

/// The name of directions that are right for the year 1950. Those of the ICRS and of J2000 are the same here, because
/// they are only 0.02 seconds of arc apart.
pub const B1950: &str = "B1950";
/// What such directions still have in them of the way of light to a moving Earth, and how to turn the rest to the axes of
/// J2000.
const OLD_WAY: Vector = [-1.625_57e-6, -0.319_19e-6, -0.138_43e-6];
const OLD_AXES: [Vector; 3] = [
    [0.999_925_679_5, -0.011_181_483_2, -0.004_859_003_8],
    [0.011_181_483_2, 0.999_937_484_9, -0.000_027_162_6],
    [0.004_859_003_8, -0.000_027_170_3, 0.999_988_194_6],
];

type Vector = [f64; 3];

/// The sky at a time, above a place on the Earth.
pub struct Sky {
    /// Turns directions of the ICRS to the equator and the equinox of this time.
    turn: [Vector; 3],
    /// Of the telescope, as a part of that of light, and along these axes.
    velocity: Vector,
    /// The hour angle of the equinox where the longitude is zero. It is right to the difference between UT1 and UTC, which
    /// is less than a second.
    pub sidereal: f64,
}

impl Sky {
    /// `time` is in seconds since the Modified Julian Date 0, and `place` in metres from the centre of the Earth.
    pub fn new(time: f64, place: Vector) -> Sky {
        let days = time / DAY - J2000;
        let t = (days + TT / DAY) / 36525.0;
        let degrees = |start: f64, rate: f64| (start + rate * t).rem_euclid(360.0).to_radians();
        // Of the Moon from the Sun, of the Sun and the Moon in their ellipses, of the Moon from its node, and of the node.
        let angles = [
            degrees(297.850_36, 445_267.111_480),
            degrees(357.527_72, 35_999.050_340),
            degrees(134.962_98, 477_198.867_398),
            degrees(93.271_91, 483_202.017_538),
            degrees(125.044_52, -1_934.136_261),
        ];
        let mut nutation = [0.0; 2];
        for (counts, [longitude, obliquity]) in NUTATION {
            let angle: f64 = counts.iter().zip(angles).map(|(count, angle)| count * angle).sum();
            nutation[0] += longitude * 1e-3 * angle.sin() * ARCSECOND;
            nutation[1] += obliquity * 1e-3 * angle.cos() * ARCSECOND;
        }
        // The precession IAU 2006 as four angles, which also turn the axes of the ICRS to those of the epoch J2000.
        let arcseconds = |terms: [f64; 4]| terms.iter().rev().fold(0.0, |sum, term| sum * t + term) * ARCSECOND;
        let obliquity = arcseconds([84_381.406, -46.836_769, -0.000_183_1, 0.002_003_4]);
        let turns = [
            around_x(-(obliquity + nutation[1])),
            around_z(-(arcseconds([-0.041_775, 5_038.481_484, 1.558_417_5, -0.000_185_2]) + nutation[0])),
            around_x(arcseconds([84_381.412_819, -46.811_016, 0.051_126_8, 0.000_532_9])),
            around_z(arcseconds([-0.052_928, 10.556_378, 0.493_204_4, -0.000_312_4])),
        ];
        let [last, rest @ ..] = turns;
        let turn = rest.into_iter().fold(last, times);
        let turns = 0.779_057_273_264 + 1.002_737_811_911_354_5 * days;
        let sidereal = turns.fract() * TAU
            + arcseconds([0.014_506, 4_612.156_534, 1.391_581_7, 0.0])
            + nutation[0] * obliquity.cos();
        // The way of the Earth around the Sun is an ellipse. The longitude is that of the Sun as we see it.
        let eccentricity = 0.016_708_634 - 0.000_042_037 * t;
        let anomaly = angles[1];
        let longitude = degrees(280.466_46, 36_000.769_83);
        let perigee = longitude - anomaly;
        let longitude =
            longitude + 2.0 * eccentricity * anomaly.sin() + 1.25 * eccentricity.powi(2) * (2.0 * anomaly).sin();
        let speed = 20.495_52 * ARCSECOND;
        let along = speed * (longitude.sin() + eccentricity * perigee.sin());
        let across = -speed * (longitude.cos() + eccentricity * perigee.cos());
        // And the Earth turns, with so many radians in the time in which light goes one metre.
        let spin = 7.292_115e-5 / 299_792_458.0;
        let place = times_vector(&around_z(-sidereal), place);
        let velocity = [
            along - spin * place[1],
            across * obliquity.cos() + spin * place[0],
            across * obliquity.sin(),
        ];
        Sky {
            turn,
            velocity,
            sidereal,
        }
    }

    /// Where something with this direction seems to be: its angles from the equinox and the equator of this time. Then the
    /// angle from the north of its frame to the north of this time, positive to the west.
    pub fn apparent(&self, direction: [f64; 2], frame: &str) -> ([f64; 2], f64) {
        let mut axes_there = axes(direction);
        if frame == B1950 {
            let [_, _, away] = &mut axes_there;
            let along: f64 = away.iter().zip(OLD_WAY).map(|(a, b)| a * b).sum();
            *away = std::array::from_fn(|axis| away[axis] * (1.0 + along) - OLD_WAY[axis]);
            axes_there = axes_there.map(|axis| times_vector(&OLD_AXES, axis));
        }
        let [east, north, away] = axes_there.map(|axis| times_vector(&self.turn, axis));
        let [x, y, z]: Vector = std::array::from_fn(|axis| away[axis] + self.velocity[axis]);
        let seen = [y.atan2(x).rem_euclid(TAU), z.atan2(x.hypot(y))];
        let [_, own_north, _] = axes(seen);
        let along = |axis: Vector| axis.iter().zip(own_north).map(|(a, b)| a * b).sum::<f64>();
        (seen, -along(east).atan2(along(north)))
    }
}

/// Of a direction: to its east, to its north, and to itself.
fn axes([longitude, latitude]: [f64; 2]) -> [Vector; 3] {
    let ((sin, cos), (up, out)) = (longitude.sin_cos(), latitude.sin_cos());
    [
        [-sin, cos, 0.0],
        [-up * cos, -up * sin, out],
        [out * cos, out * sin, up],
    ]
}

/// Turn the axes around the first one.
fn around_x(angle: f64) -> [Vector; 3] {
    let (sin, cos) = angle.sin_cos();
    [[1.0, 0.0, 0.0], [0.0, cos, sin], [0.0, -sin, cos]]
}

fn around_z(angle: f64) -> [Vector; 3] {
    let (sin, cos) = angle.sin_cos();
    [[cos, sin, 0.0], [-sin, cos, 0.0], [0.0, 0.0, 1.0]]
}

fn times(a: [Vector; 3], b: [Vector; 3]) -> [Vector; 3] {
    a.map(|row| std::array::from_fn(|i| (0..3).map(|k| row[k] * b[k][i]).sum()))
}

fn times_vector(a: &[Vector; 3], b: Vector) -> Vector {
    a.map(|row| row.iter().zip(b).map(|(a, b)| a * b).sum())
}

/// The latitude and the longitude in radians, and the metres above the ellipsoid WGS84.
pub fn geodetic(place: Vector) -> [f64; 3] {
    let (radius, flattening) = EARTH;
    let squared = flattening * (2.0 - flattening);
    let [x, y, z] = place;
    let from_axis = x.hypot(y);
    let mut latitude = z.atan2(from_axis * (1.0 - squared));
    // Every round makes the difference some hundred times smaller.
    for _ in 0..10 {
        let normal = radius / (1.0 - squared * latitude.sin().powi(2)).sqrt();
        latitude = (z + squared * normal * latitude.sin()).atan2(from_axis);
    }
    let (sin, cos) = latitude.sin_cos();
    let altitude = from_axis * cos + z * sin - radius * (1.0 - squared * sin * sin).sqrt();
    [latitude, y.atan2(x), altitude]
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLACE: Vector = [-1_601_185.4, -5_041_977.5, 3_554_875.9];

    /// ERFA has these numbers, from `apco13` without anything about the wobble of the Earth.
    #[test]
    fn directions_are_those_of_erfa() {
        let known = [
            (
                51544.5,
                [1.0, 0.5],
                [1.000_018_290_7, 0.499_988_553_1],
                3.181e-5,
                4.894_899_323,
            ),
            (
                55000.25,
                [4.0, -0.7],
                [4.002_873_047_2, -0.700_674_192_1],
                -9.8639e-4,
                6.224_107_064,
            ),
            (
                60676.7,
                [0.1, 1.2],
                [0.106_107_524_0, 1.202_510_932_7],
                5.5433e-4,
                6.171_302_372,
            ),
            (
                46000.1,
                [5.5, 0.05],
                [5.496_600_780_4, 0.048_954_769_2],
                1.049_22e-3,
                1.250_237_058,
            ),
            (
                66000.9,
                [2.7, -1.4],
                [2.698_687_751_2, -1.403_485_310_6],
                1.028_488e-2,
                4.771_192_935,
            ),
        ];
        for (day, direction, wanted, angle, sidereal) in known {
            let sky = Sky::new(day * DAY, PLACE);
            let (found, turned) = sky.apparent(direction, "ICRS");
            let across = (found[0] - wanted[0]) * wanted[1].cos();
            assert!(across.hypot(found[1] - wanted[1]) < 0.1 * ARCSECOND, "{day}: {found:?}");
            assert!((turned - angle).abs() < 3e-6, "{day}: {turned}");
            assert!(
                (sky.sidereal.rem_euclid(TAU) - sidereal).abs() < 0.1 * ARCSECOND,
                "{day}: {}",
                sky.sidereal
            );
        }
    }

    #[test]
    fn places_have_their_latitudes() {
        let [latitude, longitude, altitude] = geodetic(PLACE);
        assert!((latitude - 0.594_787_504_835_637).abs() < 1e-14);
        assert!((longitude + 1.878_294_267_134_323_7).abs() < 1e-14);
        assert!((altitude - 2_114.878_710_788_646).abs() < 1e-7);
        let [latitude, _, altitude] = geodetic([0.0, 0.0, EARTH.0]);
        assert!(latitude == PI / 2.0 && (altitude - EARTH.0 * EARTH.1).abs() < 1e-7);
    }
}
