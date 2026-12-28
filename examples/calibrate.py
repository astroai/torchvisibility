"""Find how much each antenna turns and stretches what it measures, from a source that is a point.

    python examples/calibrate.py observation.ms --field 0

Antennas and their amplifiers change the visibility of each baseline to g1 * V * conj(g2). A calibrator is a bright point
in the centre of the field, so V is the same everywhere, and all differences come from the gains g. This finds them with
JAX, for each channel and polarization at once: with all other gains given, the best one for an antenna is an average.
"""

import argparse
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import torchvisibility as tv


@partial(jax.jit, static_argnames=("antennas", "steps"))
def solve(vis, weights, antenna1, antenna2, antennas, steps=60):
    """The gains with the shape (antennas, channels, polarizations), for a source with the flux 1."""
    # Every visibility counts for both of its antennas.
    vis = jnp.concatenate([vis, vis.conj()])
    weights = jnp.concatenate([weights, weights])
    mine, other = jnp.concatenate([antenna1, antenna2]), jnp.concatenate([antenna2, antenna1])

    def improve(gains, _):
        others = gains[other]
        above = jax.ops.segment_sum(weights * vis * others, mine, antennas)
        below = jax.ops.segment_sum(weights * abs(others) ** 2, mine, antennas)
        found = jnp.where(below > 0, above / jnp.where(below > 0, below, 1), 0)
        # Halfway there, because all antennas move at the same time.
        return (gains + found) / 2, None

    start = jnp.ones((antennas, *vis.shape[1:]), vis.dtype)
    gains, _ = jax.lax.scan(improve, start, length=steps)
    # Nobody can measure the phase of all of them together.
    first = gains[jnp.argmax(jnp.abs(gains[..., 0, 0]))]
    return gains * jnp.where(first == 0, 1, first.conj() / jnp.where(first == 0, 1, abs(first)))


def calibrate(observation, field=0, part=0, seconds=600):
    """The gains of all antennas during the first minutes for which the telescope looked at this field."""
    part = observation.parts[part]
    # Only polarizations that measure intensity have the same gain twice.
    names = [name for name in part.polarizations if name in ("XX", "YY", "RR", "LL")]
    about = part.read(quantities=["field", "time", "antenna1", "antenna2"], library="numpy")
    is_mine = (about["field"] == field) & (about["antenna1"] != about["antenna2"])
    if not is_mine.any():
        raise ValueError(f"no baseline looks at the field {field}")
    is_mine &= about["time"] < about["time"][is_mine].min() + seconds
    found = part.read(is_mine, polarizations=names, quantities=["vis", "flags", "weights"])
    weights = jnp.where(found["flags"], 0, found["weights"])
    pair = (jnp.asarray(about[name][is_mine]) for name in ("antenna1", "antenna2"))
    return names, solve(jnp.nan_to_num(found["vis"]), weights, *pair, len(observation.antenna_names))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("observation")
    parser.add_argument("--part", type=int, default=0, help="which frequencies")
    parser.add_argument("--field", type=int, default=0, help="the place of the calibrator in observation.field_names")
    options = parser.parse_args()

    observation = tv.open(options.observation, "jax")
    names, gains = calibrate(observation, options.field, options.part)
    middle = np.asarray(gains[:, gains.shape[1] // 2])
    print("antenna " + "".join(f"{name:>18}" for name in names))
    for antenna, row in zip(observation.antenna_names, middle):
        if row.any():
            print(f"{antenna:8}" + "".join(f"{abs(g):10.4f} {np.degrees(np.angle(g)):6.1f}°" for g in row))


if __name__ == "__main__":
    main()
