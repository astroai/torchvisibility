"""The examples do what they say, with real observations and with sources that we know."""

import importlib.util
import itertools
import pathlib
import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torchvisibility as tv
from test_ms2 import make

EXAMPLES = pathlib.Path(__file__).parent.parent / "examples"
SPEED_OF_LIGHT = 299792458.0
ARCSECOND = np.pi / 180 / 3600


def example(name):
    about = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(about)
    # Processes that load data look for the classes of an example by its name.
    sys.modules[name] = module
    about.loader.exec_module(module)
    return module


def run(name, *arguments):
    """The same as somebody does it, with everything that it prints."""
    command = [sys.executable, EXAMPLES / f"{name}.py", *map(str, arguments)]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def visibilities(uvw, frequencies, flux, east, north, sign=1):
    """A source in this direction, by the formula of docs/conventions.md."""
    direction = np.array([east, north, np.sqrt(1 - east**2 - north**2) - 1])
    waves = (uvw @ direction)[:, None] * frequencies / SPEED_OF_LIGHT
    return flux * np.exp(sign * 2j * np.pi * waves)


def test_a_source_in_an_image(tmp_path):
    rows, channels = 3000, 4
    uvw = np.random.default_rng(1).normal(size=(rows, 3)) * [400, 400, 50]
    # Twice as bright in one polarization. The sum of both has the average.
    vis = visibilities(uvw, 1e9 + 1e6 * np.arange(channels), 1.5, 80 * ARCSECOND, -130 * ARCSECOND)
    make(
        tmp_path / "a.ms",
        rows=rows,
        channels=channels,
        UVW=uvw,
        DATA=np.stack([vis, 2 * vis], 2).astype("c8"),
        WEIGHT=np.ones((rows, 2), "f4"),
        FIELD_ID=np.zeros(rows, "i4"),
    )
    part = tv.open(tmp_path / "a.ms").parts[0]
    image, cell = example("image").dirty_image(part, field=0, pixels=256, cell=10 * ARCSECOND)
    assert cell == 10 * ARCSECOND
    assert divmod(int(image.argmax()), 256) == (128 - 13, 128 - 8)
    assert image.max().item() == pytest.approx(2.25, rel=0.05)
    assert image.abs().median() < 0.1
    printed = run("image", tmp_path / "a.ms", "--field", 0, "--cell", 10)
    assert "-130 north and 80 east of the centre" in printed


@pytest.mark.parametrize("observation", ["twhya_selfcal_lsrk_5chans.ps.zarr"], indirect=True)
def test_an_image_of_a_star(observation):
    """The telescope looked at the young star TW Hydrae, and its disk is what is brightest."""
    image, cell = example("image").dirty_image(tv.open(observation).parts[0], pixels=256)
    north, east = divmod(int(image.argmax()), 256)
    assert np.hypot(north - 128, east - 128) * cell < 0.6 * ARCSECOND
    assert image.max() > 10 * image.std()


@pytest.mark.parametrize("observation", ["Antennae_North.cal.lsrk.split.ms"], indirect=True)
def test_two_pointings_see_the_same_sky(observation):
    """The sign of the phases in docs/conventions.md is right for real files: with the other one, the same clouds would be
    at other places when the telescope looks a little beside them."""
    ours = tv.open(observation, library="numpy")
    part, directions = ours.parts[0], ours.field_directions
    data = part.read(quantities=["vis", "flags", "uvw", "field"])
    vis = np.where(data["flags"], 0, data["vis"]).sum((1, 2))
    uvw = data["uvw"] * part.frequencies.mean() / SPEED_OF_LIGHT
    center, side = directions.mean(0), np.arange(-20, 20) * 0.6 * ARCSECOND
    longitude, latitude = (all.ravel() for all in np.meshgrid(center[0] + side / np.cos(center[1]), center[1] + side))

    def image(field, sign):
        away, height = longitude - directions[field, 0], directions[field, 1]
        east = np.cos(latitude) * np.sin(away)
        north = np.sin(latitude) * np.cos(height) - np.cos(latitude) * np.sin(height) * np.cos(away)
        mine = data["field"] == field
        waves = uvw[mine, :1] * east + uvw[mine, 1:2] * north
        # Each antenna has 18 arcseconds of the sky in view.
        view = np.exp(-4 * np.log(2) * (east**2 + north**2) / (18 * ARCSECOND) ** 2)
        return (vis[mine] @ np.exp(-sign * 2j * np.pi * waves)).real * view

    def likeness(sign):
        images = [image(field, sign) for field in range(len(directions))]
        return min(np.corrcoef(a, b)[0, 1] for a, b in itertools.combinations(images, 2))

    assert likeness(1) > 0.5 and likeness(-1) < 0


@pytest.mark.parametrize("observation", ["small_meerkat.ms"], indirect=True)
def test_a_network_that_learns(observation):
    module = example("learn_flags")
    part = tv.open(observation).parts[0]
    pictures = module.Pictures(part)
    vis, flags = pictures[3]
    assert vis.shape == (8, 32, 50) and flags.shape == (32, 50)
    row = part.read(pictures.rows[3], quantities=["antenna1", "antenna2", "time"])
    assert len(row["antenna1"].unique()) == len(row["antenna2"].unique()) == 1 and (row["time"].diff() > 0).all()
    torch.manual_seed(1)
    losses = module.learn(part, steps=60, workers=2)[1]
    assert np.median(losses[-10:]) < 0.3 * np.median(losses[:5])


def test_gains_that_are_known():
    module, random = example("calibrate"), np.random.default_rng(2)
    antennas, shape = 23, (23, 5, 2)
    gains = random.uniform(0.5, 1.5, shape) * np.exp(1j * random.uniform(-3, 3, shape))
    first, second = np.triu_indices(antennas, 1)
    vis = gains[first] * gains[second].conj()
    found = module.solve(jnp.asarray(vis, "complex64"), jnp.ones(vis.shape), first, second, antennas, steps=200)
    same = np.asarray(found) * gains.conj()
    # Only one phase is left that nobody can know.
    np.testing.assert_allclose(same / abs(same) * abs(same[:1]) / same[:1], 1, atol=1e-4)
    np.testing.assert_allclose(abs(found), abs(gains), rtol=1e-4)


@pytest.mark.parametrize("observation", ["VLBA_TL016B_split.ms"], indirect=True)
def test_gains_of_antennas(observation):
    """The gains of a real calibrator bring all of its visibilities to the same phase."""
    module = example("calibrate")
    names, gains = module.calibrate(tv.open(observation, "jax"), field=0)
    assert names == ["RR", "LL"] and gains.shape == (10, 6, 2)
    found = tv.open(observation, "numpy").parts[0].read(slice(0, 900))
    pairs = tv.open(observation, "numpy").parts[0].read(slice(0, 900), quantities=["antenna1", "antenna2", "field"])
    first, second = (np.asarray(gains)[pairs[name]] for name in ("antenna1", "antenna2"))
    is_good = ~found["flags"] & (pairs["field"] == 0)[:, None, None] & (first * second != 0)

    def likeness(vis):
        """1 if all phases are the same."""
        return abs((vis[is_good] / abs(vis[is_good])).mean())

    before = likeness(found["vis"])
    after = likeness(np.divide(found["vis"], first * second.conj(), where=is_good, out=np.zeros_like(found["vis"])))
    assert before < 0.2 and after > 0.9, (before, after)
    with pytest.raises(ValueError, match="no baseline looks at the field 7"):
        module.calibrate(tv.open(observation, "jax"), field=7)
    assert tv.open(observation).antenna_names[3] in run("calibrate", observation)
