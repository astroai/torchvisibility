"""Phases, gains and polarizations, with PyTorch, JAX and NumPy."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torchvisibility as tv
import torchvisibility.functional as F
from casacore.tables import taql
from conftest import DATA

RANDOM = np.random.default_rng(5)
C = 299_792_458.0
LINEAR, CIRCULAR = ["XX", "XY", "YX", "YY"], ["RR", "RL", "LR", "LL"]
MAKE = {"torch": torch.tensor, "jax": jnp.asarray, "numpy": np.asarray}


@pytest.fixture(params=MAKE)
def make(request):
    with jax.enable_x64(True):
        yield MAKE[request.param]


def numbers(*shape, dtype="c16"):
    values = RANDOM.normal(size=shape) + 1j * RANDOM.normal(size=shape)
    return (values if dtype[0] == "c" else values.real).astype(dtype)


def layout(rows=40, channels=6, points=9):
    uvw = RANDOM.uniform(-5000, 5000, (rows, 3))
    frequencies = 1.4e9 + 1e6 * np.arange(channels)
    return uvw, frequencies, RANDOM.uniform(-0.05, 0.05, (points, 2))


def slowly(uvw, frequencies, lm, flux):
    """The formula of docs/conventions.md, as it stands there."""
    east, north = lm.T
    ways = uvw @ np.stack([east, north, np.sqrt(1 - east**2 - north**2) - 1])
    flux = np.broadcast_to(flux[:, None] if flux.ndim == 2 else flux, (len(lm), len(frequencies), flux.shape[-1]))
    waves = np.exp(2j * np.pi * ways[:, None] * frequencies[:, None] / C)
    return np.einsum("rcs,scp->rcp", waves, flux)


@pytest.mark.parametrize("kind", ["f4", "f8", "c8", "c16"])
@pytest.mark.parametrize("each_channel", [False, True])
def test_predict(make, kind, each_channel, monkeypatch):
    uvw, frequencies, lm = layout()
    flux = numbers(9, *([6] if each_channel else []), 4, dtype=kind)
    expected = slowly(uvw, frequencies, lm, flux)
    for most in (F.MOST, 700):
        monkeypatch.setattr(F, "MOST", most)
        found = F.predict(*map(make, (uvw, frequencies, lm, flux)))
        assert str(found.dtype).endswith("complex64" if kind in ("f4", "c8") else "complex128")
        np.testing.assert_allclose(found, expected, atol=2e-5 if kind in ("f4", "c8") else 1e-10)


def test_nothing_in_the_sky(make):
    uvw, frequencies, _ = layout()
    found = F.predict(make(uvw), make(frequencies), make(np.zeros((0, 2))), make(np.zeros((0, 4))))
    assert found.shape == (40, 6, 4) and not np.asarray(found).any()


def test_direction_cosines(make):
    from astropy.coordinates import SkyCoord

    center = np.array([1.2, -0.7])
    directions = center + RANDOM.uniform(-0.3, 0.3, (50, 2))
    there = SkyCoord(*directions.T, unit="rad").cartesian.xyz.value.T
    middle = SkyCoord(*center, unit="rad")
    frame = middle.skyoffset_frame()
    expected = SkyCoord(*directions.T, unit="rad").transform_to(frame).cartesian.xyz.value[1:].T
    np.testing.assert_allclose(F.direction_cosines(make(directions), make(center)), expected, atol=1e-14)
    assert np.allclose(np.linalg.norm(there, axis=1), 1)
    # Directions that are close to the centre keep their digits.
    close = center + np.array([[1e-9, 2e-9]])
    found = np.asarray(F.direction_cosines(make(close), make(center)))
    np.testing.assert_allclose(found, [[1e-9 * np.cos(0.7), 2e-9]], rtol=1e-6)


@pytest.mark.parametrize("each_row", [False, True])
def test_rephase(make, each_row):
    """What one sees from another centre is what `predict` makes there."""
    uvw, frequencies, _ = layout()
    old = np.array([0.3, 0.5]) + (RANDOM.uniform(-0.01, 0.01, (40, 2)) if each_row else 0)
    new, sources = np.array([0.31, 0.49]), np.array([0.3, 0.5]) + RANDOM.uniform(-0.02, 0.02, (9, 2))
    flux = numbers(9, 2, dtype="f8")

    def predict(uvw, centers):
        rows = zip(np.asarray(uvw), np.broadcast_to(centers, (40, 2)))
        rows = [slowly(row[None], frequencies, F.direction_cosines(sources, center), flux) for row, center in rows]
        return np.concatenate(rows)

    vis, turned = F.rephase(make(predict(uvw, old)), *map(make, (uvw, frequencies, old, new)))
    np.testing.assert_allclose(np.linalg.norm(turned, axis=1), np.linalg.norm(uvw, axis=1), rtol=1e-12)
    np.testing.assert_allclose(vis, predict(turned, new), atol=1e-8)
    back, same = F.rephase(vis, turned, *map(make, (frequencies, new, old)))
    np.testing.assert_allclose(same, uvw, atol=1e-9)
    np.testing.assert_allclose(back, predict(uvw, old), atol=1e-8)


@pytest.mark.parametrize("names", [LINEAR, CIRCULAR, ["YY", "XX", "YX", "XY"]], ids="".join)
@pytest.mark.parametrize("changes", [False, True], ids=["constant", "with time"])
def test_gains(make, names, changes):
    rows, antennas, intervals = 30, 5, 3
    pairs, when = RANDOM.integers(0, antennas, (2, rows)), RANDOM.integers(0, intervals, rows)
    vis = numbers(rows, 6, 4)
    letters = "XY" if "XX" in names else "RL"
    more = {"interval": make(when)} if changes else {}
    index = [(when, pair) if changes else pair for pair in pairs]
    front = [intervals] * changes
    where = [(letters.index(a), letters.index(b)) for a, b in names]

    matrices = numbers(*front, antennas, 6, 2, 2)
    full = np.zeros((rows, 6, 2, 2), "c16")
    for p, place in enumerate(where):
        full[..., *place] = vis[..., p]
    expected = matrices[index[0]] @ full @ np.conj(np.swapaxes(matrices[index[1]], -1, -2))
    expected = np.stack([expected[..., *place] for place in where], -1)
    arguments = *map(make, pairs), names
    found = F.apply_gains(make(vis), make(matrices), *arguments, **more)
    np.testing.assert_allclose(found, expected, atol=1e-12)
    np.testing.assert_allclose(F.apply_gains(found, make(matrices), *arguments, inverse=True, **more), vis, atol=1e-9)

    # One number for each feed is the same as a matrix with nothing beside its diagonal.
    feeds = numbers(*front, antennas, 1, 2)
    matrices = np.broadcast_to(feeds[..., None] * np.eye(2), (*front, antennas, 6, 2, 2)).copy()
    expected = F.apply_gains(make(vis), make(matrices), *arguments, **more)
    found = F.apply_gains(make(vis), make(feeds), *arguments, **more)
    np.testing.assert_allclose(found, expected, atol=1e-12)
    np.testing.assert_allclose(F.apply_gains(found, make(feeds), *arguments, inverse=True, **more), vis, atol=1e-9)

    # One for everything does not need to know the polarizations.
    single = numbers(*front, antennas, 6, 1)
    found = F.apply_gains(make(vis), make(single), *map(make, pairs), **more)
    np.testing.assert_allclose(found, single[index[0]] * vis * single[index[1]].conj(), atol=1e-12)


def test_some_polarizations(make):
    vis, gains = numbers(3, 2, 2), numbers(4, 1, 2)
    pair = make(np.array([0, 1, 3])), make(np.array([2, 2, 1]))
    found = F.apply_gains(make(vis), make(gains), *pair, ["RR", "LL"])
    np.testing.assert_allclose(found, gains[[0, 1, 3]] * vis * gains[[2, 2, 1]].conj(), atol=1e-13)
    for wrong in [None, ["RR"], ["I", "V"], ["XX", "LL"]]:
        with pytest.raises(ValueError, match="polarizations"):
            F.apply_gains(make(vis), make(gains), *pair, wrong)
    with pytest.raises(ValueError, match="need all four"):
        F.apply_gains(make(vis), make(numbers(4, 1, 2, 2)), *pair, ["RR", "LL"])


@pytest.mark.parametrize("names", [LINEAR, CIRCULAR, ["V", "I", "Q", "U"], CIRCULAR[::-1]], ids="".join)
def test_stokes(make, names):
    stokes = numbers(7, 5, 4, dtype="f4")
    vis = F.from_stokes(make(stokes), names)
    assert vis.shape == (7, 5, 4) and str(vis.dtype).endswith("complex64")
    np.testing.assert_allclose(F.to_stokes(vis, names), stokes, atol=1e-6)
    for wrong in [names[:2], [*names[:3], names[0]], ["XX", "RL", "LR", "YY"]]:
        with pytest.raises(ValueError, match="polarizations"):
            F.to_stokes(vis, wrong)
    with pytest.raises(ValueError, match="PP"):
        F.from_stokes(make(stokes), ["PP"])


def test_gradients():
    """Of everything together, against small steps in every direction."""
    uvw, frequencies, _ = layout(rows=6, channels=2, points=3)
    uvw = uvw / 50
    old, new = np.array([0.3, 0.5]), np.array([0.301, 0.499])
    pairs, true = RANDOM.integers(0, 3, (2, 6)), numbers(6, 2, 4)
    names = LINEAR

    def make_loss(make, absolute):
        def loss(uvw, directions, flux, gains):
            lm = F.direction_cosines(directions, make(old))
            vis = F.predict(uvw, make(frequencies), lm, F.from_stokes(flux, names))
            vis, turned = F.rephase(vis, uvw, make(frequencies), make(old), make(new))
            vis = F.apply_gains(vis, gains[..., 0] + 1j * gains[..., 1], make(pairs[0]), make(pairs[1]), names)
            return (absolute(F.to_stokes(vis - make(true), names)) ** 2).sum() + (turned**2).sum() * 1e-6

        return loss

    inputs = [uvw, old + RANDOM.uniform(-0.01, 0.01, (3, 2)), numbers(3, 4, dtype="f8")]
    inputs.append(numbers(3, 1, 2, 2, 2, dtype="f8"))
    tensors = [torch.tensor(some, requires_grad=True) for some in inputs]
    loss = make_loss(torch.tensor, torch.abs)
    assert torch.autograd.gradcheck(loss, tensors, atol=1e-3, rtol=1e-4)
    loss(*tensors).backward()
    with jax.enable_x64(True):
        found = jax.jit(jax.grad(make_loss(jnp.asarray, jnp.abs), argnums=(0, 1, 2, 3)))(*map(jnp.asarray, inputs))
    for ours, tensor in zip(found, tensors):
        np.testing.assert_allclose(ours, tensor.grad, rtol=1e-8)


def test_rephase_like_pyuvdata():
    """It has the opposite signs, and moves the directions with the Earth, so the phases differ by a small part."""
    uvdata = pytest.importorskip("pyuvdata")
    path = DATA / "rasg/visibility_data/VLA/day2_TDEM0003_10s_norx_1src_1spw.uvfits"
    if not path.exists():
        pytest.skip(f"{path} is not here")
    observation = tv.open(path)
    part, theirs = observation.parts[0], uvdata.UVData.from_file(path)
    found, old = part.read(quantities=["vis", "uvw", "flags"]), observation.field_directions[0]
    new = old + torch.tensor([2e-4, -3e-4])
    vis, uvw = F.rephase(found["vis"], found["uvw"], part.frequencies, old, new)
    theirs.phase(lon=new[0], lat=new[1], epoch=2000, phase_frame="fk5", cat_name="there", use_ant_pos=False)
    length = uvw.norm(dim=1).max()
    np.testing.assert_allclose(uvw, -theirs.uvw_array, atol=1e-4 * length)
    is_good = ~found["flags"] & (vis != 0)
    turned = torch.angle(vis / torch.tensor(theirs.data_array).conj().reshape(vis.shape))[is_good]
    assert turned.abs().max() < 0.03 and torch.angle(vis / found["vis"])[is_good].abs().max() > 3


@pytest.mark.parametrize("name", ["small_meerkat.ms", "global_vlbi_gg084b_reduced.ms", "small_lofar.ms"])
def test_stokes_of_casacore(name):
    path = DATA / name
    if not path.exists():
        pytest.skip(f"{path} is not here")
    part = tv.open(path).parts[0]
    found = F.to_stokes(part.read(slice(300), quantities=["vis"])["vis"], part.polarizations)
    # With True, an intensity is the mean of both feeds and not their sum.
    query = f"select mscal.stokes(DATA, 'IQUV', True) as S from {path} where DATA_DESC_ID=0 limit 300"
    np.testing.assert_allclose(found, taql(query).getcol("S"), rtol=1e-5, atol=1e-5)


def test_other_things():
    with pytest.raises(TypeError, match="not list"):
        F.predict([1, 2, 3], None, None, None)
