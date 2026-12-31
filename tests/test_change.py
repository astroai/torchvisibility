"""What `part.write` puts into a file is what everybody reads from it, and everything else stays."""

import shutil

import h5py
import numpy as np
import pytest
import torch
import torchvisibility as tv
import zarr
from casacore.tables import table as open_table
from casacore_compare import assert_same_table
from conftest import DATA
from uvdata_compare import assert_same_observation

RANDOM = np.random.default_rng(5)
# Two spectral windows and all columns that there are, whole rows that are flagged, weights for each channel.
TABLES = [
    "SNR_G55_10s.split.ms",
    "small_meerkat.ms",
    "small_lofar.ms",
    "ngEHT_E17A10.0.bin0000.source0000_split.ms",
    "uid___A002_X1015532_X1926f.small.ms",
]
# One with several visibilities, and one with rows that nobody has measured.
STORES = ["twhya_selfcal_lsrk_5chans.ps.zarr", "Antennae_North.cal.lsrk.split.ps.zarr"]


def changed(part, whole, name, key):
    """Write random numbers into a part of the visibilities, or of what belongs to them."""
    rows, *others = key
    old = whole[name][rows]
    old = old[(slice(None), *others)] if old.ndim == 3 else old
    if name == "flags":
        new = RANDOM.random(old.shape) < 0.5
    elif name in ("vis", "weights", "uvw"):
        new = RANDOM.normal(size=(*old.shape, 2)).view("c16")[..., 0]
        new = np.abs(new) if name != "vis" or old.dtype.kind == "f" else new
    else:
        new = old[RANDOM.permutation(len(old))]
    new = new.astype(old.dtype)
    if name == "weights":
        # Some files have the same weight for all channels.
        new[...] = new[:, :1] if new.shape[1] == whole["vis"].shape[1] else old
    whole[name][(rows, *others) if whole[name].ndim == 3 else rows] = new
    return new


def keys(shape):
    rows, channels, polarizations = shape
    some = np.sort(RANDOM.choice(rows, min(rows, 400), replace=False))
    return [
        (slice(None), slice(None), slice(None)),
        (slice(rows // 5, rows // 2), slice(None), slice(None)),
        (some, slice(0, None, 2), slice(polarizations - 1, polarizations)),
        (RANDOM.permutation(some), slice(None), slice(None)),
        (slice(3, 4), slice(channels - 1, None), slice(None)),
    ]


def check(path, copy, quantities, fixed=()):
    """Change everything in some of these places, and compare each step with what should be there."""
    observation = tv.open(copy, library="numpy", mode="r+")
    assert observation.mode == "r+"
    for i, part in enumerate(observation.parts):
        for data in part.data:
            whole = part.read(quantities=part.quantities, data=data)
            for key in keys(part.shape):
                values = {name: changed(part, whole, name, key) for name in quantities}
                if len(values["vis"][0]) < part.shape[1] and "weights" in values:
                    try:
                        part.write({"weights": values["weights"]}, *key, data=data)
                    except NotImplementedError as error:
                        assert "WEIGHT_SPECTRUM" in str(error)
                    del values["weights"]
                part.write({name: torch.from_numpy(value) for name, value in values.items()}, *key, data=data)
            again = tv.open(copy, library="numpy").parts[i]
            for found in (
                part.read(quantities=part.quantities, data=data),
                again.read(quantities=part.quantities, data=data),
            ):
                for name in set(part.quantities) - set(fixed):
                    np.testing.assert_array_equal(found[name], whole[name], err_msg=f"{name} of {data}")
        # Nothing has happened to the others.
        for before, after in list(zip(tv.open(path, "numpy").parts, tv.open(copy, "numpy").parts))[i + 1 :]:
            before, after = before.read(slice(1000)), after.read(slice(1000))
            assert all(np.array_equal(before[name], after[name], equal_nan=name != "flags") for name in before)


@pytest.mark.parametrize("name", TABLES)
def test_measurement_sets(tmp_path, name):
    if not (DATA / name).exists():
        pytest.skip(f"{name} is not here")
    copy = shutil.copytree(DATA / name, tmp_path / name)
    has_weights = "weights" in tv.open(copy).parts[0].quantities
    names = ["vis", "flags", "uvw", "time", "antenna1", "scan", "field", "integration_time"] + ["weights"] * has_weights
    check(DATA / name, copy, names, fixed=["direction"])
    assert_same_table(copy)
    # Whole rows are flagged if all of their flags are set, as in CASA.
    with open_table(str(copy), ack=False) as table:
        rows = RANDOM.choice(table.nrows(), 300, replace=False)
        assert all(table.getcell("FLAG_ROW", int(row)) == table.getcell("FLAG", int(row)).all() for row in rows)


@pytest.mark.parametrize("name", STORES)
def test_measurement_sets_v4(tmp_path, name):
    if not (DATA / name).exists():
        pytest.skip(f"{name} is not here")
    copy = shutil.copytree(DATA / name, tmp_path / name)
    parts = tv.open(copy, "numpy").parts
    is_nothing = [np.isnan(part.read(quantities=["integration_time"])["integration_time"]) for part in parts]
    names = ["vis", "flags", "uvw", "weights"]
    # Rows that are only there to fill the grid stay flagged, whatever somebody writes there.
    check(DATA / name, copy, names, fixed=["flags", "integration_time"])
    for part, nothing in zip(tv.open(copy, "numpy", mode="r+").parts, is_nothing):
        flags = RANDOM.random(part.shape) < 0.5
        part[:, 1:] = {"flags": flags[:, 1:]}
        found = part.read()["flags"]
        assert found[nothing].all()
        np.testing.assert_array_equal(found[~nothing][:, 1:], flags[~nothing][:, 1:])
        with pytest.raises(NotImplementedError, match="grid of times and baselines"):
            part.write({"time": 1.0})
    # zarr-python reads the same.
    group = zarr.open_group(parts[0].path, mode="r")
    first = tv.open(copy, "numpy").parts[0].read()
    np.testing.assert_array_equal(group["VISIBILITY"][...].reshape(first["vis"].shape), first["vis"])


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("path", sorted(DATA.glob("rasg/visibility_data/**/*.uvh5")), ids=lambda path: path.name)
def test_uvh5(tmp_path, path):
    if path.stat().st_size > 1 << 25:
        pytest.skip("this one takes long")
    copy = shutil.copy(path, tmp_path)
    parts = tv.open(copy).parts
    with h5py.File(copy) as file:
        is_whole = file["Data/visdata"].dtype.names is not None
    if is_whole:
        # A correlator has written them.
        with pytest.raises(ValueError, match="whole"):
            tv.open(copy, mode="r+").parts[0].write({"vis": 0.5})
        return
    # Visibilities, and where the file has numbers of its own for antennas and fields.
    names = [name for name in ("vis", "flags", "uvw", "antenna1", "antenna2", "field") if name in parts[0].quantities]
    has_fields = len(tv.open(copy).field_names) > 1
    check(path, copy, [name for name in names if name != "field" or has_fields], fixed=["direction"])
    assert_same_observation(copy)


def test_numbers_that_fit(tmp_path):
    """Numbers that are repeated, tensors that learn, and what does not fit."""
    name = "small_meerkat.ms"
    if not (DATA / name).exists():
        pytest.skip(f"{name} is not here")
    copy = shutil.copytree(DATA / name, tmp_path / name)
    part = tv.open(copy, mode="r+").parts[0]
    whole = part.read()
    learns = torch.ones(4, requires_grad=True)
    part[5] = {"vis": learns * 2j, "flags": True}
    part.write({"vis": torch.arange(50, dtype=torch.float64)}, rows=[7, 9], polarizations="XX")
    part[-1, 3, "YY"] = {"weights": 7} if "weights" not in part.quantities else {"vis": 1}
    whole["vis"][5], whole["flags"][5] = 2j, True
    whole["vis"][[7, 9], :, part.polarizations.index("XX")] = torch.arange(50).to(torch.complex64)
    whole["vis"][-1, 3, part.polarizations.index("YY")] = 1
    found = tv.open(copy).parts[0].read()
    assert all(torch.equal(found[name], whole[name]) for name in whole)
    for wrong, error in [
        ({"vis": torch.zeros(3, 4)}, ValueError),
        ({"flags": 0.5}, TypeError),
        ({"antenna1": 2**40}, ValueError),
        ({"nothing": 0}, ValueError),
        ({"direction": 0.0}, ValueError),
    ]:
        with pytest.raises(error):
            part[2:4] = wrong
    with pytest.raises(IndexError):
        part[len(part)] = {"vis": 0}
    weights = torch.arange(50.0)[:, None].expand(50, 4)
    if "WEIGHT_SPECTRUM" not in tv.Table(copy).columns:
        with pytest.raises(NotImplementedError, match="WEIGHT_SPECTRUM"):
            part[0] = {"weights": weights}
    with pytest.raises(ValueError, match='mode="r\\+"'):
        tv.open(copy).parts[0].write({"vis": 0})
    found = tv.open(copy).parts[0].read()
    assert all(torch.equal(found[name], whole[name]) for name in whole)


def test_new_visibilities(tmp_path):
    """A column for the calibrated visibilities next to those of the instrument."""
    name = "SNR_G55_10s.split.ms"
    if not (DATA / name).exists():
        pytest.skip(f"{name} is not here")
    copy = shutil.copytree(DATA / name, tmp_path / name)
    tv.Table(copy, "r+").add_column("CORRECTED_DATA", like="DATA")
    observation = tv.open(copy, mode="r+")
    for part in observation.parts:
        assert part.data == ["DATA", "CORRECTED_DATA"]
        for start in range(0, len(part), 5000):
            rows = slice(start, start + 5000)
            part.write({"vis": part[rows]["vis"] * 2}, rows, data="CORRECTED_DATA")
    assert_same_table(copy)
    with open_table(str(copy), readonly=False, ack=False) as table:
        for start in range(0, table.nrows(), 7000):
            data, corrected = (table.getcol(name, start, 7000) for name in ("DATA", "CORRECTED_DATA"))
            np.testing.assert_array_equal(corrected, data * 2)


def test_files_that_do_not_change(tmp_path):
    paths = sorted(DATA.glob("rasg/visibility_data/**/*.uvfits"))
    if not paths:
        pytest.skip("there is no UVFITS")
    copy = shutil.copy(paths[0], tmp_path)
    with pytest.raises(NotImplementedError, match="makes? new ones"):
        tv.open(copy, mode="r+").parts[0].write({"flags": True})
