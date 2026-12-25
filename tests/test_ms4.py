"""Version 4 of the Measurement Set has to give what zarr-python finds, and what version 2 of the same data gives."""

import pickle
import re
import shutil

import numpy as np
import pytest
import torch
import torchvisibility as tv
import zarr
from conftest import DATA
from uvdata_compare import assert_same_sections

STORES = sorted([*DATA.glob("*.ps.zarr"), *DATA.glob("ms4/[!p]*.ps.zarr")])
UNIX = 40587 * 86400


def numbered(name):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


@pytest.mark.parametrize("store", STORES, ids=lambda path: f"{path.parent.name}/{path.name[:40]}")
def test_same_as_zarr(store):
    ours, theirs = tv.open(store, library="numpy"), zarr.open_group(store, mode="r")
    names = sorted((name for name in theirs.group_keys()), key=numbered)
    assert ours.format == "Measurement Set v4"
    assert len(ours.parts) == len(names)
    for name, part in zip(names, ours.parts):
        group = theirs[name]
        antennas = (group if "antenna_name" in group else group["antenna_xds"])["antenna_name"][...]
        antennas = dict(zip(antennas, group["antenna_xds/ANTENNA_POSITION"][...]))
        times, scans, fields = (group[name][...] for name in ("time", "scan_name", "field_name"))
        np.testing.assert_array_equal(part.frequencies, group["frequency"][...])
        assert set(part.channel_widths) == {group["frequency"].attrs["channel_width"]["data"]}
        assert part.polarizations == group["polarization"][...].tolist()
        assert part.data == list(group.attrs["data_groups"])
        for data, about in group.attrs["data_groups"].items():
            found = part.read(quantities=part.quantities, data=data)
            shape = group[about["correlated_data"]].shape

            def rows(values):
                return values.reshape(-1, *values.shape[2:])

            np.testing.assert_array_equal(found["vis"], rows(group[about["correlated_data"]][...]))
            flags = group[about["flag"]][...] != 0
            flags |= np.isnan(group["EFFECTIVE_INTEGRATION_TIME"][...])[..., None, None]  # nothing was recorded
            np.testing.assert_array_equal(found["flags"], rows(flags))
            np.testing.assert_array_equal(found["weights"], rows(group[about["weight"]][...]))
            if "uvw" in about:
                np.testing.assert_array_equal(found["uvw"], rows(group[about["uvw"]][...]))
            np.testing.assert_array_equal(found["integration_time"], rows(group["EFFECTIVE_INTEGRATION_TIME"][...]))
            np.testing.assert_array_equal(found["time"], np.repeat(times + UNIX, shape[1]))
            np.testing.assert_array_equal(found["scan"], np.repeat(scans.astype(int), shape[1]))
            assert np.array(ours.field_names)[found["field"][:: shape[1]]].tolist() == fields.tolist()
            ends = (
                ["antenna_name"] * 2
                if "antenna_name" in group
                else ["baseline_antenna1_name", "baseline_antenna2_name"]
            )
            for quantity, end in zip(("antenna1", "antenna2"), ends):
                of_baselines = found[quantity][: shape[1]]
                assert [ours.antenna_names[i] for i in of_baselines] == group[end][...].tolist()
                np.testing.assert_array_equal(found[quantity], np.tile(of_baselines, shape[0]))
                positions = [antennas[ours.antenna_names[i]] for i in of_baselines]
                np.testing.assert_array_equal(ours.antenna_positions[of_baselines], positions)


@pytest.mark.parametrize("store", STORES, ids=lambda path: f"{path.parent.name}/{path.name[:40]}")
def test_sections(store):
    for part in tv.open(store).parts[:3]:
        assert_same_sections(part)


def origin(store):
    """The Measurement Set that tools/make_ms4.py has converted."""
    paths = [*DATA.glob("*.ms*"), *DATA.glob("rasg/visibility_data/*/*.ms")]
    return next((path for path in paths if path.name.split(".ms")[0] == store.name.removesuffix(".ps.zarr")), None)


def rows_of(observation, part, antennas):
    """All numbers of a part in ascending frequency, and words for each row that both versions have in common."""
    found = part.read(quantities=part.quantities)
    if part.frequencies[0] > part.frequencies[-1]:
        spectral = {name for name, value in found.items() if value.ndim == 3}
        found = {name: value[:, ::-1] if name in spectral else value for name, value in found.items()}
    times = np.round(found["time"] * 10000).astype(np.int64).tolist()
    ends = [antennas[found[name]].tolist() for name in ("antenna1", "antenna2")]
    return found, list(zip(times, *ends, found["scan"].tolist()))


@pytest.mark.parametrize("store", [store for store in STORES if store.parent.name == "ms4"], ids=lambda path: path.name)
def test_same_as_version_2(store):
    """xradio has made these, and it changes nothing but the order of rows and channels."""
    if origin(store) is None:
        pytest.skip("the Measurement Set is not here")
    old, new = tv.open(origin(store), library="numpy"), tv.open(store, library="numpy")
    assert (new.telescope, new.time_scale) == (old.telescope, old.time_scale)
    stations = tv.Table(old.path).subtable("ANTENNA")["STATION"].read()
    names = [f"{name}_{station}" for name, station in zip(old.antenna_names, stations)]
    names = names if new.antenna_names[0] in names else old.antenna_names
    places = [names.index(name) for name in new.antenna_names]
    np.testing.assert_array_equal(new.antenna_positions, old.antenna_positions[places])
    np.testing.assert_array_equal(new.antenna_diameters, old.antenna_diameters[places])

    known = {}
    for part in old.parts:
        found, keys = rows_of(old, part, np.array(names))
        setup = known.setdefault((np.sort(part.frequencies).tobytes(), *part.polarizations), {})
        for row, key in enumerate(keys):
            setup.setdefault(key, []).append((found, row))
    count = 0
    for part in new.parts:
        found, keys = rows_of(new, part, np.array(new.antenna_names))
        setup = known[(part.frequencies.tobytes(), *part.polarizations)]
        is_there = ~np.isnan(found["integration_time"])
        assert found["flags"][~is_there].all()
        rows = np.flatnonzero(is_there)
        count += len(rows)
        places = [setup[keys[row]] for row in rows]
        whole = places[0][0][0]
        # Each row is there once, and all rows of a part come from the same part.
        assert {(len(place), id(place[0][0])) for place in places} == {(1, id(whole))}
        places = [place[0][1] for place in places]
        # Where there are corrected data, xradio makes the weights of the others from SIGMA.
        names = {"vis", "flags", "weights", "uvw", "integration_time"} & set(found) & set(whole)
        for name in names - ({"weights"} if len(part.data) > 1 else set()):
            np.testing.assert_array_equal(found[name][rows], whole[name][places], err_msg=name)
        fields = np.array([name.rsplit("_", 1)[0] for name in new.field_names])[found["field"][rows]]
        np.testing.assert_array_equal(fields, np.array(old.field_names)[whole["field"][places]])
        frames = [np.array(observation.field_frames) for observation in (new, old)]
        assert set(frames[0][found["field"][rows]]) == set(frames[1][whole["field"][places]])
    assert count == sum(len(part) for part in old.parts)


def test_one_part_alone():
    """A single part opens as well, for example when somebody has copied only that."""
    store = DATA / "ms4" / "ea25_cal_small_after_fixed.split.ps.zarr"
    if not store.exists():
        pytest.skip("tools/make_ms4.py makes this file")
    whole = tv.open(store)
    names = tv.Group(store).groups
    alone = tv.open(store / names[1])
    assert [part.shape for part in alone.parts] == [whole.parts[1].shape]
    for data in ("base", "corrected"):
        found, expected = alone.parts[0].read(data=data), pickle.loads(pickle.dumps(whole.parts[1])).read(data=data)
        assert all(torch.equal(found[name].nan_to_num(), expected[name].nan_to_num()) for name in expected)
    raw = tv.Group(store)[names[1]]
    corrected = raw["VISIBILITY_CORRECTED"][...].flatten(0, 1)
    assert torch.equal(alone.parts[0].read(data="corrected")["vis"].nan_to_num(), corrected.nan_to_num())
    weights = raw["WEIGHT_CORRECTED"][...].flatten(0, 1)
    assert torch.equal(alone.parts[0].read(data="corrected")["weights"].nan_to_num(), weights.nan_to_num())
    with pytest.raises(ValueError, match="there are no visibilities DATA"):
        alone.parts[0].read(data="DATA")


@pytest.fixture
def small(tmp_path):
    """A copy of a small part that a test can change."""
    source = DATA / "ms4" / "gmrt.ps.zarr"
    if not source.exists():
        pytest.skip("tools/make_ms4.py makes this file")
    shutil.copytree(source, tmp_path / "small.ps.zarr")
    group = zarr.open_group(tmp_path / "small.ps.zarr", mode="a")
    return tmp_path / "small.ps.zarr", group[next(group.group_keys())]


@pytest.mark.parametrize(
    ("name", "attribute", "value"),
    [
        ("time", "format", "mjd"),
        ("time", "units", "d"),
        ("frequency", "units", "GHz"),
        ("UVW", "units", ["km"]),
        ("antenna_xds/ANTENNA_POSITION", "units", ["m", "m", "km"]),
    ],
)
def test_other_units(small, name, attribute, value):
    path, group = small
    tv.open(path)
    group[name].attrs[attribute] = value
    with pytest.raises(NotImplementedError, match="has to be"):
        tv.open(path)


def test_older_units(small):
    """Older files have a list of units."""
    path, group = small
    group["UVW"].attrs["units"] = ["m", "m", "m"]
    group["time"].attrs["units"] = ["s"]
    assert tv.open(path).parts[0].quantities[:4] == ["vis", "flags", "weights", "uvw"]


def test_what_is_left_out(small):
    """Not everything has to be there."""
    path, group = small
    whole = tv.open(path).parts[0].read(quantities=["integration_time", "time"])
    about = group.attrs["data_groups"]
    del about["base"]["weight"], about["base"]["flag"], about["base"]["field_and_source"]
    group.attrs["data_groups"] = about
    del group["EFFECTIVE_INTEGRATION_TIME"], group["scan_name"]
    part = tv.open(path).parts[0]
    assert part.quantities == ["vis", "uvw", "time", "integration_time", "antenna1", "antenna2"]
    found = part.read(quantities=["integration_time", "time"])
    assert torch.equal(found["time"], whole["time"])
    assert found["integration_time"].unique().tolist() == [group["time"].attrs["integration_time"]["data"]]


def test_no_measurement_set(tmp_path):
    zarr.open_group(tmp_path, mode="w").create_group("something")
    with pytest.raises(NotImplementedError, match="`Group` reads it"):
        tv.open(tmp_path)
