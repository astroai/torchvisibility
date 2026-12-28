"""Version 4 of the Measurement Set has to give what zarr-python finds, and what version 2 of the same data gives."""

import pickle
import re
import shutil

import numpy as np
import pytest
import torch
import torchvisibility as tv
import zarr
from astropy import units
from astropy.time import Time
from conftest import DATA
from uvdata_compare import assert_same_sections
from variants_ms4 import CHANGES, ENCODINGS, write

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
        assert part.path == store / name
        np.testing.assert_array_equal(part.frequencies, group["frequency"][...])
        assert set(part.channel_widths) == {group["frequency"].attrs["channel_width"]["data"]}
        assert part.polarizations == group["polarization"][...].tolist()
        assert part.data == sorted(group.attrs["data_groups"], key=lambda name: name != "base")
        for data, about in group.attrs["data_groups"].items():
            found = part.read(quantities=part.quantities, data=data)
            shape = group[about["correlated_data"]].shape

            def rows(values):
                return values.reshape(-1, *values.shape[2:])

            np.testing.assert_array_equal(found["vis"], rows(group[about["correlated_data"]][...]))
            flags = group[about["flag"]][...] != 0
            flags |= np.isnan(group["EFFECTIVE_INTEGRATION_TIME"][...])[..., None, None]  # nothing was recorded
            np.testing.assert_array_equal(found["flags"], rows(flags))
            weights = group[about["weight"]][...]
            weights = weights if weights.ndim == 4 else np.repeat(weights[..., None], shape[3], axis=3)
            np.testing.assert_array_equal(found["weights"], rows(weights))
            nothing = part.read(slice(7), polarizations=slice(0), data=data)["weights"]
            assert nothing.shape == (min(7, len(part)), shape[2], 0)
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
    assert {part.frequency_frame for part in new.parts} == {part.frequency_frame for part in old.parts}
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
        frames = zip(frames[0][found["field"][rows]], frames[1][whole["field"][places]])
        # An ephemeris may not say its frame, and xradio writes ICRS then.
        assert all(a == b or not b for a, b in set(frames))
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
        ("time", "format", "jyear"),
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
    with pytest.raises(NotImplementedError, match="has to be|which nobody has defined"):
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


def test_missing_rows_without_seconds_of_their_own(small):
    """Not every pair of antennas has been there at each time. If nothing else says so, their place is no number."""
    path, group = small
    del group["EFFECTIVE_INTEGRATION_TIME"]
    before = tv.open(path).parts[0].read(quantities=["flags"])["flags"]
    uvw = group["UVW"][...]
    uvw[1, 3] = uvw[0, 1] = np.nan
    replace(group, "UVW", uvw)
    part = tv.open(path).parts[0]
    missing = torch.from_numpy(np.isnan(uvw[..., 0]).ravel())
    assert missing.sum() == 2 and not before[missing].all()
    expected = before | missing[:, None, None]
    assert torch.equal(part.read(quantities=["flags"])["flags"], expected)
    rows = [uvw.shape[1] + 3, 0, 1]
    assert torch.equal(part.read(rows, slice(2, 9), 1, quantities=["flags"])["flags"], expected[rows, 2:9, 1])


def replace(group, name, values):
    """Another array in the place of one, with the same names for its axes and the same attributes."""
    old = group[name]
    options = {"attributes": old.attrs.asdict(), "dimension_names": old.metadata.dimension_names}
    group.create_array(name, data=values, overwrite=True, **options)


def shorten(name, count):
    return lambda group: replace(group, name, group[name][...][:count])


def no_visibilities(group):
    groups = group.attrs["data_groups"]
    del groups["base"]["correlated_data"]
    group.attrs["data_groups"] = groups


def as_objects(group):
    replace(group, "VISIBILITY", group["VISIBILITY"][...].real.astype("i4"))


def rename_an_antenna(group):
    names = group["baseline_antenna1_name"][...]
    names[3] = "X9"
    replace(group, "baseline_antenna1_name", names)


def rename_a_field(group):
    replace(group, "field_name", np.array(["nothing", "nothing"]))


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        (shorten("baseline_antenna2_name", 434), OSError, "only one antenna"),
        (no_visibilities, OSError, "group base has no visibilities"),
        (shorten("scan_name", 1), OSError, "there are 2 times, and 1 of them have a scan"),
        (shorten("field_name", 1), OSError, "there are 2 times, and 1 of them have a field"),
        (shorten("field_and_source_base_xds/FIELD_PHASE_CENTER_DIRECTION", 0), OSError, "1 fields have 0 angles"),
        (shorten("antenna_xds/ANTENNA_DISH_DIAMETER", 29), OSError, "not every antenna has"),
        (shorten("FLAG", 1), NotImplementedError, "its axes are"),
        (as_objects, NotImplementedError, "its type is int32"),
        (rename_an_antenna, OSError, "antenna that the list of them does not have"),
        (rename_a_field, OSError, "nothing about the field nothing"),
    ],
)
def test_contradictions(small, change, error, message):
    """Arrays of a part that do not belong together."""
    path, group = small
    change(group)
    with pytest.raises(error, match=message):
        tv.open(path)


def test_clocks(small):
    """Times can count seconds of TAI, which goes ahead of UTC. All parts have to have the same clock."""
    path, group = small
    group["time"].attrs.update({"format": "unix", "scale": "utc"})
    before = tv.open(path, library="numpy")
    group["time"].attrs["format"] = "unix_tai"
    after = tv.open(path, library="numpy")
    assert (before.time_scale, after.time_scale) == ("UTC", "TAI")
    np.testing.assert_array_equal(
        after.parts[0].read(quantities=["time"])["time"], before.parts[0].read(quantities=["time"])["time"]
    )
    shutil.copytree(path / group.path, path / "another")
    zarr.open_group(path / "another")["time"].attrs.update({"format": "unix", "scale": "utc"})
    with pytest.raises(NotImplementedError, match="the times are in TAI and in UTC|the times are in UTC and in TAI"):
        tv.open(path)


def test_several_parts_with_the_same_antennas(small):
    """Nobody may know where one is, and diameters only make sense if all of them have one."""
    path, group = small
    positions = group["antenna_xds/ANTENNA_POSITION"][...]
    positions[4] = np.nan
    replace(group, "antenna_xds/ANTENNA_POSITION", positions)
    replace(group, "antenna_xds/antenna_name", group["antenna_xds/antenna_name"][...])
    shutil.copytree(path / group.path, path / "another")
    ours = tv.open(path, library="numpy")
    np.testing.assert_array_equal(ours.antenna_positions, positions)
    assert len(ours.parts) == 2 and len(ours.antenna_diameters) == len(positions)
    other = zarr.open_group(path / "another")
    names = other["antenna_xds/antenna_name"][...]
    ends = [other[f"baseline_antenna{i}_name"][...] for i in (1, 2)]
    for i, end in enumerate(ends):
        replace(other, f"baseline_antenna{i + 1}_name", np.where(end == names[0], "new", end))
    names = np.where(names == names[0], "new", names)
    replace(other, "antenna_xds/antenna_name", names)
    del other["antenna_xds/ANTENNA_DISH_DIAMETER"]
    ours = tv.open(path, library="numpy")
    assert len(ours.antenna_names) == len(positions) + 1 and ours.antenna_diameters is None
    replace(other, "antenna_xds/ANTENNA_POSITION", positions + 1)
    with pytest.raises(NotImplementedError, match="is at different places"):
        tv.open(path)


@pytest.mark.parametrize("dtype", ["f2", "f4", "f8"])
def test_weights_of_all_polarizations_together(small, dtype):
    """Programs that make images write them, and each number stands for all polarizations. They can become any type."""
    path, group = small
    weights = (group["WEIGHT"][..., 0] + np.arange(64) / 4).astype(dtype)
    attributes = group["WEIGHT"].attrs.asdict()
    axes = group["WEIGHT"].metadata.dimension_names[:3]
    group.create_array("WEIGHT", data=weights, overwrite=True, attributes=attributes, dimension_names=axes)
    part, rows = tv.open(path, library="numpy").parts[0], [600, 5, 6, 7]
    expected = np.repeat(weights.reshape(-1, 64, 1), 4, axis=2)
    np.testing.assert_array_equal(part.read(quantities=["weights"])["weights"], expected, strict=True)
    for wanted in ("float32", "float64"):
        found = part.read(rows, slice(3, 60, 5), slice(1, 3), quantities=["weights"], dtypes={"weights": wanted})
        np.testing.assert_array_equal(found["weights"], expected[rows, 3:60:5, 1:3].astype(wanted), strict=True)


@pytest.mark.filterwarnings("ignore:invalid value")
@pytest.mark.parametrize("seed", range(12))
def test_any_rows_of_any_chunks(small, seed):
    """Rows can be alone or next to each other, there more than once, and spread over chunks in every way."""
    path, group = small
    rng = np.random.default_rng(seed)
    names = ["VISIBILITY", "FLAG", "WEIGHT", "UVW", "EFFECTIVE_INTEGRATION_TIME"]
    expected = {}
    for name in names:
        old = group[name]
        attributes, axes, old = old.attrs.asdict(), old.metadata.dimension_names, old[...]
        values = np.frombuffer(rng.bytes(old.nbytes), old.dtype).reshape(old.shape) if name != "FLAG" else old
        codec = [None, zarr.codecs.BloscCodec(cname="lz4"), zarr.codecs.ZstdCodec()][rng.integers(3)]
        # Some chunks are longer than their axis.
        chunks = [int(rng.integers(1, n + n // 2 + 2)) if rng.random() < 0.7 else n for n in values.shape]
        array = group.create_array(
            name,
            shape=values.shape,
            dtype=values.dtype,
            chunks=chunks,
            compressors=codec,
            attributes=attributes,
            dimension_names=axes,
            overwrite=True,
        )
        array[...] = values
        expected[name] = values.reshape(-1, *values.shape[2:])
    vis, flags, weights, uvw, seconds = expected.values()
    expected = {"vis": vis, "flags": (flags != 0) | np.isnan(seconds)[:, None, None], "weights": weights}
    expected |= {"uvw": uvw, "integration_time": seconds}
    part = tv.open(path, library="numpy").parts[0]
    count = len(part)
    for _ in range(12):
        starts = rng.integers(0, count, rng.integers(1, 30))
        most = [1, 3, count][rng.integers(3)]
        rows = np.concatenate([np.arange(start, min(count, start + rng.integers(1, most + 1))) for start in starts])
        rows = [rows, rows[::-1], np.unique(rows), np.arange(count)][rng.integers(4)]
        spans = [slice(None), slice(*np.sort(rng.integers(0, part.shape[1] + 1, 2)), rng.integers(1, 4)), slice(0, 1)]
        channels = spans[rng.integers(3)]
        found = part.read(rows, channels, quantities=list(expected), threads=int(rng.integers(1, 4)))
        for name, values in expected.items():
            values = values[rows][:, channels] if values.ndim == 3 else values[rows]
            np.testing.assert_array_equal(found[name], values, err_msg=name, strict=True)


def test_no_measurement_set(tmp_path):
    zarr.open_group(tmp_path, mode="w").create_group("something")
    with pytest.raises(NotImplementedError, match="`Group` reads it"):
        tv.open(tmp_path)


INTERFEROMETER = [name for name in [*CHANGES, *ENCODINGS] if "spectra" not in name]
SINGLE_DISH = [name for name in INTERFEROMETER if "uvw" not in name and "visibilities" not in name]
VARIANTS = [("small_meerkat", name) for name in INTERFEROMETER]
VARIANTS += [("sdimaging", name) for name in [*SINGLE_DISH, "spectra of 16 bits"]]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(("source", "variant"), VARIANTS)
def test_what_the_standard_allows(tmp_path, source, variant):
    """What XRADIO accepts and reads, in ways in which it writes nothing itself."""
    xradio = pytest.importorskip("xradio.measurement_set")
    check = pytest.importorskip("xradio.schema.check").check_datatree
    source, store = DATA / "ms4" / f"{source}.ps.zarr", tmp_path / "a.ps.zarr"
    if not source.exists():
        pytest.skip("tools/make_ms4.py makes this file")
    write(source, variant, store)
    theirs, ours = xradio.open_processing_set(str(store)), tv.open(store, library="numpy")
    # XRADIO has something to say about the pointings that it writes itself.
    assert str(check(theirs)) == str(check(xradio.open_processing_set(str(source))))
    original = tv.open(source, library="numpy")
    for name, part, same in zip(sorted(theirs, key=numbered), ours.parts, original.parts, strict=True):
        data = theirs[name].load()
        about = data.attrs["data_groups"]["base"]
        found, expected = part.read(quantities=part.quantities), same.read(quantities=part.quantities)
        shape = (len(part), *part.shape[1:])

        def rows(name, data=data):
            values = data[name].values
            return values.reshape(-1, *values.shape[2:])

        flags = rows(about["flag"]) != 0
        seconds = rows("EFFECTIVE_INTEGRATION_TIME")
        flags |= np.isnan(seconds if seconds.ndim == 3 else seconds[:, None, None])
        np.testing.assert_array_equal(found["vis"], rows(about["correlated_data"]), strict=True)
        np.testing.assert_array_equal(found["weights"], rows(about["weight"]), strict=True)
        np.testing.assert_array_equal(found["flags"], flags, strict=True)
        np.testing.assert_array_equal(found["integration_time"], seconds, strict=True)
        assert found["integration_time"].shape in (shape, shape[:1])
        if "uvw" in about:
            np.testing.assert_array_equal(found["uvw"], rows(about["uvw"]).astype("f8"), strict=True)

        # Each time is the same moment as before.
        about = data.time.attrs
        moments = Time(data.time.values * units.s, format=about["format"], scale=about["scale"])
        mine = Time(found["time"][:: data.FLAG.shape[1]] / 86400, format="mjd", scale=ours.time_scale.lower())
        assert abs((mine - moments).to_value("s")).max() < 1e-5
        before = Time(expected["time"][:: data.FLAG.shape[1]] / 86400, format="mjd", scale="utc")
        assert abs((mine - before).to_value("s")).max() < 1e-5

        names = data.scan_name.values.repeat(data.FLAG.shape[1]).tolist()
        assert (
            np.array(ours.scan_names)[found["scan"]] if ours.scan_names else found["scan"].astype(str)
        ).tolist() == names
        assert part.polarizations == data.polarization.values.tolist()
        if "polarization_mixed" in data.coords:
            pairs = list(zip(found["antenna1"].tolist(), found["antenna2"].tolist()))[: data.FLAG.shape[1]]
            assert part.mixed_polarizations == dict(zip(pairs, data.polarization_mixed.values.tolist()))
        else:
            assert part.mixed_polarizations is None

        # And a part of it.
        rng = np.random.default_rng(1)
        some = rng.choice(len(part), 20)
        section = part.read(some, slice(1, None, 2), 0, quantities=["vis", "flags", "weights", "integration_time"])
        for name, values in section.items():
            whole = found[name][some]
            np.testing.assert_array_equal(values, whole[:, 1::2, 0] if whole.ndim == 3 else whole, strict=True)
