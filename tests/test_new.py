"""New files, from observations of every format and from tensors: we and the other libraries read the same from them."""

import pickle

import numpy as np
import pytest
import torch
import torchvisibility as tv
from casacore import tables as ct
from conftest import DATA

xradio = pytest.importorskip("xradio.measurement_set")
check = pytest.importorskip("xradio.schema.check")
RANDOM = np.random.default_rng(6)
TABLES = [
    "SNR_G55_10s.split.ms",
    "small_meerkat.ms",
    "small_lofar.ms",
    "ngEHT_E17A10.0.bin0000.source0000_split.ms",
    "uid___A002_X1015532_X1926f.small.ms",
    "sdimaging.ms",
    "venus_ephem_test.ms",
]
STORES = ["twhya_selfcal_lsrk_5chans.ps.zarr", "Antennae_North.cal.lsrk.split.ps.zarr"]


def there(name):
    if not (DATA / name).exists():
        pytest.skip(f"{DATA / name} is not here")
    return DATA / name


def small(observation, rows=3000):
    """The same with at most so many rows in every part, at random places."""
    parts = []
    for part in observation.parts:
        some = np.sort(RANDOM.choice(len(part), min(len(part), rows), replace=False))
        parts.append(part.select(some))
    return observation.with_parts(parts)


def measured(part, data=None):
    """Everything about the rows that somebody has measured, in the order of the part."""
    names = [name for name in part.quantities if name not in ("field",)]
    all_of_it = part.read(quantities=names, data=data)
    if part.shape[0] == 0:
        return all_of_it
    # A single dish has no baselines.
    is_there = ~np.isnan(all_of_it["uvw"]).any(1) if "uvw" in all_of_it else np.ones(len(part), bool)
    time = all_of_it.get("integration_time")
    if time is not None and time.ndim == 3:
        all_of_it["integration_time"] = np.nanmax(time.reshape(len(time), -1), 1)
    if time is not None:
        is_there &= ~np.isnan(all_of_it["integration_time"])
    return {name: values[is_there] for name, values in all_of_it.items()}


def assert_same(ours, theirs, data=None, without=()):
    """Both have the same numbers in the same order."""
    assert ours.telescope == theirs.telescope
    assert ours.antenna_names == theirs.antenna_names
    np.testing.assert_array_equal(ours.antenna_positions, theirs.antenna_positions)
    assert len(ours.parts) == len(theirs.parts)
    for mine, other in zip(ours.parts, theirs.parts, strict=True):
        np.testing.assert_array_equal(mine.frequencies, other.frequencies)
        np.testing.assert_array_equal(mine.channel_widths, other.channel_widths)
        assert mine.polarizations == other.polarizations
        assert mine.frequency_frame == other.frequency_frame
        for i, name in enumerate(other.data if data is None else [data]):
            a, b = measured(mine, mine.data[i]), measured(other, name)
            for quantity in b.keys() - set(without):
                np.testing.assert_array_equal(a[quantity], b[quantity], err_msg=quantity)


def sorted_rows(observation, data=0):
    """All measured rows by their frequencies and polarizations, in the order of times and antennas. Formats can cut an
    observation into other parts."""
    found = {}
    for part in observation.parts:
        rows = measured(part, part.data[data])
        found.setdefault((*part.frequencies, *part.polarizations), []).append(rows)
    for key, parts in found.items():
        names = set.intersection(*(set(part) for part in parts))
        rows = {name: np.concatenate([part[name] for part in parts]) for name in names}
        first = rows["vis"].reshape(len(rows["vis"]), -1)[:, 0]
        order = [first.imag, first.real, rows["scan"], rows["antenna2"], rows["antenna1"], rows["time"]]
        order = np.lexsort([np.nan_to_num(values) for values in order])
        found[key] = {name: values[order] for name, values in rows.items()}
    return found


def assert_same_rows(ours, theirs, data=0, without=(), tolerance=None):
    """Both have the same rows, in any order and any parts. If one has fewer digits, `tolerance` says how many for each
    quantity."""
    assert ours.telescope == theirs.telescope
    assert ours.antenna_names == theirs.antenna_names
    assert ours.antenna_mounts == theirs.antenna_mounts
    assert ours.time_scale == theirs.time_scale
    assert set(ours.field_frames) == set(theirs.field_frames)
    ours, theirs = sorted_rows(ours, data), sorted_rows(theirs, data)
    assert ours.keys() == theirs.keys()
    for key, wanted in theirs.items():
        missing = wanted.keys() - ours[key].keys()
        # A single dish has none, and some formats have zeros for it.
        assert missing <= {"uvw", *without}
        assert "uvw" not in missing or (wanted["uvw"] == 0).all()
        for name in wanted.keys() - missing - set(without):
            tolerances = (tolerance or {}).get(name, 0)
            np.testing.assert_allclose(ours[key][name], wanted[name], rtol=0, atol=tolerances, err_msg=name)


@pytest.mark.parametrize("name", TABLES + STORES)
def test_everything_becomes_a_measurement_set_v4(name, tmp_path):
    before = small(tv.open(there(name), "numpy"))
    before.write(tmp_path / "new.ps.zarr")
    after = tv.open(tmp_path / "new.ps.zarr", "numpy")
    assert after.format == "Measurement Set v4"
    for data in range(len(before.parts[0].data)):
        assert_same_rows(after, before, data)
    theirs = xradio.open_processing_set(str(tmp_path / "new.ps.zarr"))
    assert len(theirs.children) == len(after.parts)
    for child in theirs.children.values():
        assert [str(issue) for issue in check.check_datatree(child)] == []
    # And back again.
    after.write(tmp_path / "back.ms")
    for data in range(len(before.parts[0].data)):
        assert_same_rows(tv.open(tmp_path / "back.ms", "numpy"), before, data)


@pytest.mark.parametrize("name", TABLES)
def test_measurement_sets_v2_stay_the_same(name, tmp_path):
    before = small(tv.open(there(name), "numpy"))
    before.write(tmp_path / "new.ms")
    after = tv.open(tmp_path / "new.ms", "numpy")
    assert_same(after, before)
    for ours, theirs in zip(after.parts, before.parts, strict=True):
        numbers = ours.read(quantities=["field"])["field"], theirs.read(quantities=["field"])["field"]
        assert [after.field_names[i] for i in numbers[0]] == [before.field_names[i] for i in numbers[1]]


@pytest.mark.parametrize("name", [TABLES[0], TABLES[4], TABLES[6]])
def test_casacore_finds_all_that_the_standard_demands(name, tmp_path):
    path = str(tmp_path / "new.ms")
    small(tv.open(there(name), "numpy"), 100).write(path)
    subtables = ["ANTENNA", "DATA_DESCRIPTION", "FEED", "FIELD", "FLAG_CMD", "HISTORY", "OBSERVATION", "POINTING"]
    subtables += ["POLARIZATION", "PROCESSOR", "SPECTRAL_WINDOW", "STATE"]
    for subtable in ["", *subtables]:
        with ct.table(f"{path}/{subtable}", ack=False) as table:
            for column, wanted in ct.required_ms_desc(subtable or "MAIN").items():
                if column.startswith("_"):
                    continue
                found = table.getcoldesc(column)
                assert found["valueType"] == wanted["valueType"], (subtable, column)
                assert ("ndim" in found) == ("ndim" in wanted), (subtable, column)
                if wanted.get("ndim", -1) > 0:
                    assert found["ndim"] == wanted["ndim"], (subtable, column)
                for keyword in ("QuantumUnits", "MEASINFO"):
                    assert (keyword in found["keywords"]) == (keyword in wanted["keywords"]), (subtable, column)
                if "QuantumUnits" in wanted["keywords"]:
                    assert set(found["keywords"]["QuantumUnits"]) == set(wanted["keywords"]["QuantumUnits"])
                if "MEASINFO" in wanted["keywords"]:
                    assert found["keywords"]["MEASINFO"]["type"] == wanted["keywords"]["MEASINFO"]["type"]
            for column in table.colnames():
                if table.nrows() and table.iscelldefined(column, 0):
                    table.getcell(column, table.nrows() - 1)


def tensors(rows=60, channels=7, polarizations=("XX", "XY", "YX", "YY"), antennas=5):
    """What a part of an observation has, all of it different."""
    pairs = np.array([(a, b) for a in range(antennas) for b in range(a, antennas)])
    rows -= rows % len(pairs)
    antenna1, antenna2 = np.tile(pairs, (rows // len(pairs), 1)).T
    shape = (rows, channels, len(polarizations))
    return {
        "vis": RANDOM.normal(size=(*shape, 2)).astype("f4").view("c8")[..., 0],
        "flags": RANDOM.random(shape) < 0.1,
        "weights": RANDOM.random(shape).astype("f4") + 0.5,
        "uvw": RANDOM.normal(size=(rows, 3)) * 1000,
        "time": 5.1e9 + np.repeat(np.arange(rows // len(pairs)), len(pairs)) * 8.0,
        "integration_time": np.full(rows, 8.0),
        "antenna1": antenna1.astype("i4"),
        "antenna2": antenna2.astype("i4"),
        "field": np.repeat(np.arange(rows // len(pairs)) % 2, len(pairs)).astype("i4"),
        "scan": np.repeat(np.arange(rows // len(pairs)) // 2 + 1, len(pairs)).astype("i4"),
        "frequencies": 1.4e9 + np.arange(channels) * 1e6,
        "channel_widths": np.full(channels, 1e6),
        "frequency_frame": "TOPO",
        "polarizations": list(polarizations),
    }


def observation(parts, library="numpy", **others):
    count = 1 + max(int(part["antenna2"].max()) for part in parts)
    about = {
        "antenna_names": [f"ant{i}" for i in range(count)],
        "antenna_positions": RANDOM.normal(size=(count, 3)) * 100 + [5109224.0, 2006790.0, -3238922.0],
        "antenna_diameters": np.full(count, 13.5),
        "field_names": ["3C286", "target"],
        "field_directions": [[3.539, 0.532], [-1.2, -0.7]],
        "telescope": "MeerKAT",
        "library": library,
    }
    return tv.from_tensors(parts, **(about | others))


def test_tensors_are_an_observation():
    given = tensors()
    made = observation([given])
    part = made.parts[0]
    assert (made.format, made.path, part.path) == ("tensors", None, None)
    assert part.shape == given["vis"].shape
    assert part.data == ["DATA"]
    read = part.read(quantities=part.quantities)
    for name in read.keys() - {"direction"}:
        np.testing.assert_array_equal(read[name], given[name])
    np.testing.assert_array_equal(read["direction"], np.array([[3.539, 0.532], [-1.2, -0.7]])[given["field"]])
    # Any selection is what NumPy says about the tensors.
    rows = RANDOM.permutation(len(part))[:17]
    some = part.read(rows, slice(1, 6, 2), slice(1, 3))
    for name in ("vis", "flags", "weights"):
        np.testing.assert_array_equal(some[name], given[name][rows][:, 1:6:2, 1:3])
    np.testing.assert_array_equal(some["uvw"], given["uvw"][rows])
    # Another process gets the same.
    again = pickle.loads(pickle.dumps(made))
    assert_same(again, made)


def test_a_selection_is_a_part():
    part = tv.open(there(TABLES[0]), "numpy").parts[1]
    rows = np.sort(RANDOM.choice(len(part), 500, replace=False))
    some = part.select(rows, slice(2, 12, 3), ["LR", "LL"])
    whole = part.read(rows, slice(2, 12, 3), ["LR", "LL"], quantities=part.quantities)
    assert some.shape == whole["vis"].shape
    assert some.polarizations == ["LR", "LL"]
    np.testing.assert_array_equal(some.frequencies, part.frequencies[2:12:3])
    for one in (some, pickle.loads(pickle.dumps(some))):
        read = one.read(quantities=one.quantities)
        for name, values in whole.items():
            np.testing.assert_array_equal(read[name], values)
    # Selections of selections.
    few = some.select(slice(100, 200), slice(1, None), 1)
    np.testing.assert_array_equal(few[:]["vis"], whole["vis"][100:200, 1:, 1:])
    assert few.polarizations == ["LL"]
    with pytest.raises(IndexError):
        some.select([500])


def test_tensors_take_the_place_of_what_a_file_has(tmp_path):
    source = tv.open(there(TABLES[0]))
    part = source.parts[0].select(slice(0, 2000))
    old = part.read()
    new = {"vis": old["vis"] * 2, "flags": old["flags"] | (old["vis"].abs() > 0.1), "weights": 3.0}
    changed = part.replace(new)
    for one in (changed, pickle.loads(pickle.dumps(changed))):
        read = one[:]
        assert torch.equal(read["vis"], new["vis"])
        assert torch.equal(read["flags"], new["flags"])
        assert (read["weights"] == 3).all()
        assert torch.equal(read["uvw"], old["uvw"])
    models = part.replace({"vis": {"DATA": old["vis"], "MODEL_DATA": 1.0}})
    assert models.data == ["DATA", "MODEL_DATA"]
    assert (models.read(data="MODEL_DATA")["vis"] == 1).all()
    source.with_parts([models]).write(tmp_path / "new.ms")
    with ct.table(str(tmp_path / "new.ms"), ack=False) as table:
        np.testing.assert_array_equal(table.getcol("DATA"), old["vis"].numpy())
        assert (table.getcol("MODEL_DATA") == 1).all()
        assert "CORRECTED_DATA" not in table.colnames()


def test_tensors_of_several_parts_become_a_measurement_set_v2(tmp_path):
    given = [tensors(), tensors(channels=3, polarizations=("XX", "YY")), tensors(rows=30)]
    given[2]["mixed_polarizations"] = {
        (a, b): [x + y for x in ("RL" if a == 0 else "XY") for y in ("RL" if b == 0 else "XY")]
        for a in range(5)
        for b in range(a, 5)
    }
    made = observation(given)
    path = str(tmp_path / "new.ms")
    made.write(path)
    with ct.table(path, ack=False) as table, ct.table(f"{path}/DATA_DESCRIPTION", ack=False) as kinds:
        assert table.nrows() == 60 + 60 + 30
        start = 0
        for part in given:
            rows = len(part["time"])
            for column, name in {
                "DATA": "vis",
                "FLAG": "flags",
                "WEIGHT_SPECTRUM": "weights",
                "UVW": "uvw",
                "TIME": "time",
                "TIME_CENTROID": "time",
                "EXPOSURE": "integration_time",
                "INTERVAL": "integration_time",
                "ANTENNA1": "antenna1",
                "ANTENNA2": "antenna2",
                "SCAN_NUMBER": "scan",
                "FIELD_ID": "field",
            }.items():
                np.testing.assert_array_equal(table.getcol(column, start, rows), part[name], err_msg=column)
            weight = table.getcol("WEIGHT", start, rows)
            np.testing.assert_allclose(weight, part["weights"].mean(1), rtol=1e-6)
            np.testing.assert_allclose(table.getcol("SIGMA", start, rows), weight**-0.5, rtol=1e-6)
            np.testing.assert_array_equal(table.getcol("FLAG_ROW", start, rows), part["flags"].all((1, 2)))
            start += rows
        # RR to LL, RX to LY, and XX to YY, and all of the same frequencies are one window.
        assert len(set(table.getcol("DATA_DESC_ID", 120, 30))) == 3
        windows, setups = kinds.getcol("SPECTRAL_WINDOW_ID"), kinds.getcol("POLARIZATION_ID")
        assert list(windows) == [0, 1, 0, 0]
        assert list(setups) == [0, 1, 2, 3] or list(setups) == [0, 1, 2, 0]
    with ct.table(f"{path}/FEED", ack=False) as feeds:
        kinds = feeds.getcol("POLARIZATION_TYPE")
        kinds = kinds["array"] if isinstance(kinds, dict) else kinds
        assert np.reshape(kinds, (5, 2)).tolist()[0] in (["R", "L"], ["X", "Y"])


def test_nothing_is_left_when_it_goes_wrong(tmp_path):
    path = tmp_path / "new.ms"
    given = tensors()
    del given["integration_time"]
    with pytest.raises(ValueError, match="integration_time"):
        observation([given]).write(path)
    assert list(tmp_path.iterdir()) == []
    path.write_text("something of somebody")
    with pytest.raises(OSError, match="something already"):
        observation([tensors()]).write(path)
    with pytest.raises(ValueError, match="something else"):
        observation([tensors()]).write(path, overwrite=True)
    assert path.read_text() == "something of somebody"
    with pytest.raises(ValueError, match="what is it to be"):
        observation([tensors()]).write(tmp_path / "new")
    observation([tensors()]).write(tmp_path / "new", "Measurement Set v2")
    observation([tensors()]).write(tmp_path / "new", "Measurement Set v2", overwrite=True)
