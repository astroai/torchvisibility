"""Where fields are that move. For Measurement Sets of version 2, CASA has to agree."""

import shutil

import numpy as np
import pytest
import torchvisibility as tv
import zarr
from casacore.tables import table as open_table
from conftest import DATA
from test_ms4 import STORES
from test_uvh5 import make

CENTERS = "FIELD_PHASE_CENTER_DIRECTION", "FIELD_REFERENCE_CENTER_DIRECTION"
# What `ms.getfielddirmeas("PHASE_DIR", field, time)` of casatools 6.7.0 gives: field, time, two angles.
CASA = {
    "ALMA_uid___A002_X1003af4_X75a3.split.avg.ms": [
        (0, 5173421488.128, -2.624285611039218, -0.21117786883940404),
        (3, 5173421572.224001, -2.624358582534928, -0.2113096443882178),
        (20, 5173421709.76, -2.624123811625618, -0.21116811499214888),
        (29, 5173421776.016001, -2.624111008325227, -0.2110719914800011),
        (29, None, -2.6241112000579916, -0.21107192241029468),
        (2, None, -2.5789798639587325, -0.13742851757309224),
    ],
    "uid___A002_X1015532_X1926f.small.ms": [
        (1, 5179063799.872, 0.018996569315010158, -0.016413209765691335),
        (1, 5179064198.656, 0.019004709774948905, -0.016409221254408187),
        (1, None, 0.01899656506902116, -0.016413211846061704),
    ],
    "uid___A002_Xae00c5_X2e6b.small.ms": [
        (0, 4957186334.35225, -1.6399688272872348, -0.40817775509002396),
        (0, 4957186407.499249, -1.6399525787319522, -0.40817809914850683),
        (0, None, -1.6399847464689998, -0.40817741791254825),
    ],
    "venus_ephem_test.ms": [
        (0, 5053663408.127999, -2.105388860517843, -0.2960772488378293),
        (3, 5053664173.776, -2.1052903208392117, -0.2961119708246067),
        (6, None, -2.1053382931205933, -0.29603063565626175),
    ],
}


@pytest.mark.parametrize("observation", CASA, indirect=True)
def test_same_as_casa(observation):
    ours = tv.open(observation, library="numpy")
    # The ephemeris of the Sun does not say which frame it has. That field 2 has one says the table of the fields.
    frames = {"", "ICRS"} if observation.name.startswith("ALMA") else {"ICRS"}
    assert set(ours.field_frames) == frames
    rows = [part.read(quantities=["direction", "field", "time"]) for part in ours.parts]
    rows = {name: np.concatenate([part[name] for part in rows]) for name in rows[0]}
    for field, time, *expected in CASA[observation.name]:
        if time is None:
            np.testing.assert_allclose(ours.field_directions[field], expected, rtol=0, atol=1e-11)
            continue
        there = (rows["field"] == field) & (rows["time"] == time)
        assert there.any()
        np.testing.assert_allclose(rows["direction"][there], [expected] * there.sum(), rtol=0, atol=1e-11)


@pytest.mark.parametrize("store", STORES, ids=lambda path: f"{path.parent.name}/{path.name[:40]}")
def test_version_4(store):
    """Each row has the direction that the store has for its field, or for its time."""
    ours = tv.open(store, library="numpy")
    for part in ours.parts:
        group = zarr.open_group(part.path, mode="r")
        for data, about in group.attrs["data_groups"].items():
            source = group[about["field_and_source"]]
            names = [name for name in CENTERS if name in source]
            if not names:
                assert "direction" not in part.quantities
                continue
            center, times = source[names[0]], group["time"].shape[0]
            expected = center[...]
            if "time" not in (center.attrs.get("_ARRAY_DIMENSIONS") or center.metadata.dimension_names):
                places = source["field_name"][...].tolist()
                expected = expected[[places.index(name) for name in group["field_name"][...]]]
            found = part.read(quantities=["direction", "field"], data=data)
            assert found["direction"].dtype == np.float64
            np.testing.assert_array_equal(found["direction"], np.repeat(expected, len(part) // times, axis=0))
            assert part.read(slice(3), quantities=["direction"], data=data)["direction"].shape == (min(3, len(part)), 2)
            assert np.isin(ours.field_directions[found["field"]], expected).all()


@pytest.fixture
def venus(tmp_path):
    """A set of version 2 whose table of fields a test can change."""
    source = DATA / "venus_ephem_test.ms"
    if not source.exists():
        pytest.skip(f"{source} is not here")
    copy = tmp_path / "venus.ms"
    copy.mkdir()
    for entry in source.iterdir():
        if entry.name == "FIELD":
            shutil.copytree(entry, copy / "FIELD")
        else:
            (copy / entry.name).symlink_to(entry)
    return copy


def change(venus, **cells):
    """Other values for field 0, which has the first rows."""
    with open_table(str(venus / "FIELD"), readonly=False, ack=False) as table:
        for name, value in cells.items():
            table.putcell(name, 0, value)


def directions_of_first(venus):
    observation = tv.open(venus, library="numpy")
    for part in observation.parts:
        rows = part.read(quantities=["field", "time"])
        places = np.flatnonzero(rows["field"] == 0)
        if len(places):
            first = slice(int(places[0]), int(places[0]) + 1)
            return observation, rows["time"][first], part.read(first, quantities=["direction"])["direction"]
    raise AssertionError("field 0 has no rows")


def test_rates(venus):
    """Without an ephemeris, a direction can still change with time, by rates per second."""
    angles = np.array([[1, 0.5], [1e-6, -2e-6], [3e-9, 1e-9]])
    change(venus, NUM_POLY=2, PHASE_DIR=angles, DELAY_DIR=angles, REFERENCE_DIR=angles, EPHEMERIS_ID=-1)
    observation, time, found = directions_of_first(venus)
    with open_table(str(venus / "FIELD"), ack=False) as table:
        seconds = time - table.getcell("TIME", 0)
    assert seconds > 0
    expected = angles[0] + angles[1] * seconds + angles[2] * seconds**2
    np.testing.assert_allclose(found[0], expected, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(observation.field_directions[0], [1, 0.5])
    change(venus, EPHEMERIS_ID=0)
    with pytest.raises(NotImplementedError, match="ephemeris"):
        directions_of_first(venus)


def test_ephemeris_with_problems(venus):
    """Whoever does not ask for the directions gets everything else."""
    (path,) = (venus / "FIELD").glob("EPHEM*.tab")
    with open_table(str(path), readonly=False, ack=False) as table:
        days = table.getcol("MJD")
        table.putcol("MJD", days + 1000)
    with pytest.raises(OSError, match="does not reach the time"):
        directions_of_first(venus)
    observation = tv.open(venus, library="numpy")
    assert np.isnan(observation.field_directions).all()
    assert len(observation.parts[0][:5]["vis"]) == 5
    with open_table(str(path), readonly=False, ack=False) as table:
        table.putcol("MJD", days[::-1])
    with pytest.raises(OSError, match="make no sense"):
        directions_of_first(venus)
    with open_table(str(path), readonly=False, ack=False) as table:
        table.putcol("MJD", days)
        table.putcolkeyword("RA", "UNIT", "hours")
    with pytest.raises(NotImplementedError, match="hours"):
        directions_of_first(venus)
    shutil.rmtree(path)
    with pytest.raises(FileNotFoundError, match="EPHEM0_"):
        directions_of_first(venus)
    assert tv.open(venus).field_frames == [""] * len(observation.field_names)


def test_uvh5(tmp_path):
    """The file has directions for some times. Nothing describes what is between them, so nobody gets a guess."""
    days = 2459000.5 + np.arange(30) / 86400
    longitudes = np.linspace(1, 1.1, 30)
    mars = {"cat_type": "ephem", "cat_frame": "icrs", "cat_lat": [0.1] * 30, "cat_lon": longitudes.tolist()}
    catalog = {
        "Mars": {"cat_id": 9, "cat_times": days.tolist(), **mars},
        "still": {"cat_id": 4, "cat_type": "sidereal", "cat_frame": "icrs", "cat_lon": 3.5, "cat_lat": 0.5},
        "up": {"cat_id": 10, "cat_type": "unprojected", "cat_frame": "altaz"},
    }
    centers, _ = make(tmp_path / "a.uvh5", catalog=catalog)
    observation = tv.open(tmp_path / "a.uvh5", library="numpy")
    np.testing.assert_array_equal(observation.field_directions, [[1, 0.1], [3.5, 0.5], [0, np.pi / 2]])
    found = observation.parts[0].read(quantities=["direction"])["direction"]
    centers = centers["phase_center_id_array"]
    np.testing.assert_array_equal(found[centers == 4], [[3.5, 0.5]] * (centers == 4).sum())
    np.testing.assert_array_equal(found[centers == 9, 0], longitudes[centers == 9])
    np.testing.assert_array_equal(found[centers == 10], [[0, np.pi / 2]] * (centers == 10).sum())
    for times in days[::-1] + 1e-3, days[:20]:
        catalog["Mars"]["cat_times"] = times.tolist()
        make(tmp_path / "b.uvh5", catalog=catalog)
        with pytest.raises(OSError, match="Mars"):
            tv.open(tmp_path / "b.uvh5").parts[0].read(quantities=["direction"])
