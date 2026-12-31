"""New files, from observations of every format and from tensors: we and the other libraries read the same from them."""

import pickle

import h5py
import numpy as np
import pytest
import torch
import torchvisibility as tv
from astropy.io import fits
from conftest import DATA

try:
    from casacore import tables as ct
except ImportError:  # Nobody has built it for other systems than Linux on x86-64.
    ct = None

xradio = pytest.importorskip("xradio.measurement_set")
check = pytest.importorskip("xradio.schema.check")
RANDOM = np.random.default_rng(6)
needs_casacore = pytest.mark.skipif(ct is None, reason="casacore is not here")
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


def sorted_rows(observation, data=0, joined=False):
    """All measured rows by their frequencies and polarizations, in the order of times and antennas. Formats can cut an
    observation into other parts, and have polarizations in another order. If all parts are `joined`, some rows are only
    there because of another part, and have no visibilities."""
    found = {}
    for part in observation.parts:
        rows = measured(part, part.data[data])
        order = np.argsort(part.polarizations)
        for name in ("vis", "flags", "weights"):
            if name in rows:
                rows[name] = rows[name][..., order]
        if joined:
            some = ((rows["vis"] != 0) | ~rows["flags"] | (rows.get("weights", 1) != 0)).any((1, 2))
            rows = {name: values[some] for name, values in rows.items()}
        key = (*part.frequencies, *np.array(part.polarizations)[order])
        found.setdefault(key, []).append(rows)
    for key, parts in found.items():
        names = set.intersection(*(set(part) for part in parts))
        rows = {name: np.concatenate([part[name] for part in parts]) for name in names}
        first = rows["vis"].reshape(len(rows["vis"]), -1)[:, 0]
        # The last one counts most. Some formats have no scans.
        order = [first.imag, first.real, *([rows["scan"]] if "scan" in rows and not joined else [])]
        order += [rows["antenna2"], rows["antenna1"], rows["time"]]
        order = np.lexsort([np.nan_to_num(values) for values in order])
        found[key] = {name: values[order] for name, values in rows.items()}
    return found


def assert_same_rows(ours, theirs, data=0, without=(), tolerance=None, joined=False):
    """Both have the same rows, in any order and any parts. If one has fewer digits, `tolerance` says how many for each
    quantity."""
    assert ours.telescope == theirs.telescope
    assert ours.antenna_names == theirs.antenna_names
    assert ours.antenna_mounts == theirs.antenna_mounts
    assert ours.time_scale == theirs.time_scale
    assert set(ours.field_frames) == set(theirs.field_frames)
    np.testing.assert_allclose(ours.antenna_positions, theirs.antenna_positions, atol=1e-7)
    ours, theirs = sorted_rows(ours, data, joined), sorted_rows(theirs, data, joined)
    assert len(ours) == len(theirs)
    for (key, found), (other, wanted) in zip(sorted(ours.items()), sorted(theirs.items()), strict=True):
        # FITS adds the first frequency to all of them, so the last digits can be others.
        assert key == pytest.approx(other, rel=1e-15) if joined else key == other
        missing = wanted.keys() - found.keys()
        # A single dish has none, and some formats have zeros for it.
        assert missing <= {"uvw", *without}
        assert "uvw" not in missing or (wanted["uvw"] == 0).all()
        for name in wanted.keys() - missing - set(without):
            most = (tolerance or {}).get(name, 0)
            np.testing.assert_allclose(found[name], wanted[name], rtol=0, atol=most, err_msg=name)


# How many digits stay: times are Julian Dates, and FITS has all in degrees, seconds of light and numbers of 32 bits.
JOINED = {
    ".uvh5": {"time": 3e-5},
    ".uvfits": {"time": 2e-6, "uvw": 1e-7, "integration_time": 1e-4, "direction": 1e-15},
}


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


@pytest.mark.parametrize("ending", JOINED)
@pytest.mark.parametrize(
    "name",
    [
        *TABLES,
        *STORES,
        "rasg/visibility_data/VLBA/mojave.uvfits",
        "rasg/visibility_data/MWA/1133866760.uvfits",
        "rasg/visibility_data/Simulated/simulated_bda_file.uvh5",
        "rasg/visibility_data/HERA/zen.2458432.34569.uvh5",
    ],
)
def test_everything_becomes_a_single_file(name, ending, tmp_path):
    before = small(tv.open(there(name), "numpy"), 500)
    if ending == ".uvfits":
        # All parts have as many channels there.
        before = before.with_parts([part for part in before.parts if part.shape[1] == before.parts[0].shape[1]])
        if set(before.field_frames) == {"AZEL"}:
            with pytest.raises(NotImplementedError, match='UVFITS cannot have directions in the frame "AZEL"'):
                before.write(tmp_path / "new.uvfits")
            return
    before.write(tmp_path / f"new{ending}")
    after = tv.open(tmp_path / f"new{ending}", "numpy")
    assert (after.format, len(after.parts)) == (ending[1:].upper(), len(before.parts))
    assert_same_rows(after, before, without=("scan",), tolerance=JOINED[ending], joined=True)
    # What has been in such a file once stays as it is.
    after.write(tmp_path / f"again{ending}")
    assert_same_rows(tv.open(tmp_path / f"again{ending}", "numpy"), after, tolerance=JOINED[ending], joined=True)


@pytest.mark.parametrize("ending", JOINED)
@pytest.mark.parametrize("name", ["SNR_G55_10s.split.ms", "small_meerkat.ms", "small_lofar.ms"])
@pytest.mark.filterwarnings("ignore")
def test_pyuvdata_finds_the_same_in_a_new_file(name, ending, tmp_path):
    pyuvdata = pytest.importorskip("pyuvdata")
    ours, theirs = pyuvdata.UVData(), pyuvdata.UVData()
    theirs.read(str(there(name)), data_column="DATA", check_autos=False)
    tv.open(there(name)).write(tmp_path / f"new{ending}")
    ours.read(str(tmp_path / f"new{ending}"), check_autos=False)
    ours.reorder_pols("AIPS")
    theirs.reorder_pols("AIPS")
    order, other = (np.lexsort((uv.ant_2_array, uv.ant_1_array, uv.time_array.round(8))) for uv in (ours, theirs))
    # Its own reader of tables gives antennas the numbers of their places too, but does not begin where we do in FITS.
    start = ours.telescope.antenna_numbers.min()
    for name in ("ant_1_array", "ant_2_array"):
        np.testing.assert_array_equal(getattr(ours, name)[order] - start, getattr(theirs, name)[other])
    for name in ("data_array", "flag_array", "nsample_array"):
        np.testing.assert_array_equal(getattr(ours, name)[order], getattr(theirs, name)[other], err_msg=name)
    np.testing.assert_allclose(ours.integration_time[order], theirs.integration_time[other], rtol=1e-7)
    np.testing.assert_allclose(ours.uvw_array[order], theirs.uvw_array[other], rtol=0, atol=1e-7)
    np.testing.assert_allclose(ours.time_array[order], theirs.time_array[other], rtol=0, atol=1e-9)
    np.testing.assert_allclose(ours.freq_array, theirs.freq_array, rtol=1e-15)
    np.testing.assert_allclose(ours.channel_width, theirs.channel_width, rtol=1e-7)
    np.testing.assert_array_equal(ours.flex_spw_id_array - ours.spw_array[0], theirs.flex_spw_id_array)
    # What it calculates with tables about the wobble of the Earth is at most a second of arc away.
    ra, dec, angle = ours.phase_center_app_ra, ours.phase_center_app_dec, ours.phase_center_frame_pa
    ours._set_app_coords_helper()
    second = np.radians(1 / 3600)
    assert np.abs((np.exp(1j * ra) - np.exp(1j * ours.phase_center_app_ra)) * np.cos(dec)).max() < second
    assert np.abs(dec - ours.phase_center_app_dec).max() < second
    # Its angle is that of a line of half a degree, which close to the pole is another one.
    assert np.abs(np.angle(np.exp(1j * (angle - ours.phase_center_frame_pa)))).max() < 500 * second


@pytest.mark.parametrize("name", TABLES)
def test_measurement_sets_v2_stay_the_same(name, tmp_path):
    before = small(tv.open(there(name), "numpy"))
    before.write(tmp_path / "new.ms")
    after = tv.open(tmp_path / "new.ms", "numpy")
    assert_same(after, before)
    for ours, theirs in zip(after.parts, before.parts, strict=True):
        numbers = ours.read(quantities=["field"])["field"], theirs.read(quantities=["field"])["field"]
        assert [after.field_names[i] for i in numbers[0]] == [before.field_names[i] for i in numbers[1]]


@needs_casacore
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


@needs_casacore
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


@needs_casacore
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


def test_rounded_visibilities(tmp_path):
    """Dysco keeps what is not flagged, in a third of the room."""
    given = [tensors(rows=600, channels=32), tensors(rows=195, channels=32)]
    given[1]["time"] += 1e4
    for part in given:
        # Strong interference that is flagged takes nothing away from the others.
        part["vis"][part["flags"]] *= 1e6
        part["weights"][:] = part["weights"][..., :1]
    observation(given).write(tmp_path / "a.ms", compress=tv.Dysco())
    table = tv.Table(tmp_path / "a.ms")
    assert table["DATA"].manager == table["WEIGHT_SPECTRUM"].manager == "DyscoStMan"
    (part,), start = tv.open(tmp_path / "a.ms", "numpy").parts, 0
    for wanted in given:
        found, flags = part[start : start + len(wanted["time"])], wanted["flags"]
        start += len(flags)
        np.testing.assert_array_equal(found["flags"], flags)
        assert np.isnan(found["vis"][flags]).all()
        lost = np.abs(found["vis"] - wanted["vis"])[~flags]
        assert lost.max() < 0.05 and np.sqrt(np.mean(lost**2)) < 0.004
        np.testing.assert_allclose(found["weights"], wanted["weights"], atol=1.5 / 4000)
    # Some rows in any order. All others stay as they are.
    (part,) = tv.open(tmp_path / "a.ms", "numpy", mode="r+").parts
    before = part[:]["vis"]
    part[[7, 300, 11]] = {"vis": 0.6 + 0.8j}
    after = part[:]["vis"]
    np.testing.assert_allclose(after[[7, 300, 11]], 0.6 + 0.8j, atol=0.01)
    others = np.setdiff1d(np.arange(len(part)), [7, 300, 11])
    np.testing.assert_array_equal(after[others], before[others])


def test_what_dysco_cannot_have(tmp_path):
    made = observation([tensors()])
    with pytest.raises(NotImplementedError, match="only a Measurement Set v2"):
        made.write(tmp_path / "a.uvh5", compress=tv.Dysco())
    with pytest.raises(NotImplementedError, match="files of their own"):
        observation([tensors(), tensors(channels=3)]).write(tmp_path / "a.ms", compress=tv.Dysco())
    with pytest.raises(ValueError, match="with itself are .* too strong"):
        part = tensors(rows=600)
        part["vis"][part["antenna1"] == part["antenna2"]] *= 1000
        observation([part]).write(tmp_path / "a.ms", compress=tv.Dysco(normalization="AF"))
    assert not list(tmp_path.iterdir())
    for wrong in (
        {"bits": 5},
        {"weight_bits": 0},
        {"normalization": "FA"},
        {"distribution": "Normal"},
        {"truncation": 0},
    ):
        with pytest.raises(ValueError):
            tv.Dysco(**wrong)
    with pytest.raises(ValueError, match="degrees of freedom"):
        tv.Dysco(distribution="StudentT")
    assert repr(tv.Dysco(8)) == 'Dysco(8, 12, normalization="RF", distribution="TruncatedGaussian", truncation=2.5)'


@pytest.mark.parametrize("ending", JOINED)
def test_parts_share_their_rows(ending, tmp_path):
    """What one part does not have has a flag and no weight, in every way in which parts can differ."""
    given = [tensors(), tensors(polarizations=("YY", "XX"))]
    given[1]["frequencies"] += 1e8
    for name in ("time", "uvw", "antenna1", "antenna2", "integration_time", "field"):
        given[1][name] = given[0][name]
    # The second one has none of the first time, two rows with another length in between, and one of its own at the end.
    given[1] = {name: values[15:] if len(values) == 60 else values for name, values in given[1].items()}
    given[1]["uvw"] = given[1]["uvw"].copy()
    given[1]["uvw"][3:5] += 1
    given[1]["time"] = np.append(given[1]["time"][:-1], 5.2e9)
    observation(given).write(tmp_path / f"new{ending}")
    found = [part.read(quantities=part.quantities) for part in tv.open(tmp_path / f"new{ending}", "numpy").parts]
    names = tv.open(tmp_path / f"new{ending}", "numpy").parts[0].polarizations
    assert sorted(names) == ["XX", "XY", "YX", "YY"]
    assert found[0]["vis"].shape == found[1]["vis"].shape == (60 + 2 + 1, 7, 4)
    time = found[0]["time"]
    np.testing.assert_array_equal(time, found[1]["time"])
    assert (np.diff(time) >= 0).all()
    for part, own in zip(given, found, strict=True):
        there = (own["weights"] != 0).any((1, 2))
        assert there.sum() == len(part["time"])
        places = [names.index(name) for name in part["polarizations"]]
        # Rows at one time are in the order in which they came first.
        order = np.lexsort((own["antenna2"][there], own["antenna1"][there], time[there].round(3)))
        wanted = np.lexsort((part["antenna2"], part["antenna1"], part["time"]))
        for name in ("vis", "flags", "weights"):
            values = own[name][there][order]
            np.testing.assert_array_equal(values[..., places], part[name][wanted], err_msg=name)
            others = np.delete(values, places, -1)
            assert (others == (name == "flags")).all()
        np.testing.assert_allclose(own["uvw"][there][order], part["uvw"][wanted], atol=1e-7)
        assert own["flags"][~there].all() and not own["vis"][~there].any()


def test_numbers_of_64_bits_stay(tmp_path):
    given = tensors()
    given["vis"] = given["vis"].astype("c16") + 1e-12
    observation([given]).write(tmp_path / "new.uvh5")
    np.testing.assert_array_equal(tv.open(tmp_path / "new.uvh5", "numpy").parts[0][:]["vis"], given["vis"])


def test_new_files_follow_their_standards(tmp_path):
    """Other programs look at more than what we read."""
    given = tensors(polarizations=("RR", "LR", "RL"))
    given["frequencies"], given["channel_widths"] = given["frequencies"][::-1], -given["channel_widths"]
    old = {"field_frames": "B1950", "antenna_mounts": ["ALT-AZ", "", "X-Y", "EQUATORIAL", "SPINNING"]}
    made = observation([given], field_names=["it's", "target"], time_scale="TAI", **old)
    made.write(tmp_path / "new.uvfits")
    after = tv.open(tmp_path / "new.uvfits", "numpy")
    assert after.antenna_mounts == ["ALT-AZ", "", "X-Y", "EQUATORIAL", ""]
    assert (after.field_names, after.field_frames, after.time_scale) == (["it's", "target"], ["B1950"] * 2, "TAI")
    # The polarization LL is between the others.
    assert after.parts[0].polarizations == ["RR", "LL", "RL", "LR"]
    np.testing.assert_allclose(after.parts[0].frequencies, given["frequencies"], rtol=1e-15)
    np.testing.assert_array_equal(after.parts[0].channel_widths, given["channel_widths"])
    with fits.open(tmp_path / "new.uvfits") as file:
        file.verify("exception")
        assert [hdu.name for hdu in file] == ["PRIMARY", "AIPS AN", "AIPS FQ", "AIPS SU"]
        header, antennas, sources = file[0].header, file["AIPS AN"], file["AIPS SU"].data
        assert (header["SPECSYS"], header["BUNIT"], header["DATE-OBS"]) == ("TOPOCENT", "UNCALIB", "2020-06-27")
        assert (antennas.header["TIMESYS"], antennas.header["RDATE"]) == ("IAT", "2020-06-27")
        data = file[0].data
        np.testing.assert_array_equal(data["BASELINE"], 256 * (given["antenna1"] + 1) + given["antenna2"] + 1)
        assert "".join(antennas.data["POLTYA"]) == "RRRRR" and "".join(antennas.data["POLTYB"]) == "LLLLL"
        time = pytest.importorskip("astropy.time").Time("2020-06-27", scale="utc")
        time.delta_ut1_utc = 0
        assert antennas.header["GSTIA0"] == pytest.approx(time.sidereal_time("apparent", "greenwich").deg, abs=1e-4)
        # In 70 years, the axis of the Earth has moved by a third of a degree.
        assert 0.05 < np.abs(sources["DECAPP"] - sources["DECEPO"]).max() < 0.4
    made.write(tmp_path / "new.uvh5")
    assert tv.open(tmp_path / "new.uvh5").parts[0].frequency_frame == "TOPO"
    with h5py.File(tmp_path / "new.uvh5") as file:
        # Both have the same directions, and one also has the second that light needs around the Earth.
        apparent = np.degrees([file["Header/phase_center_app_ra"][15], file["Header/phase_center_app_dec"][15]])
        np.testing.assert_allclose(apparent % 360, [sources["RAAPP"][1], sources["DECAPP"][1] % 360], atol=2e-4)


@pytest.mark.filterwarnings("ignore")
def test_antennas_on_several_continents(tmp_path):
    """Their middle is deep in the Earth, so UVFITS counts from its centre."""
    pyuvdata = pytest.importorskip("pyuvdata")
    positions = RANDOM.normal(size=(5, 3))
    positions *= 6.37e6 / np.linalg.norm(positions, axis=1, keepdims=True)
    observation([tensors()], antenna_positions=positions).write(tmp_path / "new.uvfits")
    with fits.open(tmp_path / "new.uvfits") as file:
        antennas = file["AIPS AN"]
        assert [antennas.header[f"ARRAY{axis}"] for axis in "XYZ"] == [0, 0, 0]
        np.testing.assert_array_equal(antennas.data["STABXYZ"], positions)
    np.testing.assert_array_equal(tv.open(tmp_path / "new.uvfits", "numpy").antenna_positions, positions)
    theirs = pyuvdata.UVData()
    theirs.read(str(tmp_path / "new.uvfits"), run_check=False)
    found = theirs.telescope.antenna_positions + theirs.telescope._location.xyz()
    np.testing.assert_allclose(found, positions, atol=1e-6)


@pytest.mark.parametrize("ending", [".ms", ".ps.zarr", *JOINED])
def test_some_positions_are_not_known(ending, tmp_path):
    """GILDAS writes no positions, and no header of FITS can have a NaN."""
    some = observation([tensors()]).antenna_positions.copy()
    some[2] = np.nan
    for i, positions in enumerate([some, np.full_like(some, np.nan)]):
        path = tmp_path / f"{i}{ending}"
        observation([tensors()], antenna_positions=positions).write(path)
        found = tv.open(path, "numpy")
        np.testing.assert_allclose(found.antenna_positions, positions, atol=1e-7)
        assert not np.isnan(found.parts[0].read(quantities=["uvw"])["uvw"]).any()


def test_some_things_have_no_place_in_a_format(tmp_path):
    def fails(match, ending=".uvfits", parts=None, **others):
        with pytest.raises(NotImplementedError, match=match):
            observation(parts or [tensors()], **others).write(tmp_path / f"new{ending}")
        assert list(tmp_path.iterdir()) == []

    fails("one part has 7 channels and another one 3", parts=[tensors(), tensors(channels=3)])
    uneven = tensors()
    uneven["frequencies"][3] += 1e4
    fails("not at equal steps", parts=[uneven])
    fails("not as wide as the steps", parts=[tensors() | {"channel_widths": np.full(7, 5e5)}])
    fails("frames J2000 and ICRS", field_frames=["J2000", "ICRS"])
    fails("UTC or TAI", time_scale="TT")
    other = tensors() | {"frequency_frame": "LSRK"}
    for ending in JOINED:
        fails('directions? in the frame "?GALACTIC', ending, field_frames="GALACTIC")
        fails("only Measurement Sets have the polarization RX", ending, parts=[tensors(polarizations=("RX", "LY"))])
        fails('the frames "TOPO" and "LSRK"', ending, parts=[tensors(), other])
        pairs = {(a, b): ["RR", "RL", "LR", "LL"] for a in range(5) for b in range(a, 5)}
        fails("antennas have different polarizations", ending, parts=[tensors() | {"mixed_polarizations": pairs}])


@pytest.mark.parametrize("ending", JOINED)
def test_a_file_only_replaces_one_of_its_format(ending, tmp_path):
    path = tmp_path / f"new{ending}"
    path.write_text("something of somebody, and more than nine letters")
    with pytest.raises(OSError, match="something already"):
        observation([tensors()]).write(path)
    with pytest.raises(ValueError, match="something else"):
        observation([tensors()]).write(path, overwrite=True)
    assert path.read_text().startswith("something of somebody")
    path.unlink()
    first, second = observation([tensors()]), observation([tensors()])
    first.write(path)
    before = tv.open(path, "numpy")
    second.write(path, overwrite=True)
    # Whoever has opened the first one still has it.
    np.testing.assert_array_equal(before.parts[0][:]["uvw"], before.parts[0][:]["uvw"])
    assert_same_rows(tv.open(path, "numpy"), second, without=("scan",), tolerance=JOINED[ending], joined=True)
    assert list(tmp_path.iterdir()) == [path]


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
