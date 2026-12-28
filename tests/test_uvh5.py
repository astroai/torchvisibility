"""UVH5 has to give what pyuvdata reads."""

import json
import pickle
import shutil

import h5py
import numpy as np
import pytest
import torchvisibility as tv
from conftest import DATA
from uvdata_compare import assert_same_observation, assert_same_sections, read

FILES = sorted(DATA.glob("rasg/visibility_data/**/*.uvh5"))


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("path", FILES, ids=lambda path: path.name)
def test_real_files(path):
    """Correlators write whole numbers of 32 bits, of which complex64 has only some."""
    with h5py.File(path) as file:
        is_exact = file["Data/visdata"].dtype.names != ("r", "i") or file["Data/visdata"].dtype["r"].kind == "f"
    dtype = tv.open(path).parts[0].read(slice(1))["vis"].numpy().dtype
    assert is_exact or dtype == np.complex128
    assert_same_observation(path, data_array_dtype=dtype)
    for part in tv.open(path).parts:
        assert_same_sections(part)


@pytest.fixture
def vla():
    """The same observation as a Measurement Set."""
    path = DATA / "rasg/visibility_data/VLA/day2_TDEM0003_10s_norx_1src_1spw.ms"
    if not path.exists():
        pytest.skip(f"{path} is not here")
    return path


@pytest.mark.filterwarnings("ignore")
def test_same_as_measurement_set(vla, tmp_path):
    """pyuvdata has turned all signs to write this file, and we turn them back."""
    read(vla).write_uvh5(tmp_path / "vla.uvh5", run_check=False)
    ms, uvh5 = tv.open(vla, library="numpy"), tv.open(tmp_path / "vla.uvh5", library="numpy")
    np.testing.assert_allclose(uvh5.field_directions, ms.field_directions, rtol=1e-12)
    assert uvh5.field_frames == ms.field_frames
    (a,), (b,) = ms.parts, uvh5.parts
    np.testing.assert_array_equal(a.frequencies, b.frequencies)
    first, second = a.read(quantities=a.quantities), b.read(quantities=b.quantities)
    # pyuvdata has other names for the antennas, but they are at the same places.
    apart = np.linalg.norm(uvh5.antenna_positions[:, None] - ms.antenna_positions, axis=-1)
    assert apart.min(axis=1).max() < 1e-6
    keys = [
        list(zip(np.round(found["time"] * 100), places[found["antenna1"]], places[found["antenna2"]]))
        for places, found in [(np.arange(len(ms.antenna_names)), first), (apart.argmin(axis=1), second)]
    ]
    known = {key: row for row, key in enumerate(keys[0])}
    rows = [known[key] for key in keys[1]]
    assert sorted(rows) == list(range(len(a)))
    pols = [a.polarizations.index(name) for name in b.polarizations]
    for name in ("vis", "flags", "weights"):
        np.testing.assert_array_equal(second[name], first[name][rows][:, :, pols], err_msg=name)
    np.testing.assert_allclose(second["uvw"], first["uvw"][rows], rtol=1e-12)
    np.testing.assert_allclose(second["time"], first["time"][rows], rtol=0, atol=1e-4)


def make(path, windows=(1, 1, 1, 1, 2, 2, 2), catalog=True, **others):
    """A file with everything that the real ones lack."""
    random = np.random.default_rng(3)
    rows, channels, polarizations, antennas = 30, len(windows), 2, 5
    numbers = np.array([3, 11, 12, 70, 1000])
    shape = (rows, channels, polarizations)
    vis = random.normal(size=(*shape, 2)).view(np.complex128)[..., 0].astype(np.complex64)
    header = {
        "telescope_name": np.bytes_("TEST"),
        "instrument": np.bytes_("TEST"),
        "history": np.bytes_(""),
        "vis_units": np.bytes_("Jy"),
        "latitude": -30.7,
        "longitude": 21.4,
        "altitude": 1050.0,
        "antenna_names": np.array([f"A{number}" for number in numbers], dtype="S8"),
        "antenna_numbers": numbers,
        "antenna_positions": random.normal(size=(antennas, 3)) * 100,
        "Nants_telescope": antennas,
        "ant_1_array": random.choice(numbers, rows),
        "ant_2_array": random.choice(numbers, rows),
        "time_array": 2459000.5 + np.arange(rows) / 86400,
        "integration_time": random.random(rows),
        "uvw_array": random.normal(size=(rows, 3)) * 100,
        "freq_array": 1e8 + 1e5 * np.arange(channels) + 1e7 * np.array(windows),
        "channel_width": 1e5 * np.array(windows),
        "flex_spw_id_array": np.array(windows),
        "spw_array": np.unique(windows),
        "polarization_array": np.array([-5, -6]),
        "phase_center_id_array": random.choice([4, 9, 10], rows),
        **others,
    }
    with h5py.File(path, "w") as file:
        for name, value in header.items():
            if value is not None:
                file[f"Header/{name}"] = value
        for name, value in {
            "4/cat_name": np.bytes_("3C286"),
            "4/cat_type": np.bytes_("sidereal"),
            "4/cat_frame": np.bytes_("fk5"),
            "4/cat_epoch": 2000.0,
            "4/cat_lon": 3.5,
            "4/cat_lat": 0.5,
            "9/cat_name": np.bytes_("Mars"),
            "9/cat_type": np.bytes_("ephem"),
            "9/cat_frame": np.bytes_("icrs"),
            "9/cat_times": header["time_array"],
            "9/cat_lon": np.linspace(1.5, 1.6, rows),
            "9/cat_lat": np.linspace(0.1, 0.2, rows),
            "10/cat_name": np.bytes_("up"),
            "10/cat_type": np.bytes_("unprojected"),
            "10/cat_frame": np.bytes_("altaz"),
        }.items():
            if catalog is True:
                file[f"Header/phase_center_catalog/{name}"] = value
        for name, value in (catalog if isinstance(catalog, dict) else {}).items():
            file[f"Header/phase_center_catalog/{name}"] = np.bytes_(json.dumps(value))
        file["Data/visdata"] = vis
        file["Data/flags"] = random.random(shape) > 0.7
        file["Data/nsamples"] = random.random(shape).astype(np.float32)
    return header, vis


def test_windows_and_fields(tmp_path):
    header, vis = make(tmp_path / "a.uvh5")
    observation = tv.open(tmp_path / "a.uvh5", library="numpy")
    assert observation.field_names == ["up", "3C286", "Mars"]  # in the order of the alphabet: 10, 4, 9
    np.testing.assert_array_equal(observation.field_directions, [[0, np.pi / 2], [3.5, 0.5], [1.5, 0.1]])
    assert observation.field_frames == ["AZEL", "J2000", "ICRS"]
    assert observation.antenna_diameters is None
    assert [part.shape for part in observation.parts] == [(30, 4, 2), (30, 3, 2)]
    for part, channels in zip(observation.parts, (slice(0, 4), slice(4, 7))):
        np.testing.assert_array_equal(part.frequencies, header["freq_array"][channels])
        np.testing.assert_array_equal(part.channel_widths, header["channel_width"][channels])
        found = part.read(quantities=part.quantities)
        np.testing.assert_array_equal(found["vis"], vis[:, channels].conj())
        assert [{0: 10, 1: 4, 2: 9}[field] for field in found["field"]] == header["phase_center_id_array"].tolist()
        moves = found["field"] == 2
        mars = np.transpose([np.linspace(1.5, 1.6, 30), np.linspace(0.1, 0.2, 30)])
        np.testing.assert_array_equal(found["direction"][moves], mars[moves])
        still = observation.field_directions[found["field"][~moves]]
        np.testing.assert_array_equal(found["direction"][~moves], still)
        assert [header["antenna_numbers"][i] for i in found["antenna1"]] == header["ant_1_array"].tolist()
        assert_same_sections(part)


def test_older_files(tmp_path):
    """The catalog was once written as JSON, and files without one have a single field."""
    catalog = {
        "3C286": {"cat_id": 4, "cat_type": "sidereal", "cat_frame": "icrs", "cat_lon": 3.5, "cat_lat": 0.5},
        "drift": {"cat_id": 9, "cat_type": "driftscan", "cat_frame": "altaz"},
        "last": {"cat_id": 10, "cat_type": "ephem", "cat_frame": "icrs", "cat_lon": [1, 2], "cat_lat": [0.1, 0.2]},
    }
    make(tmp_path / "json.uvh5", catalog=catalog)
    observation = tv.open(tmp_path / "json.uvh5", library="numpy")
    assert observation.field_names == list(catalog)
    np.testing.assert_array_equal(observation.field_directions, [[3.5, 0.5], [0, np.pi / 2], [1, 0.1]])
    phased = {"phase_type": np.bytes_("phased"), "phase_center_ra": 1.0, "phase_center_dec": 0.5}
    options = {"catalog": False, "phase_center_id_array": None, "object_name": np.bytes_("one")}
    make(tmp_path / "phased.uvh5", phase_center_frame=np.bytes_("fk5"), phase_center_epoch=2000.0, **phased, **options)
    observation = tv.open(tmp_path / "phased.uvh5", library="numpy")
    assert (observation.field_names, observation.field_frames) == (["one"], ["J2000"])
    np.testing.assert_array_equal(observation.field_directions, [[1, 0.5]])
    assert not observation.parts[0].read(quantities=["field"])["field"].any()
    make(tmp_path / "drift.uvh5", phase_type=np.bytes_("drift"), **options)
    assert tv.open(tmp_path / "drift.uvh5").field_frames == ["AZEL"]


def test_what_it_refuses(tmp_path):
    for i, (options, message) in enumerate(
        [
            ({"windows": (1, 2, 1)}, "do not follow each other"),
            ({"telescope_frame": np.bytes_("mcmf")}, "not on the Earth"),
            ({"flex_spw_polarization_array": np.array([-5])}, "polarizations of its own"),
        ]
    ):
        make(tmp_path / f"{i}.uvh5", **options)
        with pytest.raises(NotImplementedError, match=message):
            tv.open(tmp_path / f"{i}.uvh5")
    make(tmp_path / "antenna.uvh5", ant_1_array=np.full(30, 5))
    part = tv.open(tmp_path / "antenna.uvh5").parts[0]
    with pytest.raises(OSError, match="antenna.uvh5: there is no antenna with the number 5"):
        part.read(quantities=["antenna1"])
    make(tmp_path / "short.uvh5", ant_1_array=np.full(20, 3))
    with pytest.raises(OSError, match="ant_1_array has the shape"):
        tv.open(tmp_path / "short.uvh5")
    with h5py.File(tmp_path / "other.h5", "w") as file:
        file["x"] = 1
    with pytest.raises(NotImplementedError, match="no visibilities as in UVH5"):
        tv.open(tmp_path / "other.h5")


def test_a_file_that_is_still_written(tmp_path):
    """A correlator adds rows, and lets others read. Its file can only be opened by those who know that."""
    rows = ["ant_1_array", "ant_2_array", "time_array", "integration_time", "uvw_array", "phase_center_id_array"]
    rows = [f"Header/{name}" for name in rows] + ["Data/visdata", "Data/flags", "Data/nsamples"]
    header, vis = make(tmp_path / "whole.uvh5")
    path = tmp_path / "grows.uvh5"
    with h5py.File(tmp_path / "whole.uvh5") as whole, h5py.File(path, "w", libver="latest") as file:

        def begin(name, item):
            if name in rows:
                file.create_dataset(name, data=item[:20], maxshape=(None, *item.shape[1:]), chunks=(4, *item.shape[1:]))
            elif isinstance(item, h5py.Dataset):
                whole.copy(name, file, name=name)

        whole.visititems(begin)
        file.swmr_mode = True
        with pytest.raises(OSError, match="while_written=True"):
            tv.open(path)
        first = tv.open(path, library="numpy", while_written=True).parts[0]
        for name in rows:
            file[name].resize(30, axis=0)
            file[name][20:] = whole[name][20:]
            file[name].flush()
        # What is open keeps its rows, and another process opens the file again.
        for part in (first, pickle.loads(pickle.dumps(first))):
            count = len(part)
            assert count == (20 if part is first else 30)
            found = part.read(quantities=["vis", "antenna1", "time"])
            np.testing.assert_array_equal(found["vis"], vis[:count, :4].conj())
            assert [header["antenna_numbers"][i] for i in found["antenna1"]] == header["ant_1_array"][:count].tolist()
    # The program is done, so nobody has to ask for it.
    assert len(tv.open(path).parts[0]) == 30


def test_a_file_that_nobody_has_closed(tmp_path):
    """The program that wrote it was killed, and its mark is still there."""
    make(tmp_path / "a.uvh5")
    with h5py.File(tmp_path / "a.uvh5") as whole, h5py.File(tmp_path / "b.uvh5", "w", libver="latest") as file:
        for name in whole:
            whole.copy(name, file)
        file.flush()
        shutil.copy(tmp_path / "b.uvh5", tmp_path / "c.uvh5")
    right = tv.open(tmp_path / "a.uvh5", "numpy").parts[0].read()
    with pytest.raises(OSError, match="ended without closing it"):
        tv.open(tmp_path / "c.uvh5")
    found = tv.open(tmp_path / "c.uvh5", "numpy", while_written=True).parts[0].read()
    np.testing.assert_array_equal(found["vis"], right["vis"])
