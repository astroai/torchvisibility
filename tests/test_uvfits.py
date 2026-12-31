"""UVFITS has to give what pyuvdata reads, and what is in the Measurement Set of the same observation."""

import io
import tomllib

import astropy.io.fits as fits
import numpy as np
import pytest
import torchvisibility as tv
from astropy.time import Time
from conftest import ROOT
from uvdata_compare import assert_same_observation, assert_same_sections

RASG = ["rasg"]
STATIONS = {
    "FD": -103.9,
    "HN": -72.0,
    "KP": -111.6,
    "LA": -106.2,
    "MK": -155.5,
    "NL": -91.6,
    "OV": -118.3,
    "PT": -108.1,
}
RANDOM = np.random.default_rng(1)


@pytest.mark.parametrize("observation", RASG, indirect=True)
def test_real_files(observation):
    files = sorted(observation.rglob("*.uvfits"))
    assert len(files) == 10
    for path in files:
        assert_same_observation(path)
        for part in tv.open(path).parts:
            assert_same_sections(part)


@pytest.mark.parametrize("observation", ["rasg/visibility_data/VLA"], indirect=True)
def test_same_as_measurement_set(observation):
    """CASA has written the same observation in both formats, so both mean the same with their signs."""
    name = "day2_TDEM0003_10s_norx_1src_1spw"
    ms, uvfits = (tv.open(observation / f"{name}{ending}", library="numpy") for ending in (".ms", ".uvfits"))
    np.testing.assert_allclose(ms.field_directions, uvfits.field_directions)
    (a,), (b,) = ms.parts, uvfits.parts
    assert ms.field_frames == uvfits.field_frames
    np.testing.assert_array_equal(a.frequencies, b.frequencies)
    assert a.frequency_frame == b.frequency_frame == "TOPO"
    # The polarizations have another order.
    order = [b.polarizations.index(name) for name in a.polarizations]
    first, second = a.read(quantities=a.quantities), b.read(quantities=b.quantities)
    for quantity in ["vis", "flags", "weights"]:
        np.testing.assert_array_equal(first[quantity], second[quantity][:, :, order])
    for quantity in ["uvw", "time"]:
        np.testing.assert_array_equal(first[quantity], second[quantity])
    # The lists of antennas differ as well, but not where the antennas are.
    for quantity in ["antenna1", "antenna2"]:
        places = ms.antenna_positions[first[quantity]], uvfits.antenna_positions[second[quantity]]
        np.testing.assert_allclose(*places, atol=1e-6)


def of_other_programs():
    with open(ROOT / "corpus.toml", "rb") as file:
        return [entry["name"] for entry in tomllib.load(file)["file"] if entry["kind"] == "uvfits"]


@pytest.mark.parametrize("observation", of_other_programs(), indirect=True)
def test_files_of_other_programs(observation):
    """Difmap, MIRIAD and GILDAS leave out what pyuvdata asks for, so Astropy says here what the numbers are."""
    ours = tv.open(observation, library="numpy")
    with fits.open(observation) as file:
        header, groups = file[0].header, file[0].data
        tables = {table.ver: table for table in file if table.name == "AIPS AN"}
        names = [name.lstrip("_").split("-")[0] for name in groups.parnames]
        zeros = [header.get(f"PZERO{i + 1}", 0) for i in range(len(names))]

        def parameter(wanted, zero=0):
            """Without the zero, which is too large to add it to small numbers. Some are there twice, to be added."""
            both = [i for i, name in enumerate(names) if name == wanted]
            return sum(np.asarray(groups.par(i), "f8") - zeros[i] for i in both), sum(zeros[i] for i in both)

        # Some have no axis IF.
        data = np.asarray(groups.data)
        data = data.reshape(len(data), len(ours.parts), *data.shape[-3:])
        pairs, _ = parameter("BASELINE")
        array = np.rint(pairs % 1 * 100).astype(int) + 1
        pairs = np.trunc(pairs).astype(int)
        pairs = np.where(pairs > 65536, np.divmod(pairs - 65536, 2048), np.divmod(pairs, 256))
        days, first_day = parameter("DATE")
        uvw = np.stack([parameter(name)[0] for name in ("UU", "VV", "WW")], 1) * 299792458.0
        for i, part in enumerate(ours.parts):
            rows = part.read(quantities=part.quantities)
            np.testing.assert_array_equal(rows["vis"], data[:, i, ..., 0] + 1j * data[:, i, ..., 1])
            np.testing.assert_array_equal(rows["weights"], np.abs(data[:, i, ..., 2]))
            np.testing.assert_array_equal(rows["flags"], data[:, i, ..., 2] <= 0)
            np.testing.assert_allclose(rows["uvw"], uvw, rtol=1e-12)
            np.testing.assert_allclose(rows["time"], (first_day - 2400000.5 + days) * 86400, rtol=0, atol=2e-6)
        # Half of the files of VLBI have mirrored positions, and do not say so.
        for name, place in zip(ours.antenna_names, ours.antenna_positions, strict=True):
            if ours.telescope in ("VLBA", "VLBI") and name[-2:] in STATIONS:
                assert np.degrees(np.arctan2(place[1], place[0])) == pytest.approx(STATIONS[name[-2:]], abs=0.1)
        antennas = rows["antenna1"], rows["antenna2"]
        if not tables:
            np.testing.assert_array_equal(np.array(ours.antenna_names, int)[np.stack(antennas)], pairs)
        for version, table in tables.items():
            here = array == version if len(tables) > 1 else slice(None)
            for found, numbers in zip(antennas, pairs, strict=True):
                places = {number: place for place, number in enumerate(table.data["NOSTA"])}
                places = [places[number] for number in numbers[here]]
                wanted = [table.data["ANNAME"][place] for place in places]
                assert [ours.antenna_names[place] for place in found[here]] == wanted


def make(
    path,
    rows=50,
    bands=2,
    setups=1,
    channels=5,
    first_antenna=1,
    antennas=6,
    leave_out=(),
    epochs=None,
    more_of_antennas=(),
    arrays=1,
    one_by_one=False,
    positions=None,
    **options,
):
    """A file with everything that the real ones lack: many sources, setups of frequencies and large numbers. Several
    `arrays` count the same antennas in different ways, and each but the first one has an antenna of its own. If there are
    `positions`, they make uvw."""
    numbers = np.arange(antennas) + first_antenna
    first, second = RANDOM.choice(numbers, rows), RANDOM.choice(numbers, rows)
    data = RANDOM.normal(size=(rows, 1, 1, bands, channels, 2, 3)).astype(">f4")
    pairs = 256 * first + second if numbers.max() < 256 else 2048 * first + second + 65536
    array = RANDOM.integers(0, arrays, rows)
    pairs = {"BASELINE": (pairs + array / 100, 1, 0)}
    if one_by_one:
        pairs = {"ANTENNA1": (first, 1, 0), "ANTENNA2": (second, 1, 0), "SUBARRAY": (array + 1, 1, 0)}
    days, uvw = RANDOM.random(rows) / 4, RANDOM.normal(size=(3, rows))
    if positions is not None:
        x, y, z = (positions[first - first_antenna] - positions[second - first_antenna]).T
        times = Time(2459000.75 + days, format="jd", scale="utc")
        times.delta_ut1_utc = 0
        turned = times.sidereal_time("mean", "greenwich").rad - np.radians(options["CRVAL6"])
        height = np.radians(options["CRVAL7"])
        uvw[0] = np.sin(turned) * x + np.cos(turned) * y
        uvw[1] = np.sin(height) * (np.sin(turned) * y - np.cos(turned) * x) + np.cos(height) * z
        uvw /= 299.792458
    # Each parameter with its scale and its zero.
    parameters = {
        "UU---SIN": (uvw[0], 1e-6, 0),
        "VV---SIN": (uvw[1], 1e-6, 0),
        "WW---SIN": (uvw[2], 1e-6, 0),
        **pairs,
        "DATE": (np.full(rows, 0.25), 1, 2459000.5),
        "SOURCE": (RANDOM.choice([7, 3], rows), 1, 0),
        "FREQSEL": (RANDOM.integers(1, setups + 1, rows), 1, 0),
        "INTTIM": (np.full(rows, 2.0), 1, 0),
        "_DATE": (days, 1, 0),
    }
    axes = {"COMPLEX": (1, 1, 1), "STOKES": (-5, -1, 1), "FREQ": (1.4e9, 1e6, 3), "IF": (1, 1, 1)}
    axes |= {"RA": (0, 1, 1), "DEC": (0, 1, 1)}
    header = fits.Header({"SIMPLE": True, "BITPIX": -32, "NAXIS": 7, "NAXIS1": 0})
    header.update({f"NAXIS{i}": length for i, length in enumerate(data.shape[:0:-1], 2)})
    header.update({"EXTEND": True, "GROUPS": True, "PCOUNT": len(parameters), "GCOUNT": rows})
    for i, (name, (value, width, reference)) in enumerate(axes.items(), 2):
        header.update({f"CTYPE{i}": name, f"CRVAL{i}": value, f"CDELT{i}": width, f"CRPIX{i}": reference})
    for i, (name, (_, scale, zero)) in enumerate(parameters.items(), 1):
        header.update({f"PTYPE{i}": name, f"PSCAL{i}": scale, f"PZERO{i}": zero})
    of_antennas, sideband = options.pop("of_antennas", {}), options.pop("sideband", 1)
    header.update({"TELESCOP": "It's a test", "EPOCH": 2000.0} | options)
    stored = np.stack([value for value, *_ in parameters.values()], 1).astype(">f4")
    groups = np.concatenate([stored, data.reshape(rows, -1)], 1).astype(">f4").tobytes()
    names, positions = np.array([f"A{number}" for number in numbers], object), RANDOM.normal(size=(antennas, 3)) * 100
    of_arrays = []
    for i in range(arrays):
        some, there = names.copy(), positions.copy()
        if i > 0:
            some[-1], there[-1] = f"only in {i}", i
        columns = [
            fits.Column("ANNAME", "9A", array=some),
            fits.Column("STABXYZ", "3D", array=there),
            fits.Column("NOSTA", "1J", array=np.roll(numbers, i)),
            *more_of_antennas,
        ]
        of_arrays.append(fits.BinTableHDU.from_columns(columns, name="AIPS AN", ver=i + 1))
        centre = {"ARRAYX": 5109342.0, "ARRAYY": 2005241.0, "ARRAYZ": -3239929.0}
        of_arrays[-1].header.update(centre | {"TIMSYS": "IAT"} | of_antennas)
    frequency = fits.BinTableHDU.from_columns(
        [
            fits.Column("FRQSEL", "1J", array=np.arange(setups) + 1),
            fits.Column("IF FREQ", f"{bands}D", array=np.arange(setups * bands).reshape(setups, bands) * 1e7),
            fits.Column("CH WIDTH", f"{bands}E", array=np.full((setups, bands), 1e6)),
            fits.Column("SIDEBAND", f"{bands}J", array=np.full((setups, bands), sideband)),
        ],
        name="AIPS FQ",
    )
    source = fits.BinTableHDU.from_columns(
        [
            fits.Column("ID. NO.", "1J", array=[3, 7]),
            fits.Column("SOURCE", "16A", array=["3C286", "Cyg A"]),
            fits.Column("RAEPO", "1D", array=[202.78, 299.87]),
            fits.Column("DECEPO", "1D", array=[30.5, 40.7]),
            fits.Column("EPOCH", "1D", array=epochs or [2000.0, 1950.0]),
        ],
        name="AIPS SU",
    )
    tables = io.BytesIO()
    wanted = [table for table in (*of_arrays, frequency, source) if table.name not in leave_out]
    fits.HDUList([fits.PrimaryHDU(), *wanted]).writeto(tables)
    # astropy writes random groups in a way of its own, so only the tables are from there.
    path.write_bytes(header.tostring().encode() + groups + bytes(-len(groups) % 2880) + tables.getvalue()[2880:])
    values = {
        name: zero + scale * stored[:, i].astype("f8") for i, (name, (_, scale, zero)) in enumerate(parameters.items())
    }
    if arrays > 1:
        values |= {"array": array, "first": first, "second": second}
    return data, values, numbers


@pytest.mark.parametrize("antennas", [6, 300])
def test_everything(tmp_path, antennas):
    data, parameters, numbers = make(tmp_path / "f", setups=2, antennas=antennas)
    observation = tv.open(tmp_path / "f", library="numpy")
    assert observation.telescope == "It's a test" and observation.time_scale == "TAI"
    assert observation.field_names == ["3C286", "Cyg A"] and observation.field_frames == ["J2000", "B1950"]
    np.testing.assert_allclose(observation.field_directions, np.radians([[202.78, 30.5], [299.87, 40.7]]))
    assert len(observation.parts) == 4
    for i, part in enumerate(observation.parts):
        rows = parameters["FREQSEL"] == 1 + i // 2
        np.testing.assert_allclose(part.frequencies, 1.4e9 + i * 1e7 + (np.arange(5) - 2) * 1e6)
        assert part.polarizations == ["XX", "YY"] and "scan" not in part.quantities
        found, band = part.read(quantities=part.quantities), data[rows, 0, 0, i % 2]
        np.testing.assert_array_equal(found["vis"], band[..., 0] + 1j * band[..., 1])
        np.testing.assert_array_equal(found["flags"], band[..., 2] <= 0)
        np.testing.assert_array_equal(found["weights"], abs(band[..., 2]))
        assert found["field"].tolist() == [{3: 0, 7: 1}[number] for number in parameters["SOURCE"][rows].tolist()]
        pairs = parameters["BASELINE"][rows]
        first, second = divmod(pairs, 256) if antennas < 256 else divmod(pairs - 65536, 2048)
        np.testing.assert_array_equal(numbers[found["antenna1"]], first)
        np.testing.assert_array_equal(numbers[found["antenna2"]], second)
        uvw = np.stack([parameters[f"{name}---SIN"][rows] for name in ("UU", "VV", "WW")], 1) * 299792458.0
        np.testing.assert_allclose(found["uvw"], uvw, rtol=1e-12)
        times = (parameters["DATE"][rows] - 2400000.5 + parameters["_DATE"][rows]) * 86400
        np.testing.assert_allclose(found["time"], times, rtol=0, atol=1e-6)
        assert (found["integration_time"] == 2).all()
        assert_same_sections(part)


@pytest.mark.parametrize("one_by_one", [False, True])
def test_several_arrays(tmp_path, one_by_one):
    """Each array counts its antennas as it likes, and an antenna of several arrays is in the list once."""
    _, parameters, numbers = make(tmp_path / "f", arrays=3, one_by_one=one_by_one)
    observation = tv.open(tmp_path / "f", library="numpy")
    assert observation.antenna_names == [*(f"A{number}" for number in numbers), "only in 1", "only in 2"]
    far = np.linalg.norm(observation.antenna_positions - [5109342.0, 2005241.0, -3239929.0], axis=1)
    np.testing.assert_allclose(far[-2:], np.sqrt(3) * np.arange(1, 3))
    found = observation.parts[0].read(quantities=["antenna1", "antenna2"])
    for quantity, name in {"antenna1": "first", "antenna2": "second"}.items():
        for place, number, array in zip(found[quantity], parameters[name], parameters["array"]):
            want = (number - numbers[0] + array) % len(numbers)
            want = f"only in {array}" if array > 0 and want == len(numbers) - 1 else f"A{numbers[want]}"
            assert observation.antenna_names[place] == want


@pytest.mark.parametrize("channels", [5, 3000])
def test_short_and_long_groups(tmp_path, channels):
    """Rows that are close to each other in the file are read at once, and others one by one."""
    data, *_ = make(tmp_path / "f", channels=channels)
    part = tv.open(tmp_path / "f").parts[1]
    band = data[:, 0, 0, 1]
    np.testing.assert_array_equal(part.read(library="numpy")["vis"], band[..., 0] + 1j * band[..., 1])
    assert_same_sections(part)


def test_refusals(tmp_path):
    make(tmp_path / "scaled", BSCALE=2.0)
    with pytest.raises(NotImplementedError, match="scaled"):
        tv.open(tmp_path / "scaled")
    make(tmp_path / "f")
    whole = (tmp_path / "f").read_bytes()
    (tmp_path / "short").write_bytes(whole[:9000])
    with pytest.raises(OSError, match="cut off"):
        tv.open(tmp_path / "short")
    fits.PrimaryHDU(np.zeros((4, 4))).writeto(tmp_path / "image")
    with pytest.raises(NotImplementedError, match="random groups"):
        tv.open(tmp_path / "image")


@pytest.mark.parametrize(
    ("options", "frames"),
    [
        ({}, ["J2000", "B1950"]),
        # A name of the frame comes before the year.
        ({"RADESYS": "ICRS"}, ["ICRS", "ICRS"]),
        ({"RADECSYS": "FK5"}, ["J2000", "FK5 at 1950"]),
        # The FITS standard says which frame other years mean. Zero is no year.
        ({"epochs": [1983.5, 2015.25]}, ["FK4 at 1983.5", "FK5 at 2015.25"]),
        ({"epochs": [0.0, -1.0]}, ["", ""]),
        ({"leave_out": ["AIPS SU"], "EPOCH": 1950.0}, ["B1950"]),
        ({"leave_out": ["AIPS SU"], "EPOCH": None, "EQUINOX": 2000.0}, ["J2000"]),
        ({"leave_out": ["AIPS SU"], "EPOCH": None}, ["ICRS"]),
    ],
)
def test_frames_of_directions(tmp_path, options, frames):
    make(tmp_path / "f", CRVAL6=30.0, CRVAL7=-45.0, OBJECT="3C286", **options)
    observation = tv.open(tmp_path / "f", library="numpy")
    assert observation.field_frames == frames
    if len(frames) == 1:
        assert observation.field_names == ["3C286"]
        np.testing.assert_allclose(observation.field_directions, np.radians([[30, -45]]))
        assert not observation.parts[0].read(quantities=["field"])["field"].any()


@pytest.mark.parametrize(
    ("name", "frame"),
    list(
        zip(
            "TOPOCENT GEOCENTR BARYCENT GALACTOC LOCALGRP CMBDIPOL SOURCE LSRK LSRD".split(),
            "TOPO GEO BARY GALACTO LGROUP CMB REST LSRK LSRD".split(),
        )
    ),
)
def test_frames_of_frequencies(tmp_path, name, frame):
    """FITS has other names than casacore."""
    make(tmp_path / "f", SPECSYS=name)
    assert {part.frequency_frame for part in tv.open(tmp_path / "f").parts} == {frame}


def test_the_old_way_to_say_a_frame(tmp_path):
    for number, frame in [(3, "TOPO"), (259, "TOPO"), (1, ""), (258, "")]:
        make(tmp_path / f"{number}", VELREF=number)
        assert tv.open(tmp_path / f"{number}").parts[0].frequency_frame == frame
    make(tmp_path / "both", VELREF=3, SPECSYS="LSRK")
    assert tv.open(tmp_path / "both").parts[0].frequency_frame == "LSRK"


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"leave_out": ["AIPS AN"]}, OSError, "no table AIPS AN with the antennas"),
        ({"channels": 0}, OSError, "axis 4 is empty"),
        ({"leave_out": ["AIPS FQ"]}, OSError, "no table AIPS FQ with the frequencies of the 2 bands"),
        ({"of_antennas": {"XYZHAND": "LEFT"}}, NotImplementedError, "left-handed"),
        ({"sideband": -1}, NotImplementedError, "lower sideband"),
        ({"arrays": 2, "PTYPE4": "PAIR"}, OSError, "do not say which array"),
        ({"arrays": 2, "of_antennas": {"EXTVER": 1}}, OSError, "the array 1 has the antenna . twice"),
        ({"BITPIX": 16, "GCOUNT": 100}, NotImplementedError, "32 bits with a decimal point"),
        ({"CRVAL3": 9}, NotImplementedError, "no polarization with the number 9"),
        ({"CTYPE3": "NOTHING"}, NotImplementedError, 'axis "NOTHING" with 2 values'),
        # A number that cannot be read may not count as missing, because then another one would take its place.
        ({"PSCAL1": "much"}, OSError, "no number: PSCAL1"),
        ({"PCOUNT": 2.5}, OSError, "PCOUNT"),
        ({"PCOUNT": 100000, "GCOUNT": 0}, OSError, "100000 parameters"),
    ],
)
def test_files_that_say_something_else(tmp_path, options, error, message):
    make(tmp_path / "f", **options)
    with pytest.raises(error, match=message):
        tv.open(tmp_path / "f")


@pytest.mark.parametrize("one_by_one", [False, True])
def test_no_table_of_antennas(tmp_path, one_by_one):
    """GILDAS writes no tables at all, so antennas only have their numbers."""
    path = tmp_path / "f.uvfits"
    nothing = ["AIPS AN", "AIPS FQ", "AIPS SU"]
    make(path, bands=1, first_antenna=250, leave_out=nothing, one_by_one=one_by_one, TIMESYS="IAT")
    observation = tv.open(path, library="numpy")
    groups = fits.getdata(path)
    if one_by_one:
        pairs = [groups.par("ANTENNA1"), groups.par("ANTENNA2")]
    else:
        pairs = np.divmod(groups.par("BASELINE").astype(int), 256)
    pairs = np.stack(pairs).astype(int)
    assert observation.antenna_names == [str(number) for number in np.unique(pairs)]
    assert np.isnan(observation.antenna_positions).all() and observation.antenna_diameters is None
    assert (observation.time_scale, observation.telescope) == ("TAI", "It's a test")
    row = observation.parts[0].read(quantities=["antenna1", "antenna2"])
    names = np.array(observation.antenna_names)
    np.testing.assert_array_equal(names[np.stack([row["antenna1"], row["antenna2"]])].astype(int), pairs)
    # If something is behind the visibilities, there was more, and somebody has cut it off.
    with open(path, "ab") as file:
        file.write(b"XTENS")
    with pytest.raises(OSError, match="no table AIPS AN"):
        tv.open(path)


@pytest.mark.parametrize("hand", [None, "RIGHT", "LEFT"])
@pytest.mark.parametrize("mirrored", [False, True])
def test_mirrored_positions(tmp_path, hand, mirrored):
    """Old files of VLBI count the second axis to the west, and only uvw tells it if they do not say so."""
    path = tmp_path / "f.uvfits"
    says = {} if hand is None else {"XYZHAND": hand}
    centre = dict.fromkeys(["ARRAYX", "ARRAYY", "ARRAYZ"], 0.0)
    positions = RANDOM.normal(size=(6, 3))
    positions *= 6.37e6 / np.linalg.norm(positions, axis=1, keepdims=True)
    of_antennas = centre | says
    make(path, leave_out=["AIPS SU"], CRVAL6=202.78, CRVAL7=30.5, of_antennas=of_antennas, positions=positions)
    stored = positions * [1, -1 if mirrored else 1, 1]
    with fits.open(path, mode="update") as file:
        file["AIPS AN"].data["STABXYZ"] = stored
    is_known = hand is None or mirrored == (hand == "LEFT")
    wanted = positions if is_known else stored * [1, -1 if hand == "LEFT" else 1, 1]
    np.testing.assert_allclose(tv.open(path, library="numpy").antenna_positions, wanted, rtol=1e-15)


def test_pairs_without_room_for_the_array(tmp_path):
    """Numbers of 32 bits have no hundredths where those of 300 antennas are."""
    make(tmp_path / "f", arrays=2, antennas=300)
    with pytest.raises(NotImplementedError, match="does not say which array"):
        tv.open(tmp_path / "f").parts[0].read(quantities=["antenna1"])


def test_columns_of_tables(tmp_path):
    """FITS can scale the numbers of a column, and has whole numbers with 64 bits."""
    for form, dtype, scaling in [
        ("1B", "u1", {}),
        ("1I", "u2", {"bzero": 32768}),
        ("1K", "i8", {}),
        ("1E", "f4", {"bscale": 2.0, "bzero": 1.5}),
    ]:
        diameters = np.array([1, 2, 3, 40, 200, 120], dtype)
        make(tmp_path / "f", more_of_antennas=[fits.Column("DIAMETER", form, array=diameters, **scaling)])
        assert fits.getheader(tmp_path / "f", "AIPS AN").get("TZERO4") == scaling.get("bzero")
        np.testing.assert_array_equal(tv.open(tmp_path / "f", library="numpy").antenna_diameters, diameters)
    # A column with bits or with several numbers is no diameter.
    make(tmp_path / "f", more_of_antennas=[fits.Column("DIAMETER", "2E", array=np.ones((6, 2)))])
    assert tv.open(tmp_path / "f").antenna_diameters is None
    make(tmp_path / "f", more_of_antennas=[fits.Column("DIAMETER", "11X", array=np.ones((6, 11), bool))])
    with pytest.raises(OSError, match="the column DIAMETER should hold numbers"):
        tv.open(tmp_path / "f")
