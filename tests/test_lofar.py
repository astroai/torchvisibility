"""Raw files of the LOFAR correlator, in all versions that there have been. casacore only reads them with the plugin of the
LOFAR software. Where that is installed, this file makes lofar.zip as a program, and the tests ask casacore as well."""

import pathlib
import shutil
import struct
import tempfile

import numpy as np
import pytest
import torchvisibility as tv
from conftest import DATA

ZIP = pathlib.Path(__file__).parent / "lofar.zip"
BASELINES = np.array([(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2)])
CHANNELS, POLARIZATIONS, TIMES = 5, 4, 7
START, INTERVAL, MOST = 5.3e9, 1.00139008, 200.0
MAGIC = 0x0000DA7A


def make(path):
    """A Measurement Set whose main table has all of its columns in LofarStMan, and no files for them."""
    from casacore import tables as ct

    part = {"vis": np.zeros((1, CHANNELS, POLARIZATIONS), "c8"), "uvw": np.zeros((1, 3)), "time": [START]}
    part |= {"antenna1": [0], "antenna2": [1], "integration_time": [INTERVAL]}
    part |= {"frequencies": 5e7 + 2e5 * np.arange(CHANNELS), "polarizations": ["XX", "XY", "YX", "YY"]}
    part["channel_widths"] = np.full(CHANNELS, 2e5)
    about = {"antenna_names": ["one", "two", "three"], "antenna_positions": 3.8e6 + np.eye(3), "telescope": "LOFAR"}
    about |= {"antenna_diameters": np.full(3, 31.0), "field_names": ["3C 196"], "field_directions": [[2.15, 0.84]]}
    tv.from_tensors([part], **about).write(path / "whole.ms")
    ct.default_ms(str(path / "empty.ms")).close()
    with ct.table(str(path / "empty.ms"), ack=False) as table:
        columns = {name: about for name, about in table.getdesc().items() if name in table.colnames()}
    for name, kind, value in [("DATA", "complex", 0j), ("WEIGHT_SPECTRUM", "float", 0.0)]:
        columns |= ct.maketabdesc(ct.makearrcoldesc(name, value, ndim=2, valuetype=kind))
    for column in columns.values():
        column |= {"dataManagerType": "LofarStMan", "dataManagerGroup": "LofarStMan"}
    with ct.table(str(path / "raw.ms"), columns, ack=False) as raw:
        raw.putkeyword("MS_VERSION", 2.0)
        for folder in sorted(path.glob("whole.ms/*/")):
            there = shutil.copytree(folder, path / "raw.ms" / folder.name)
            raw.putkeyword(folder.name, f"Table: {there}")


def raw_files(path, version=3, alignment=512, size=2, is_big=False, has_numbers=True, has_length=True):
    """Write what a correlator writes into the folder of the table, and return what the columns have to be."""
    random, order = np.random.default_rng(version), ">" if is_big else "<"
    vis = random.normal(size=(TIMES, len(BASELINES), CHANNELS, POLARIZATIONS, 2)).astype("f4").view("c8")[..., 0]
    samples = random.integers(0, 201, (TIMES, len(BASELINES), CHANNELS))
    samples[2, 1], samples[3, :, 2] = 0, 256**size - 1  # the second one is what a mistake of the correlator once left
    # The third time was lost.
    numbers = np.array([0, 1, 3, 4, 5, 6, 7])
    stored = [vis if version > 2 else vis.conj(), samples]
    with open(path / "table.f0data", "wb") as file:
        for i, number in enumerate(numbers):
            parts = [struct.pack(order + "I", MAGIC)] * (version > 1) + [struct.pack(order + "I", number)]
            parts = [
                b"".join(parts),
                *(part[i].astype(f"{order}{kind}").tobytes() for part, kind in zip(stored, ("c8", f"u{size}"))),
            ]
            for part in parts:
                file.write(part.ljust(-(-len(part) // max(alignment, 1)) * max(alignment, 1), b"\0"))
    if has_numbers:
        (path / "table.f0seqnr").write_bytes(numbers.astype(order + "u4").tobytes())

    def put(name, version, fields, is_outer=False):
        head = struct.pack(">I", len(name)) + name + struct.pack(">I", version)
        length = 4 + len(head) + len(fields) if has_length else 0xBEBEBEBE
        return struct.pack(">I", 0xBEBEBEBE) * is_outer + struct.pack(">I", length) + head + fields

    antennas = [put(b"Block", 1, struct.pack(">7i", 6, *some)) for some in BASELINES.T[:: -1 if version == 2 else 1]]
    fields = struct.pack(">ddIIdI?", START, INTERVAL, CHANNELS, POLARIZATIONS, MOST, alignment, is_big)
    fields += struct.pack(">I", size) * (version > 1)
    (path / "table.f0meta").write_bytes(put(b"LofarStMan", version, b"".join(antennas) + fields, is_outer=True))

    counted = np.where(samples > MOST, 0, samples).reshape(-1, CHANNELS, 1)
    by_row = np.repeat(START + INTERVAL / 2 + numbers * INTERVAL, len(BASELINES))
    return {
        "DATA": vis.reshape(-1, CHANNELS, POLARIZATIONS),
        "FLAG": np.broadcast_to(counted == 0, (len(by_row), CHANNELS, POLARIZATIONS)),
        "WEIGHT_SPECTRUM": np.broadcast_to((counted / MOST).astype("f4"), (len(by_row), CHANNELS, POLARIZATIONS)),
        "TIME": by_row,
        "TIME_CENTROID": by_row,
        "INTERVAL": np.full(len(by_row), INTERVAL),
        "EXPOSURE": np.full(len(by_row), INTERVAL),
        "ANTENNA1": np.tile(BASELINES[:, 0], TIMES),
        "ANTENNA2": np.tile(BASELINES[:, 1], TIMES),
        "WEIGHT": np.ones((len(by_row), POLARIZATIONS)),
        "SIGMA": np.ones((len(by_row), POLARIZATIONS)),
        "FLAG_ROW": np.zeros(len(by_row), bool),
        "SCAN_NUMBER": np.zeros(len(by_row), int),
    }


@pytest.fixture
def raw(tmp_path):
    shutil.unpack_archive(ZIP, tmp_path)
    return tmp_path / "raw.ms"


def plugin(path):
    """The table as casacore reads it, if that knows the format here."""
    try:
        from casacore import tables as ct

        return ct.table(str(path), ack=False)
    except (ImportError, RuntimeError):
        return None


FILES = [
    {},
    {"version": 1, "alignment": 1},
    {"version": 1, "alignment": 0, "is_big": True, "has_numbers": False},
    {"version": 2, "alignment": 1, "size": 1, "has_numbers": False},
    {"version": 2, "alignment": 512, "size": 4, "is_big": True},
    {"version": 3, "alignment": 64, "size": 1, "is_big": True, "has_numbers": False},
    {"version": 3, "alignment": 1, "size": 4, "has_length": False},
    {"version": 3, "size": 2, "is_big": True, "has_length": False},
]


@pytest.mark.parametrize("about", FILES, ids=lambda about: "-".join(f"{key}={value}" for key, value in about.items()))
def test_all_versions(raw, about):
    want = raw_files(raw, **about)
    table, theirs = tv.Table(raw), plugin(raw)
    assert len(table) == len(want["TIME"])
    some = [40, 3, 4, 5, 6, 7, 8, 21, 20, 3]
    for name, values in want.items():
        np.testing.assert_array_equal(table[name][:].numpy(), values, err_msg=name)
        np.testing.assert_array_equal(table[name][some].numpy(), values[some], err_msg=name)
        if theirs is not None:
            np.testing.assert_array_equal(theirs.getcol(name), values, err_msg=name)
    for name in ("DATA", "FLAG", "WEIGHT_SPECTRUM"):
        np.testing.assert_array_equal(table[name][some, 1::2, 3].numpy(), want[name][some, 1::2, 3], err_msg=name)
    assert table["FLAG_CATEGORY"].shape(0) is None


def test_as_an_observation(raw):
    want = raw_files(raw)
    (part,) = tv.open(raw).parts
    assert part.shape == (len(BASELINES) * TIMES, CHANNELS, POLARIZATIONS)
    found = part.read(quantities=part.quantities)
    for quantity, name in {"vis": "DATA", "flags": "FLAG", "weights": "WEIGHT_SPECTRUM", "time": "TIME"}.items():
        np.testing.assert_array_equal(found[quantity].numpy(), want[name])
    # Nothing in the files says how far the earth had turned.
    assert "uvw" not in found and "uvw" not in part.quantities
    with pytest.raises(ValueError, match="no uvw"):
        part.read(quantities=["uvw"])
    with pytest.raises(NotImplementedError, match="have no uvw"):
        tv.Table(raw)["UVW"][:]


def test_a_block_that_is_still_being_written(raw):
    want = raw_files(raw)
    size = (raw / "table.f0data").stat().st_size
    with open(raw / "table.f0data", "ab") as file:
        file.write(bytes(100))
    assert len(tv.Table(raw)) == len(want["TIME"])
    with open(raw / "table.f0data", "r+b") as file:
        file.truncate(size - 1)
    # The numbers of the times are for one more than there is, so those in the blocks count.
    np.testing.assert_array_equal(tv.Table(raw)["TIME"][:].numpy(), want["TIME"][: -len(BASELINES)])


@pytest.mark.parametrize("about", FILES[:3], ids=["3", "1", "1-big"])
def test_new_visibilities(raw, about):
    want = raw_files(raw, **about)
    new = (np.arange(24).reshape(6, 2, 2) * (1 - 2j)).astype("c8")
    tv.Table(raw, mode="r+")["DATA"][3:9, 1:3, ::2] = new
    want["DATA"][3:9, 1:3, ::2] = new
    tables = [tv.Table(raw)] + ([plugin(raw)] if plugin(raw) is not None else [])
    for table in tables:
        for name in ("DATA", "FLAG", "TIME"):
            found = table[name][:].numpy() if isinstance(table, tv.Table) else table.getcol(name)
            np.testing.assert_array_equal(found, want[name], err_msg=name)
    with pytest.raises(NotImplementedError, match="only changes its visibilities"):
        tv.Table(raw, mode="r+")["WEIGHT"][:] = np.zeros((42, POLARIZATIONS), "f4")


@pytest.mark.parametrize(
    ("at", "bytes_", "match"),
    [
        (0, b"\0", "magic number"),
        (22, b"\0\0\0\4", "version 4"),
        (-4, b"\0\0\0\3", "3 bytes"),
        (43, b"\xff\xff\xff\xff", "items cannot be"),
        (-25, b"\xff" * 8, "no block|no cell"),
    ],
)
def test_damaged_descriptions(raw, at, bytes_, match):
    raw_files(raw)
    about = bytearray((raw / "table.f0meta").read_bytes())
    at %= len(about)
    about[at : at + len(bytes_)] = bytes_
    (raw / "table.f0meta").write_bytes(about)
    with pytest.raises((OSError, NotImplementedError), match=match):
        tv.Table(raw)


def test_a_block_without_its_number(raw):
    raw_files(raw, has_numbers=False)
    with open(raw / "table.f0data", "r+b") as file:
        file.write(b"\1")
    with pytest.raises(OSError, match="magic number"):
        tv.Table(raw)["TIME"][:]


@pytest.mark.parametrize("name", ["L2089147_SAP000_SB100_uv.MS", "L2089151_SAP000_SB200_uv.MS"])
def test_real_observations(name):
    """What is in files of LOFAR 2.0, read with nothing but numpy."""
    path = DATA / name
    if not path.exists():
        pytest.skip(f"{path} is not here")
    observation = tv.open(path, library="numpy")
    (part,) = observation.parts
    found = part.read(quantities=part.quantities)
    about = struct.unpack(">ddIIdI?I", (path / "table.f0meta").read_bytes()[-41:])
    start, interval, channels, polarizations, most, alignment, is_big, size = about
    assert (alignment, is_big, size) == (512, False, 2)
    shape = (len(observation.antenna_names) * (len(observation.antenna_names) + 1) // 2, channels)

    def padded(name, kind, shape):
        rest = -np.dtype(kind).itemsize * int(np.prod(shape)) % alignment
        return [(name, kind, shape), (f"after {name}", "u1", rest)]

    block = [("magic", "<u4"), ("number", "<u4"), ("after", "u1", alignment - 8)]
    block += padded("vis", "<c8", (*shape, polarizations)) + padded("samples", "<u2", shape)
    blocks = np.fromfile(path / "table.f0data", block)
    assert part.shape == (len(blocks) * shape[0], channels, polarizations) and (blocks["magic"] == MAGIC).all()
    samples = blocks["samples"].reshape(-1, channels, 1).repeat(polarizations, 2)
    np.testing.assert_array_equal(found["vis"], blocks["vis"].reshape(part.shape))
    np.testing.assert_array_equal(found["flags"], samples == 0)
    np.testing.assert_array_equal(found["weights"], (samples / most).astype("f4"))
    np.testing.assert_array_equal(
        found["time"], np.repeat(start + interval / 2 + blocks["number"] * interval, shape[0])
    )
    assert found["vis"].any() and not found["flags"].all()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        make(pathlib.Path(folder))
        shutil.make_archive(ZIP.with_suffix(""), "zip", folder, "raw.ms")
