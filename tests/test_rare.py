"""Tables in the formats that few programs write have to give the same values as casacore."""

import itertools
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torchvisibility as tv
from casacore.tables import maketabdesc
from casacore.tables import table as open_table
from casacore_compare import assert_same_table
from conftest import DATA
from test_tables import EXAMPLES, describe, make, some

RANDOM = np.random.default_rng(1)
CELL = (3, 4)


@pytest.fixture
def made(tmp_path):
    """Tables that python-casacore cannot make. casacore_engines.cc says what is in them."""
    shutil.unpack_archive(pathlib.Path(__file__).parent / "casacore_engines.zip", tmp_path)
    return tmp_path


def floats(row):
    return (row * 6 - 10 + np.arange(12) / 2).reshape(CELL)


def complexes(row):
    half = np.arange(12).reshape(CELL) / 2
    return row + half + 1j * (half - 8)


def test_scaled_columns(made):
    table = tv.Table(made / "scaled")
    assert table["FIXED"].manager == "ScaledArrayEngine<float   ,Short   >"
    for name, of_row in {"FIXED": floats, "BY_ROW": floats, "BOTH": complexes, "BOTH_BY_ROW": complexes}.items():
        want = np.stack([of_row(row) for row in range(4)])
        got = table[name][:].numpy()
        assert got.dtype == ("c8" if of_row is complexes else "f4")
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6, err_msg=name)
        np.testing.assert_array_equal(table[name][[3, 1, 1], 1:, 2].numpy(), got[[3, 1, 1], 1:, 2])
        assert table[name].shape(2) == CELL


def test_columns_of_another_table(made):
    want = {"DATA": np.stack([floats(row) for row in range(4)]), "NUMBER": 10 * np.arange(4)}
    want["NAME"] = np.array([f"row {row}" for row in range(4)])
    for name, where in {"forwarded": np.arange(4), "indexed": (7 * np.arange(6) + 2) % 4}.items():
        table = tv.Table(made / name)
        for column, values in want.items():
            np.testing.assert_array_equal(np.asarray(table[column][:]), values[where])
            np.testing.assert_array_equal(np.asarray(table[column][1::2]), values[where][1::2])


def test_a_column_of_a_table_that_is_not_there(made):
    shutil.rmtree(made / "original")
    with pytest.raises(OSError, match="original"):
        tv.Table(made / "forwarded")["DATA"][:]


def test_a_table_that_gets_its_columns_from_itself(made):
    shutil.rmtree(made / "original")
    shutil.copytree(made / "forwarded", made / "original")
    for name in ("DATA", "NAME"):
        with pytest.raises(NotImplementedError, match="from a third one"):
            tv.Table(made / "original")[name][:]


def test_whole_numbers_without_sign_in_the_oldest_format(made):
    table = tv.Table(made / "oldest")
    values = np.stack([65530 - 20 * row + np.arange(12) for row in range(4)]).astype("u2").reshape(4, *CELL)
    np.testing.assert_array_equal(table["SCALAR"][:].numpy(), 65535 - np.arange(4))
    np.testing.assert_array_equal(table["DIRECT"][:].numpy(), values)
    np.testing.assert_array_equal(table["INDIRECT"][1:3].numpy(), values[1:3])


@pytest.mark.parametrize("endian", ["little", "big"])
def test_oldest_format(tmp_path, endian):
    """StManAipsIO has all columns in one object."""
    path, shapes = tmp_path / "t", {"SCALAR": (), "FIXED": (3, 5), "ANY": 2}
    columns = [describe(f"{name}_{kind}", kind, shapes[name], "StManAipsIO") for name in shapes for kind in EXAMPLES]
    with make(path, columns, 30, endian) as table:
        for kind in EXAMPLES:
            table.putcol(f"SCALAR_{kind}", some(kind, (30,)))
            table.putcol(f"FIXED_{kind}", some(kind, (30, 3, 5)))
            for row in range(0, 30, 2):
                table.putcell(f"ANY_{kind}", row, some(kind, (row % 3 + 1, row % 5 + 1)))
    # More rows become another part of each column.
    with open_table(str(path), ack=False, readonly=False) as table:
        table.addrows(11)
        for kind in EXAMPLES:
            for row in range(30, 41):
                table.putcell(f"SCALAR_{kind}", row, some(kind, (1,)).tolist()[0])
                table.putcell(f"FIXED_{kind}", row, some(kind, (3, 5)))
    assert_same_table(path)


def engine(path, kind, values, stored, spec, scales=None):
    """A column with these values, made from another one."""
    name = {"f": "float", "c": "complex", "b": "bool"}[values.dtype.kind]
    columns = [describe("VALUE", name, 2, kind), describe("STORED", stored, 2, "StandardStMan")]
    columns += [describe(factor, "float", (), "StandardStMan") for factor in ("SCALE", "OFFSET")]
    spec = {"SOURCENAME": "VALUE", "TARGETNAME": "STORED", **spec}
    info = {"*1": {"TYPE": kind, "NAME": "VALUE", "SEQNR": 0, "SPEC": spec, "COLUMNS": np.array(["VALUE"])}}
    with make(path, columns, len(values), dminfo=info) as table:
        if scales is not None:
            table.putcol("SCALE", scales[0].astype("f4"))
            table.putcol("OFFSET", scales[1].astype("f4"))
        table.putcol("VALUE", values)


FACTORS = {
    "fixed": {"SCALE": 0.01, "OFFSET": 1.0},
    "by row": {"SCALENAME": "SCALE", "OFFSETNAME": "OFFSET"},
    "auto": {"SCALENAME": "SCALE", "OFFSETNAME": "OFFSET", "AUTOSCALE": True},
}


@pytest.mark.parametrize("factors", FACTORS)
@pytest.mark.parametrize("kind", ["CompressFloat", "CompressComplex", "CompressComplexSD"])
def test_compressed_columns(tmp_path, kind, factors):
    values = RANDOM.normal(size=(40, 6, 4, 2)).astype("f4") * 20
    values[RANDOM.random(values.shape) < 0.05] = np.nan
    if kind == "CompressFloat":
        values = values[..., 0]
    else:
        # A real number has more bits in one of the engines.
        values = values.view("c8")[..., 0]
        values[RANDOM.random(values.shape) < 0.3] = 7.25
    scales = (RANDOM.uniform(0.01, 0.1, 40), RANDOM.normal(size=40)) if factors == "by row" else None
    stored = "short" if kind == "CompressFloat" else "int"
    engine(tmp_path / "t", kind, values, stored, FACTORS[factors], scales)
    column = tv.Table(tmp_path / "t")["VALUE"]
    assert column.manager == kind
    if kind != "CompressComplexSD":
        assert_same_table(tmp_path / "t")
        return
    # casacore writes something for NaN that it reads as a large number.
    with open_table(str(tmp_path / "t"), ack=False) as table:
        want, stored = table.getcol("VALUE"), table.getcol("STORED")
    is_nan = stored == np.iinfo("i4").min
    assert is_nan.any() and not np.isnan(want[is_nan]).any()
    want[is_nan] = complex(np.nan, np.nan)
    np.testing.assert_array_equal(column[:].numpy(), want)


@pytest.mark.parametrize("stored", ["uchar", "short", "int"])
def test_flags_in_bits(tmp_path, stored):
    kind = f"BitFlagsEngine<{ {'uchar': 'uChar   ', 'short': 'Short   ', 'int': 'Int     '}[stored] }"
    engine(tmp_path / "t", kind, RANDOM.random((30, 6, 4)) < 0.5, stored, {"ReadMask": 5, "WriteMask": 2})
    with open_table(str(tmp_path / "t"), ack=False, readonly=False) as table:
        table.putcol("STORED", RANDOM.integers(0, 100, (30, 6, 4)).astype(EXAMPLES[stored].__class__))
    assert_same_table(tmp_path / "t")
    assert 0.1 < tv.Table(tmp_path / "t")["VALUE"][:].float().mean() < 0.9


def test_columns_of_another_type(tmp_path):
    values = some("complex", (20, 6, 4))
    columns = [describe("VALUE", "complex", 2, "MappedArrayEngine<Complex ,DComplex>")]
    columns += [describe("STORED", "dcomplex", 2, "StandardStMan")]
    kind = columns[0]["desc"]["dataManagerType"]
    spec = {"SOURCENAME": "VALUE", "TARGETNAME": "STORED"}
    info = {"*1": {"TYPE": kind, "NAME": "VALUE", "SEQNR": 0, "SPEC": spec, "COLUMNS": np.array(["VALUE"])}}
    with make(tmp_path / "t", columns, 20, dminfo=info) as table:
        table.putcol("VALUE", values)
    assert_same_table(tmp_path / "t")


def visibilities(path, times=9, antennas=5, shape=(8, 4), missing=0, fixed=True, **spec):
    """A table with the formats that DP3 has used since 2025."""
    first, second = (np.tile(antenna, times).astype("i4") for antenna in np.triu_indices(antennas))
    rows = len(first) - missing
    first, second = first[:rows], second[:rows]
    kinds = {"AntennaPairStMan": ["ANTENNA1", "ANTENNA2"], "UvwStMan": ["UVW"]}
    kinds |= {"StokesIStMan": ["MODEL", "WEIGHT", "FLAG"], "SiscoStMan": ["DATA"]}
    columns = [
        *(describe(name, "int", (), "AntennaPairStMan") for name in ("ANTENNA1", "ANTENNA2")),
        *(describe(name, "int", (), "StandardStMan") for name in ("FIELD_ID", "DATA_DESC_ID")),
        describe("UVW", "double", (3,), "UvwStMan"),
        describe("MODEL", "complex", shape, "StokesIStMan"),
        describe("WEIGHT", "float", shape, "StokesIStMan"),
        describe("FLAG", "bool", shape, "StokesIStMan"),
        describe("DATA", "complex", shape if fixed else 2, "SiscoStMan"),
    ]
    info = {
        f"*{i}": {"TYPE": kind, "NAME": kind, "SEQNR": i, "SPEC": spec if "Sisco" in kind else {}, "COLUMNS": names}
        for i, (kind, names) in enumerate(kinds.items(), 1)
    }
    values = {"ANTENNA1": first, "ANTENNA2": second}
    values["FIELD_ID"] = (np.arange(rows) // 40).astype("i4")
    values["DATA_DESC_ID"] = np.zeros(rows, "i4")
    positions = RANDOM.normal(size=(times, antennas, 3)) * 1000
    time = np.arange(rows) // (antennas * (antennas + 1) // 2)
    values["UVW"] = positions[time, second] - positions[time, first]
    model = np.zeros((rows, *shape), "c8")
    model[..., 0] = model[..., 3] = RANDOM.normal(size=(rows, shape[0], 2)).astype("f4").view("c8")[..., 0]
    values |= {"MODEL": model, "WEIGHT": np.abs(model), "FLAG": np.repeat(model.real[..., :1] > 0, shape[1], -1)}
    phase = np.arange(rows)[:, None, None] * 0.05 + np.arange(shape[0])[:, None] * 0.1 + np.arange(shape[1])
    data = (np.exp(1j * phase) + 0.001 * RANDOM.normal(size=phase.shape)).astype("c8")
    # What no guess can say anything about.
    data[RANDOM.random(data.shape) < 0.02] = np.nan
    data[RANDOM.random(data.shape) < 0.02] = complex(np.inf, 1)
    data[RANDOM.random(data.shape) < 0.02] = 0
    data[RANDOM.random(data.shape) < 0.02] = complex(-0.0, 1e-42)
    data[4::9, 1] *= 1e20
    if "stokes_i" in spec or "diagonal" in spec:
        data[..., 1:3] = 0
        data[..., 3] = data[..., 0] if "stokes_i" in spec else data[..., 3]
    values["DATA"] = data
    with make(path, columns, rows, dminfo=info) as table:
        # The antennas have to come in pairs.
        for names in (["ANTENNA1", "ANTENNA2"], *([name] for name in list(values)[2:])):
            for row, name in itertools.product(range(rows), names):
                # The number of channels has to stay the same for each pair of antennas.
                channels = shape[0] - (first[row] + second[row]) % 3 if name == "DATA" and not fixed else None
                cell = values[name][row] if channels is None else values[name][row, :channels]
                table.putcell(name, row, cell)
    return values


# How Sisco guesses the next number, and the largest number of polarizations that it writes.
SPECS = {f"level {level}": {"predict_level": level} for level in (-1, 0, 1, 2, 3, 10, 11, 12, 21)}
SPECS |= {"Stokes I": {"stokes_i": True}, "diagonal": {"diagonal": True}, "any shape": {"fixed": False}}


@pytest.mark.parametrize("name", SPECS)
def test_compact_formats(tmp_path, name):
    visibilities(tmp_path / "t", **SPECS[name])
    table = tv.Table(tmp_path / "t")
    assert table["DATA"].manager == "SiscoStMan"
    assert_same_table(tmp_path / "t")


def test_the_last_time_is_not_complete(tmp_path):
    """casacore itself cannot read the coordinates of such a table."""
    values = visibilities(tmp_path / "t", missing=7)
    table = tv.Table(tmp_path / "t")
    np.testing.assert_allclose(table["UVW"][:].numpy(), values["UVW"], atol=1e-9)
    for name in ("ANTENNA1", "ANTENNA2", "MODEL", "WEIGHT", "DATA"):
        np.testing.assert_array_equal(table[name][:].numpy(), values[name])
    # casacore does not always write the right flags, and rounds the number of rows.
    with open_table(str(tmp_path / "t"), ack=False) as theirs:
        np.testing.assert_array_equal(table["FLAG"][:].numpy(), theirs.getcol("FLAG")[: len(table)])


@pytest.fixture(scope="module")
def large(tmp_path_factory):
    """Visibilities in several chunks."""
    path = tmp_path_factory.mktemp("sisco") / "t"
    values = visibilities(path, times=40, antennas=6, shape=(700, 4))["DATA"]
    return path, values


@pytest.mark.parametrize("threads", [1, 4])
def test_rows_of_sisco_in_any_order(large, threads):
    """Every row depends on earlier ones, so a reader has to begin again, or to go on from where it was."""
    path, values = large
    rows = len(values)
    column = tv.Table(path)["DATA"]
    keys = [slice(None), slice(500, 700), slice(700, 800), slice(90, 100, 3), [5, 800, 5, 3, 3], 839, 0]
    keys += [RANDOM.integers(0, rows, 9).tolist() for _ in range(5)]
    for key in keys:
        np.testing.assert_array_equal(column.read(key, threads=threads).numpy(), values[key])
        np.testing.assert_array_equal(column[key, 3:600:7, 1:3].numpy(), values[key][..., 3:600:7, 1:3])


def test_an_observation_in_sisco(tmp_path):
    """Batches of an observation, in their order and in any other one."""
    source, target = DATA / "small_meerkat.ms", tmp_path / "sisco.ms"
    if not source.exists():
        pytest.skip(f"{source} is not here")
    shutil.copytree(source, target)
    with open_table(str(target), ack=False, readonly=False) as table:
        values = table.getcol("DATA")
        table.removecols("DATA")
        columns = maketabdesc([describe("DATA", "complex", values.shape[1:], "SiscoStMan")])
        table.addcols(
            columns, {"*1": {"TYPE": "SiscoStMan", "NAME": "S", "SEQNR": 50, "SPEC": {}, "COLUMNS": ["DATA"]}}
        )
        table.putcol("DATA", values)
    old, new = (tv.open(path, library="numpy").parts for path in (source, target))
    assert tv.Table(target)["DATA"].manager == "SiscoStMan"
    for ours, theirs in zip(new, old, strict=True):
        batches = [slice(start, start + 100) for start in range(0, len(ours), 100)]
        batches += [RANDOM.integers(0, len(ours), 64) for _ in range(3)]
        for batch in batches:
            for name, value in theirs[batch].items():
                np.testing.assert_array_equal(ours[batch][name], value, err_msg=name)


def test_sisco_in_tables_of_tables(large, tmp_path):
    path, values = large
    with open_table(str(path), ack=False) as table:
        table.query("ANTENNA1 != ANTENNA2", sortlist="ANTENNA1,ANTENNA2", name=str(tmp_path / "sorted")).close()
    table = tv.Table(tmp_path / "sorted")
    first, second = table["ANTENNA1"][:].numpy(), table["ANTENNA2"][:].numpy()
    assert (np.diff(first * 10 + second) >= 0).all()
    shutil.copytree(path, tmp_path / "copy")
    with open_table([str(path), str(tmp_path / "copy")], ack=False) as both:
        both.rename(str(tmp_path / "both"))
    with open_table(str(tmp_path / "sorted"), ack=False) as sorted_table:
        np.testing.assert_array_equal(table["DATA"][:].numpy(), sorted_table.getcol("DATA"))
    twice = np.concatenate([values, values])
    np.testing.assert_array_equal(tv.Table(tmp_path / "both")["DATA"][800:900].numpy(), twice[800:900])


@pytest.fixture(scope="module")
def together(tmp_path_factory):
    """A table whose files are all in one. casacore looks only once whether to make such tables."""
    folder = tmp_path_factory.mktemp("together")
    (folder / "casarc").write_text("table.storage.option: multifile\ntable.storage.blocksize: 1000\n")
    program = f"""if True:
        import sys
        sys.path.insert(0, {str(pathlib.Path(__file__).parent)!r})
        from test_rare import make_together
        make_together({str(folder / "t")!r})
    """
    environment = os.environ | {"CASARCFILES": str(folder / "casarc")}
    subprocess.run([sys.executable, "-c", program], check=True, env=environment)
    assert (folder / "t/table.mf").exists() and not (folder / "t/table.f0").exists()
    return folder / "t"


def make_together(path):
    managers = ["StandardStMan", "IncrementalStMan", "TiledShapeStMan"]
    columns = [describe(f"{manager}_{kind}", kind, 2, manager) for manager in managers for kind in ("complex", "bool")]
    columns += [describe("NAME", "string", (), managers[0]), describe("LONG", "string", 1, managers[0])]
    with make(path, columns, 200) as table:
        for row, column in itertools.product(range(200), columns):
            kind, name = column["desc"]["valueType"], column["name"]
            shape = {"NAME": (1,), "LONG": (3,)}.get(name, (row // 50 + 3, 4))
            value = some(kind, shape)
            table.putcell(name, row, value.tolist()[0] if name == "NAME" else value)


def test_all_files_in_one(together):
    assert_same_table(together)
    with pytest.raises(NotImplementedError, match="all files in one"):
        tv.Table(together, mode="r+")["StandardStMan_bool"][0] = np.zeros((3, 4), bool)


# What an error of this library looks like in Python. Anything else, such as a panic of Rust, ends the test.
ERRORS = (OSError, ValueError, NotImplementedError, MemoryError)


@pytest.mark.parametrize("which", ["scaled", "indexed", "oldest", "compact", "any shape", "aips", "together"])
def test_damaged_files(made, together, which):
    """Wrong bytes and missing ends give errors, or other values, and nothing else."""
    path = made / which
    if which in ("compact", "any shape"):
        visibilities(path, times=3, fixed=which == "compact")
    elif which == "together":
        shutil.copytree(together, path)
    elif which == "aips":
        shapes = {"SCALAR": (), "FIXED": (3, 5), "ANY": 2}
        kinds = ("int", "bool", "string")
        columns = [describe(f"{name}_{kind}", kind, shapes[name], "StManAipsIO") for name in shapes for kind in kinds]
        with make(path, columns, 9) as table:
            for kind in kinds:
                table.putcol(f"SCALAR_{kind}", some(kind, (9,)))
                table.putcol(f"FIXED_{kind}", some(kind, (9, 3, 5)))
                table.putcol(f"ANY_{kind}", some(kind, (9, 2, 2)))
    files = sorted(file for file in path.iterdir() if "lock" not in file.name and "info" not in file.name)
    failed = 0
    for _ in range(400):
        file = RANDOM.choice(files)
        right = file.read_bytes()
        wrong = bytearray(right)
        if RANDOM.random() < 0.2:
            wrong = wrong[: RANDOM.integers(0, len(wrong))]
        else:
            for _ in range(RANDOM.choice([1, 1, 2, 8])):
                wrong[RANDOM.integers(0, len(wrong))] = RANDOM.choice([0, 1, 127, 128, 255, RANDOM.integers(256)])
        file.write_bytes(wrong)
        try:
            table = tv.Table(path)
            for name in table.columns:
                for row in range(0, len(table), 7):
                    table[name][row]
        except ERRORS:
            failed += 1
        finally:
            file.write_bytes(right)
    assert failed > 20
