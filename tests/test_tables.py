"""`Table` and `Column` have to agree with casacore on real tables, and on tables of every layout that it can write."""

import itertools
import os
import shutil
import signal
import threading
import time

import numpy as np
import pytest
import torch
import torchvisibility as tv
from casacore.tables import makearrcoldesc, makescacoldesc, maketabdesc, taql
from casacore.tables import table as open_table
from casacore_compare import assert_same_table, tables_in
from conftest import corpus

RANDOM = np.random.default_rng(1)
# python-casacore cannot open tables with uint16.
EXAMPLES = {
    "bool": False,
    "uchar": np.uint8(0),
    "short": np.int16(0),
    "int": 0,
    "uint": np.uint32(0),
    "int64": np.int64(0),
    "float": np.float32(0),
    "double": 0.0,
    "complex": np.complex64(0),
    "dcomplex": 0j,
    "string": "",
}
NUMPY = {"bool": bool, "uchar": "u1", "short": "i2", "int": "i4", "uint": "u4", "int64": "i8"}
NUMPY |= {"float": "f4", "double": "f8", "complex": "c8", "dcomplex": "c16"}


@pytest.mark.parametrize("observation", corpus(), indirect=True)
def test_real_tables(observation):
    for path in tables_in(observation):
        assert_same_table(path)


def some(kind, shape):
    """Random values of a type of casacore."""
    if kind == "string":
        length = RANDOM.integers(0, 30, int(np.prod(shape)))
        return np.array(["".join(RANDOM.choice(list("abcdeü"), n)) for n in length]).reshape(shape)
    if kind == "bool":
        return RANDOM.random(shape) < 0.5
    dtype = np.dtype(NUMPY[kind])
    bits = RANDOM.integers(0, 256, (*shape, dtype.itemsize), np.uint8)
    # No signalling numbers, which some processors change when they load them.
    return np.nan_to_num(bits.view(dtype)[..., 0]) if dtype.kind in "fc" else bits.view(dtype)[..., 0]


def describe(name, kind, cell, manager, **more):
    """A column whose cells have this shape, or any shape with so many axes, or none."""
    more |= {"datamanagertype": manager, "datamanagergroup": manager}
    if cell == ():
        return makescacoldesc(name, EXAMPLES[kind], valuetype=kind, **more)
    if isinstance(cell, int):
        return makearrcoldesc(name, EXAMPLES[kind], ndim=cell, valuetype=kind, **more)
    return makearrcoldesc(name, EXAMPLES[kind], shape=list(cell), options=5, valuetype=kind, **more)


def make(path, columns, rows, endian="little", dminfo=None, hypercolumns=None):
    description = maketabdesc(columns)
    if hypercolumns:
        description["_define_hypercolumn_"] = hypercolumns
    return open_table(str(path), description, nrow=rows, dminfo=dminfo or {}, endian=endian, readonly=False, ack=False)


@pytest.mark.parametrize("endian", ["little", "big"])
@pytest.mark.parametrize("kind", EXAMPLES)
@pytest.mark.parametrize("manager", ["StandardStMan", "IncrementalStMan"])
def test_types(tmp_path, manager, kind, endian):
    """Every type, in single values and in cells of fixed and of any shape. Some cells stay empty."""
    path, rows = tmp_path / "t", 700
    shapes = {"SCALAR": (), "FIXED": (3, 5), "ANY": 2}
    with make(path, [describe(name, kind, cell, manager) for name, cell in shapes.items()], rows, endian) as table:
        # Values that stay the same for a while are what the incremental layout is for.
        same = np.sort(RANDOM.integers(0, 60, rows))
        table.putcol("SCALAR", some(kind, (60,))[same])
        fixed = some(kind, (rows, 3, 5))
        for row in range(rows):
            table.putcell("FIXED", row, fixed[row])
            if row % 7:
                table.putcell("ANY", row, some(kind, (row % 3 + 1, row % 5 + 1)))
    assert_same_table(path)


def test_strings_of_fixed_length(tmp_path):
    columns = [describe("NAME", "string", (), "StandardStMan", maxlen=12), describe("X", "int", (), "StandardStMan")]
    with make(tmp_path / "t", columns, 500) as table:
        table.putcol("NAME", ["x" * (row % 13) for row in range(500)])
        table.putcol("X", np.arange(500))
    assert_same_table(tmp_path / "t")


@pytest.mark.parametrize("endian", ["little", "big"])
@pytest.mark.parametrize("kind", NUMPY)
def test_tiles(tmp_path, kind, endian):
    """The layouts for large arrays, with tiles that do not fit into the cells."""
    shape, tile = (9, 7), [4, 3, 5]
    columns = [
        describe("COLUMN", kind, shape, "TiledColumnStMan"),
        describe("SHAPE", kind, 2, "TiledShapeStMan"),
        describe("CELL", kind, 2, "TiledCellStMan"),
    ]
    names = ["TiledColumnStMan", "TiledShapeStMan", "TiledCellStMan"]
    info = {
        f"*{i}": {
            "TYPE": name,
            "NAME": name,
            "SEQNR": i,
            "COLUMNS": [column["name"]],
            "SPEC": {"DEFAULTTILESHAPE": tile},
        }
        for i, (name, column) in enumerate(zip(names, columns))
    }
    info["*2"]["SPEC"] = {"DEFAULTTILESHAPE": tile[:2]}
    hypercolumns = {
        name: {"HCndim": 2 if name == "TiledCellStMan" else 3, "HCdatanames": [column["name"]]}
        for name, column in zip(names, columns)
    }
    with make(tmp_path / "t", columns, 40, endian, info, hypercolumns) as table:
        table.putcol("COLUMN", some(kind, (40, *shape)))
        for row in range(40):
            if row % 11 != 5:
                table.putcell("SHAPE", row, some(kind, (row // 9 % 3 + 1, 7)))
                table.putcell("CELL", row, some(kind, (row % 4 + 1, row % 6 + 1)))
    ours = tv.Table(tmp_path / "t")
    assert [ours[column["name"]].manager for column in columns] == names
    assert_same_table(tmp_path / "t")


def test_columns_in_the_same_tiles(tmp_path):
    """Several columns can share tiles, with their coordinates next to them."""
    columns = [
        describe("FLAG", "bool", 2, "TiledShapeStMan"),
        describe("SIGMA", "float", 2, "TiledShapeStMan"),
        describe("DATA", "complex", 2, "TiledShapeStMan"),
        describe("WEIGHT", "float", 2, "TiledShapeStMan"),
    ]
    names = [column["name"] for column in columns]
    info = {"*1": {"TYPE": "TiledShapeStMan", "NAME": "T", "SEQNR": 0, "COLUMNS": names}}
    info["*1"]["SPEC"] = {"DEFAULTTILESHAPE": [2, 3, 7]}
    hypercolumns = {"T": {"HCndim": 3, "HCdatanames": ["SIGMA", "FLAG", "WEIGHT", "DATA"]}}
    with make(tmp_path / "t", columns, 50, dminfo=info, hypercolumns=hypercolumns) as table:
        for row, column in itertools.product(range(50), columns):
            table.putcell(column["name"], row, some(column["desc"]["valueType"], (5 + row // 20, 4)))
    assert_same_table(tmp_path / "t")


@pytest.fixture(scope="module")
def selected(tmp_path_factory):
    """A table with one column in each layout, and what is in them."""
    path = tmp_path_factory.mktemp("tables") / "t"
    layouts = ["StandardStMan", "IncrementalStMan", "TiledColumnStMan", "TiledShapeStMan"]
    columns, values = [], {}
    for layout, (kind, dtype) in itertools.product(layouts, [("complex", "c8"), ("bool", bool)]):
        name = f"{layout}_{kind}"
        # The same cells go through the array file, if they are not said to be small.
        columns.append(describe(name, kind, (6, 11, 4) if layout == "TiledColumnStMan" else 3, layout))
        columns[-1]["desc"]["dataManagerGroup"] = name
        values[name] = some(kind, (90, 6, 11, 4)).astype(dtype)
    with make(path, columns, 90) as table:
        for name, value in values.items():
            table.putcol(name, value)
    return path, values


def some_slice(length):
    a, b = sorted(RANDOM.integers(0, length + 1, 2).tolist())
    return RANDOM.choice([slice(a, b, int(RANDOM.integers(1, 4))), slice(None), slice(-b or None, None)], 1)[0]


def test_sections(selected):
    """Any rows and any part of the cells are the same as from NumPy."""
    path, values = selected
    table = tv.Table(path)
    for name, value in values.items():
        column = table[name]
        for _ in range(60):
            rows = [some_slice(90), RANDOM.integers(-90, 90, 13), int(RANDOM.integers(90)), RANDOM.random(90) < 0.3]
            key = [some_slice(length) for length in (6, 11, 4)]
            key[RANDOM.integers(3)] = int(RANDOM.integers(-4, 4))
            for some_rows in rows:
                expected = value[some_rows][(slice(None),) * (not isinstance(some_rows, int)) + tuple(key)]
                for threads in (1, 3):
                    found = column.read(some_rows, tuple(key), threads=threads)
                    assert found.shape == expected.shape
                    np.testing.assert_array_equal(found.numpy(), expected)


def test_keys(selected):
    path, values = selected
    column, value = tv.Table(path)["TiledShapeStMan_complex"], values["TiledShapeStMan_complex"]
    for key in [0, -1, slice(None), (3, 2), (slice(2, 9), ..., 1), (..., slice(1, 3)), (4, ...), (-3, 1, 2, 3)]:
        found = column[key]
        assert isinstance(found, torch.Tensor)
        np.testing.assert_array_equal(found.numpy(), value[key])
    np.testing.assert_array_equal(column[torch.tensor([5, 2])].numpy(), value[[5, 2]])
    for key in [90, -91, (0, 6), (0, 0, 0, 0, 0), (0, ..., ...)]:
        with pytest.raises(IndexError):
            column[key]
    with pytest.raises(ValueError, match="backwards"):
        column[::-1]


def test_out(selected):
    path, values = selected
    column, value = tv.Table(path)["StandardStMan_complex"], values["StandardStMan_complex"]
    out = torch.zeros(90, 6, 11, 4, dtype=torch.complex64)
    assert column.read(out=out) is out
    np.testing.assert_array_equal(out.numpy(), value)
    for wrong in [out[:80], out.to(torch.complex128), out.transpose(1, 2)]:
        with pytest.raises(ValueError):
            column.read(out=wrong)


def test_tables_of_tables(selected, tmp_path):
    """Selections, and tables that follow each other, are stored as such."""
    path, values = selected
    with open_table(str(path), ack=False) as table:
        rows = [80, 3, 4, 5, 77, 3]
        table.selectrows(rows).copy(str(tmp_path / "rows"))
        taql(
            f"select StandardStMan_bool as B, TiledShapeStMan_complex as C from {path} where rownr()%3==1 giving {tmp_path}/names"
        )
    with open_table([str(path), str(tmp_path / "rows"), str(path)], ack=False) as table:
        table.rename(str(tmp_path / "all"))
    assert (tmp_path / "rows/table.dat").stat().st_size < 2000
    for name in ["rows", "names", "all"]:
        assert_same_table(tmp_path / name)
    name = "TiledShapeStMan_complex"
    together = np.concatenate([values[name], values[name][rows], values[name]])
    chosen = RANDOM.integers(0, len(together), 200)
    np.testing.assert_array_equal(tv.Table(tmp_path / "all")[name][chosen].numpy(), together[chosen])


@pytest.mark.parametrize("place", ["t/SORTED", "t/by/time", "beside"])
def test_where_a_table_of_tables_is(selected, tmp_path, monkeypatch, place):
    """A selection can lie inside its own table. Both can move, and somebody can open it from any folder."""
    path, values = selected
    shutil.copytree(path, tmp_path / "old/t")
    (tmp_path / "old/t/by").mkdir()
    rows, name = [80, 3, 4, 77], "StandardStMan_complex"
    with open_table(str(tmp_path / "old/t"), ack=False) as table:
        table.selectrows(rows).copy(str(tmp_path / "old" / place))
    (tmp_path / "old").rename(tmp_path / "new")
    place = tmp_path / "new" / place
    for folder in [tmp_path, place.parent, place]:
        monkeypatch.chdir(folder)
        for path in (place, os.path.relpath(place)):
            np.testing.assert_array_equal(tv.Table(path)[name][:].numpy(), values[name][rows])


@pytest.mark.parametrize("manager", ["StandardStMan", "IncrementalStMan"])
def test_another_program_writes_while_a_table_is_open(tmp_path, manager):
    """casacore moves the values of IncrementalStMan to other buckets when it needs more room."""
    path, rows = str(tmp_path / "t"), 20_000
    columns = [describe("NUMBER", "int", (), manager), describe("TEXT", "string", (), manager)]
    number, text = np.arange(rows) // 50, [f"the text of row {i // 50}" for i in range(rows)]
    with make(path, columns, rows) as table:
        table.putcol("NUMBER", number.astype("i4"))
        table.putcol("TEXT", text)
    ours = tv.Table(path)

    def check():
        np.testing.assert_array_equal(ours["NUMBER"].read(library="numpy"), number)
        assert ours["TEXT"].read() == text

    check()
    number, text = RANDOM.integers(0, 1 << 30, rows), text[::-1]
    with open_table(path, readonly=False, ack=False) as table:
        table.putcol("NUMBER", number.astype("i4"))
        table.putcol("TEXT", text)
    check()


@pytest.mark.parametrize("manager", ["StandardStMan", "IncrementalStMan", "TiledShapeStMan"])
def test_a_write_right_after_a_read(tmp_path, manager):
    """Older versions of Linux give the same time to all writes within some milliseconds."""
    is_tiled = manager.startswith("Tiled")
    numbers = np.arange(8, dtype="<i4") + 0x1234567
    with make(tmp_path / "t", [describe("A", "int", 1 if is_tiled else (), manager)], 8) as table:
        table.putcol("A", numbers.reshape(8, 1) if is_tiled else numbers)
    (file,) = (file for file in tmp_path.glob("t/table.f0*") if numbers.tobytes() in file.read_bytes())
    place = file.read_bytes().index(numbers.tobytes())
    for i in range(20):
        copy = shutil.copytree(tmp_path / "t", tmp_path / f"{i}", copy_function=shutil.copyfile)
        ours = tv.Table(copy)["A"]
        np.testing.assert_array_equal(ours.read(library="numpy").ravel(), numbers)
        with open(copy / file.name, "r+b") as opened:
            opened.seek(place)
            opened.write((numbers + 1).tobytes())
        np.testing.assert_array_equal(ours.read(library="numpy").ravel(), numbers + 1)


@pytest.mark.parametrize("manager", ["StandardStMan", "IncrementalStMan", "TiledShapeStMan"])
def test_a_table_with_an_old_number_of_rows(tmp_path, manager):
    """casacore often writes the new number only to `table.lock`. Without that, it does not see the rows itself."""
    shape = 1 if manager.startswith("Tiled") else ()
    path, lock = tmp_path / "t", tmp_path / "t" / "table.lock"
    make(str(path), [describe("A", "float", shape, manager)], 0).close()
    with open_table(str(path), readonly=False, ack=False) as table:
        table.addrows(7)
        table.putcol("A", np.ones((7, 3) if shape else 7, "f4"))
    assert len(tv.Table(path)) == 7
    for change in (lambda: lock.write_bytes(b""), lock.unlink):
        change()
        with pytest.raises(OSError, match="table.dat says that there are 0 rows, but table.f0 has 7"):
            tv.Table(path)
    # Here `table.dat` is right.
    make(str(tmp_path / "new"), [describe("A", "float", shape, manager)], 7).close()
    (tmp_path / "new" / "table.lock").unlink()
    assert len(tv.Table(tmp_path / "new")) == 7


def test_keywords_of_every_type(tmp_path):
    """Records in records, arrays with several axes and with none, and every type that python-casacore can write."""
    numbers = {name: np.arange(6).reshape(2, 3).astype(name) for name in ("i2", "i4", "i8", "f4", "f8", "c8", "c16")}
    keywords = {
        "bool": True,
        "integer": 1 << 40,
        "float": 0.1,
        "complex": 1 - 2j,
        "text": "Größe",
        "bools": np.arange(11) % 3 == 0,
        "bytes": np.arange(5, dtype="u1"),
        "texts": ["a", "", "bc"],
        "empty": np.zeros(0),
        "record": {"inner": {"deeper": {"x": 1, "y": np.ones((2, 1, 3), "f4")}}, "z": "z"},
        **{f"{name}_array": array for name, array in numbers.items()},
    }
    with make(tmp_path / "t", [describe("X", "int", (), "StandardStMan")], 3) as table:
        for name, value in keywords.items():
            table.putkeyword(name, value)
            table.putcolkeyword("X", name, value)
    ours = tv.Table(tmp_path / "t")
    assert_same_table(tmp_path / "t")
    assert ours.keywords["record"]["inner"]["deeper"] == {"x": 1, "y": [[[1.0] * 3], [[1.0] * 3]]}
    assert ours.keywords["integer"] == 1 << 40 and ours.keywords["complex"] == 1 - 2j
    assert ours["X"].keywords["bools"] == keywords["bools"].tolist()


@pytest.mark.parametrize("manager", ["StandardStMan", "IncrementalStMan"])
def test_text_that_nobody_has_written(tmp_path, manager):
    """A cell without a value is an error. One whose shape is fixed has empty text in that shape."""
    columns = [describe(name, "string", cell, manager) for name, cell in [("FIXED", (2, 3)), ("ANY", 1), ("ONE", ())]]
    with make(tmp_path / "t", columns, 4) as table:
        table.putcell("ANY", 0, ["a", "a longer text"])
        table.putcell("ONE", 0, "x" * 5000)
    ours = tv.Table(tmp_path / "t")
    assert ours["ANY"][0] == ["a", "a longer text"] and ours["ONE"][0] == "x" * 5000
    if manager == "IncrementalStMan":
        # This layout has a value for all rows until the next one.
        assert ours["ANY"][3] == ours["ANY"][0] and ours["ONE"][3] == ours["ONE"][0]
        return
    assert ours["ANY"].shape(3) is None and ours["ONE"][3] == "" and ours["FIXED"][3] == [""] * 6
    with pytest.raises(OSError, match="row 3 has no value"):
        ours["ANY"][3]


def test_more_rows_than_32_bits(tmp_path):
    """casacore counts rows with 64 bits then, in all of its files."""
    rows = (1 << 32) + 1000
    with make(tmp_path / "t", [describe("A", "double", (), "IncrementalStMan")], 0) as table:
        table.addrows(rows)
        for row in (0, 5, (1 << 32) - 1, (1 << 32) + 3, rows - 1):
            table.putcell("A", row, float(row))
        table.flush()
        ours = tv.Table(tmp_path / "t")
        assert len(ours) == rows
        some = [rows - 1, 3, 1 << 32, (1 << 32) + 4, 7]
        assert ours["A"][some].tolist() == [table.getcell("A", row) for row in some]
        assert ours["A"][-1000:].tolist() == table.getcol("A", rows - 1000, 1000).tolist()


def test_few_rows_with_large_cells(tmp_path):
    """Then several threads share the cells of a row."""
    shape = (90_000, 4)
    columns = [describe("DATA", "complex", 2, "TiledShapeStMan"), describe("FLAG", "bool", 2, "StandardStMan")]
    values = {"DATA": some("complex", (2, *shape)), "FLAG": some("bool", (2, *shape))}
    with make(tmp_path / "t", columns, 2) as table:
        for name, value in values.items():
            table.putcol(name, value)
    ours = tv.Table(tmp_path / "t")
    for name, value in values.items():
        for rows, section in [(slice(None), ()), (1, (slice(7, None, 3),)), ([1, 0, 1], (slice(None), slice(1, 3)))]:
            expected = value[rows][(slice(None),) * (rows != 1) + section]
            np.testing.assert_array_equal(ours[name].read(rows, section, threads=4, library="numpy"), expected)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="this system has no fork")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_fork_while_another_thread_reads_for_the_first_time(tmp_path):
    """The child has no such thread, and must not wait for it. A `DataLoader` forks whatever others do."""
    rows = 400_000
    columns = [describe("A", "int", (), "IncrementalStMan"), describe("B", "int", (), "StandardStMan")]
    with make(tmp_path / "t", columns, rows) as table:
        for name in "AB":
            table.putcol(name, np.arange(rows))

    def read(table):
        return [table[name][5:9].tolist() for name in "AB"]

    # What Python imports for the first tensor has locks of its own.
    assert read(tv.Table(tmp_path / "t")) == [[5, 6, 7, 8]] * 2
    for i in range(20):
        table = tv.Table(tmp_path / "t")
        thread = threading.Thread(target=read, args=(table,))
        thread.start()
        time.sleep(i * 2e-5)
        child = os.fork()
        if child == 0:
            signal.alarm(10)
            os._exit(read(table) != [[5, 6, 7, 8]] * 2)
        assert os.waitpid(child, 0)[1] == 0
        thread.join()


def test_what_a_table_says_about_itself(selected):
    """These texts are what one sees in a notebook."""
    path, _ = selected
    table = tv.Table(path)
    column = table["TiledShapeStMan_complex"]
    assert (table.path, table.subtables, column.name, column.comment) == (path, [], "TiledShapeStMan_complex", "")
    assert repr(table) == f"Table({path}, 90 rows, 8 columns)"
    assert repr(column) == "Column(TiledShapeStMan_complex, complex64, 90 rows)"
    assert len(column) == 90 and column and table
    with pytest.raises(KeyError, match="has no column NOTHING"):
        table["NOTHING"]
    with pytest.raises(ValueError, match="no subtable NOTHING"):
        table.subtable("NOTHING")
