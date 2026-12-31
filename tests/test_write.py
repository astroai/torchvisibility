"""What `Table` writes is what casacore writes, and casacore reads it and goes on with it."""

import multiprocessing
import os
import shutil

import numpy as np
import pytest
import torch
import torchvisibility as tv
from casacore.tables import table as open_table
from casacore_compare import assert_same_table
from test_tables import EXAMPLES, describe, make, some

RANDOM = np.random.default_rng(2)
KINDS = [kind for kind in EXAMPLES if kind != "string"]


def read(path):
    """All cells of a table, as casacore reads them."""
    with open_table(str(path), ack=False) as there:
        cells = {}
        for name in there.colnames():
            defined = [row for row in range(there.nrows()) if there.iscelldefined(name, row)]
            cells[name] = {row: np.asarray(there.getcell(name, row)) for row in defined}
        return cells


def assert_same(first, second):
    first, second = read(first), read(second)
    assert first.keys() == second.keys()
    for name, cells in first.items():
        assert cells.keys() == second[name].keys(), name
        for row, cell in cells.items():
            np.testing.assert_array_equal(cell, second[name][row], err_msg=f"{name}, row {row}")


@pytest.fixture
def two(tmp_path):
    """Make a table with casacore, and a copy of it."""

    def make_two(fill, *what, **more):
        with make(tmp_path / "ours", *what, **more) as there:
            fill(there)
        shutil.copytree(tmp_path / "ours", tmp_path / "theirs")
        return tmp_path / "ours", tmp_path / "theirs"

    return make_two


@pytest.mark.parametrize("endian", ["little", "big"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("manager", ["StandardStMan", "IncrementalStMan"])
def test_cells_in_buckets(two, manager, kind, endian):
    """Numbers and arrays, some rows at a time and a part of each cell. All other cells stay as they are."""
    rows, shapes = 700, {"SCALAR": (), "FIXED": (3, 5), "ANY": 2, "OTHER": ()}

    def fill(there):
        for name in ["SCALAR", "OTHER", "FIXED"]:
            shape = shapes[name]
            # A few rows after each other have the same value, as this manager is made for.
            there.putcol(name, np.repeat(some(kind, (rows // 7, *shape)), 7, axis=0))
        for row in range(rows):
            there.putcell("ANY", row, some(kind, (2, 4)))
        there.putcol("TEXT", [f"{'text' * (row % 5)}{row // 9}" for row in range(rows)])

    columns = [describe(name, kind, shape, manager) for name, shape in shapes.items()]
    columns.append(describe("TEXT", "string", (), manager))
    ours, theirs = two(fill, columns, rows, endian=endian)
    table = tv.Table(ours, "r+")
    with open_table(str(theirs), readonly=False, ack=False) as there:
        for name, shape in [("SCALAR", ()), ("FIXED", (3, 5)), ("ANY", (2, 4))]:
            some_rows = np.sort(RANDOM.choice(rows, 50, replace=False))
            for which in [slice(None), slice(100, 101), slice(33, 390), some_rows, [5, 3, 699]]:
                count = len(np.arange(rows)[which])
                values = some(kind, (count, *shape))
                if count > 300:
                    values[10:200] = values[10]
                table[name][which] = torch.from_numpy(values) if kind != "uint" else values
                for row, value in zip(np.arange(rows)[which], values, strict=True):
                    there.putcell(name, int(row), value if shape else value.item())
            np.testing.assert_array_equal(
                table[name].read(library="numpy")[33:390], [*read(theirs)[name].values()][33:390]
            )
        # A part of each cell.
        for name, part in [("FIXED", np.s_[2, 1:5:3]), ("ANY", np.s_[:, 3])]:
            values = some(
                kind, (rows // 3 + 1, *np.empty(shapes[name] or (2, 4))[part].shape) if name == "FIXED" else (234, 2)
            )
            table[name][(slice(None, None, 3), *part)] = values
            for row, value in zip(range(0, rows, 3), values, strict=True):
                cell = there.getcell(name, row)
                cell[part] = value
                there.putcell(name, row, cell)
    assert_same(ours, theirs)
    assert_same_table(ours)


@pytest.mark.parametrize("endian", ["little", "big"])
@pytest.mark.parametrize("kind", KINDS)
def test_cells_in_tiles(two, kind, endian):
    """Every manager with tiles, with other tiles than cells, and with cells of several shapes."""
    rows, shape = 200, (9, 4)
    managers = ["TiledShapeStMan", "TiledColumnStMan", "TiledCellStMan"]
    shapes = {name: 2 if name != "TiledColumnStMan" else shape for name in managers}
    columns = [describe(name, kind, shapes[name], name) for name in managers]
    spec = {"DEFAULTTILESHAPE": [3, 4, 7]}
    dminfo = {
        f"*{i}": {
            "TYPE": name,
            "NAME": name,
            "COLUMNS": [name],
            "SPEC": spec if i < 2 else {"DEFAULTTILESHAPE": [3, 4]},
        }
        for i, name in enumerate(managers)
    }

    def fill(there):
        for name in managers:
            for row in range(rows):
                other = name == "TiledShapeStMan" and row % 3 == 1
                there.putcell(name, row, some(kind, (5, 2) if other else shape))

    ours, theirs = two(fill, columns, rows, endian=endian, dminfo=dminfo)
    table = tv.Table(ours, "r+")
    with open_table(str(theirs), readonly=False, ack=False) as there:
        for name in managers:
            same = np.array([row for row in range(rows) if name != "TiledShapeStMan" or row % 3 != 1])
            for which, part in [
                (same, np.s_[:, :]),
                (same[40:41], np.s_[:, :]),
                (same[::5], np.s_[2:8, 1]),
                (same[::-1], np.s_[::4, ::3]),
                (same[50:90], np.s_[3, 2]),
            ]:
                values = some(kind, (len(which), *np.empty(shape)[part].shape))
                table[name][(which, *part)] = values
                for row, value in zip(which, values, strict=True):
                    cell = there.getcell(name, int(row))
                    cell[part] = value
                    there.putcell(name, int(row), cell)
    assert_same(ours, theirs)


def test_columns_that_share_tiles(two):
    spec = {"DEFAULTTILESHAPE": [2, 5, 6], "HYPERCUBES": {}}
    dminfo = {"*1": {"TYPE": "TiledColumnStMan", "NAME": "ALL", "COLUMNS": ["A", "B"], "SPEC": spec}}
    columns = [describe("A", "complex", (8, 3), "ALL"), describe("B", "bool", (8, 3), "ALL")]
    hypercolumns = {"ALL": {"HCdatanames": ["A", "B"], "HCndim": 3}}

    def fill(there):
        there.putcol("A", some("complex", (20, 8, 3)))
        there.putcol("B", some("bool", (20, 8, 3)))

    ours, theirs = two(fill, columns, 20, dminfo=dminfo, hypercolumns=hypercolumns)
    table = tv.Table(ours, "r+")
    with open_table(str(theirs), readonly=False, ack=False) as there:
        for name, kind in [("A", "complex"), ("B", "bool")]:
            values = some(kind, (11, 8, 3))
            table[name][4:15] = torch.from_numpy(values)
            there.putcol(name, values, 4, 11)
    assert_same(ours, theirs)


@pytest.mark.parametrize("endian", ["little", "big"])
@pytest.mark.parametrize("kind", EXAMPLES)
def test_new_columns(tmp_path, kind, endian):
    """Casacore reads them, changes them, and gives the table more rows."""
    path, rows = tmp_path / "t", 300
    with make(
        path, [describe("A", "int", (), "StandardStMan"), describe("B", "float", 1, "TiledShapeStMan")], rows, endian
    ) as t:
        t.putcol("A", np.arange(rows))
        for row in range(rows):
            t.putcell("B", row, np.arange(2 + row % 2))
        t.putcolkeywords("B", {"UNIT": "m", "MEASINFO": {"type": "uvw", "Ref": "J2000"}})
    before = read(path)
    table = tv.Table(path, "r+")
    values = {"ONE": some(kind, (rows,))}
    if kind != "string":
        values |= {"FEW": some(kind, (rows, 7)), "MANY": some(kind, (rows, 50, 4))}
    for name, value in values.items():
        given = value.tolist() if kind == "string" else value
        column = table.add_column(name, given, comment=f"new {name}", keywords={"UNIT": "Jy", "N": 3, "LIST": [1.5, 2]})
        assert column.keywords == {"UNIT": "Jy", "N": 3, "LIST": [1.5, 2.0]} and column.comment == f"new {name}"
        assert name in table.columns and len(column) == rows
    after = read(path)
    for name in before:
        assert all(np.array_equal(before[name][row], after[name][row]) for row in range(rows))
    with open_table(str(path), readonly=False, ack=False) as there:
        for name, value in values.items():
            np.testing.assert_array_equal(np.array([*after[name].values()]), value)
            assert there.getcolkeywords(name)["UNIT"] == "Jy" and there.getcoldesc(name)["comment"] == f"new {name}"
            assert there.getcoldesc(name)["valueType"] == there.getcoldesc(name)["valueType"]
        there.addrows(50)
        for name, value in values.items():
            for row in [*range(rows, rows + 50), 5]:
                there.putcell(name, row, value[row % rows] if value.ndim > 1 else value[row % rows].item())
    assert_same_table(path)
    # Others with the same shapes, and one in the place of another.
    if kind != "string":
        like = tv.Table(path, "r+").add_column("LIKE", like="B")
        assert like.keywords["MEASINFO"]["Ref"] == "J2000" and like.dtype == "float32"
        shapes = [like.shape(row) for row in range(rows + 50)]
        assert shapes == [(2 + row % 2,) for row in range(rows)] + [None] * 50 and like[1].eq(0).all()
        assert_same_table(path)


def test_a_column_takes_the_place_of_another(two):
    def fill(there):
        there.putcol("A", np.arange(10))
        there.putcol("B", np.ones((10, 3, 2)))

    ours, _ = two(fill, [describe("A", "int", (), "StandardStMan"), describe("B", "double", 2, "TiledShapeStMan")], 10)
    table = tv.Table(ours, "r+")
    table.add_column("C", torch.zeros(10))
    before = {name for name in os.listdir(ours) if name.startswith("table.f")}
    with pytest.raises(ValueError, match="there is such a column already"):
        table.add_column("B", torch.ones(10, 5))
    table.add_column("B", torch.ones(10, 5), replace=True)
    after = {name for name in os.listdir(ours) if name.startswith("table.f")}
    assert before - after and len(before) == len(after) and sorted(table.columns) == ["A", "B", "C"]
    assert_same_table(ours)
    with open_table(str(ours), readonly=False, ack=False) as there:
        assert there.getcol("B").shape == (10, 5) and there.getcol("A").tolist() == list(range(10))
        there.addrows(1)
        there.putcell("B", 10, np.zeros(4))
    assert tv.Table(ours)["B"].shape(10) == (4,)


def test_values_of_other_types_and_shapes(two):
    columns = [describe("I", "int", (), "StandardStMan"), describe("C", "complex", (4, 2), "TiledColumnStMan")]
    columns.append(describe("F", "bool", (4, 2), "StandardStMan"))
    dminfo = {
        "*1": {"TYPE": "TiledColumnStMan", "NAME": "C", "COLUMNS": ["C"], "SPEC": {"DEFAULTTILESHAPE": [2, 4, 3]}}
    }
    ours, _ = two(lambda there: None, columns, 6, dminfo=dminfo)
    table = tv.Table(ours, "r+")
    table["C"][...] = 1
    table["C"][2] = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    table["C"][3:5, 1] = torch.tensor([3, 4])
    table["C"][5, :, 0] = np.arange(4)[::-1] * 1j
    # A tensor that learns, and one whose signs are in a flag.
    learns = torch.tensor([5.0, 6.0], requires_grad=True)
    table["C"][0, 0] = learns * 2
    table["C"][0, 1] = torch.tensor([1 + 2j, 3 - 4j]).conj()
    wanted = np.ones((6, 4, 2), "c8")
    wanted[2], wanted[3:5, 1], wanted[5, :, 0] = [1, 2], [3, 4], [3j, 2j, 1j, 0]
    wanted[0, 0], wanted[0, 1] = [10, 12], [1 - 2j, 3 + 4j]
    np.testing.assert_array_equal(np.array([*read(ours)["C"].values()]), wanted)
    table["F"][1:3] = [[True, False]]
    table["F"][4, 0] = np.array([0, 7], "u1")
    wanted = np.zeros((6, 4, 2), bool)
    wanted[1:3, :, 0], wanted[4, 0, 1] = True, True
    np.testing.assert_array_equal(np.array([*read(ours)["F"].values()]), wanted)
    table["I"][:] = np.arange(6, dtype="i8")
    assert table["I"][:].tolist() == list(range(6))
    for name, key, values, error in [
        ("I", 0, 1.5, TypeError),
        ("I", 0, 2**40, ValueError),
        ("I", slice(None), torch.zeros(5, dtype=torch.int32), ValueError),
        ("I", 6, 1, IndexError),
        ("C", 0, torch.zeros(4, 3), ValueError),
        ("F", 0, 1j, TypeError),
        ("I", 0, "text", TypeError),
    ]:
        with pytest.raises(error):
            table[name][key] = values
    assert table["I"][:].tolist() == list(range(6))


def test_only_tables_that_are_open_to_write_change(two, tmp_path):
    ours, theirs = two(lambda there: there.putcol("A", [1, 2]), [describe("A", "int", (), "StandardStMan")], 2)
    table = tv.Table(ours)
    assert table.mode == "r"
    with pytest.raises(ValueError, match=r'mode="r\+"'):
        table["A"][0] = 5
    with pytest.raises(ValueError, match=r'mode="r\+"'):
        table.add_column("B", torch.zeros(2))
    with pytest.raises(ValueError, match="mode"):
        tv.Table(ours, "w")
    assert_same(ours, theirs)


def test_cells_that_nobody_has_written(two):
    def fill(there):
        there.putcell("A", 1, np.ones((2, 2)))
        there.putcell("B", 1, np.ones((2, 2)))

    columns = [describe("A", "double", 2, "StandardStMan"), describe("B", "double", 2, "TiledShapeStMan")]
    ours, theirs = two(fill, columns, 3)
    table = tv.Table(ours, "r+")
    for name in "AB":
        with pytest.raises((OSError, ValueError), match="nobody has written|no value"):
            table[name][0] = 1.0
        with pytest.raises((OSError, ValueError), match="nobody has written|no value"):
            table[name][[1, 2]] = 1.0
        with pytest.raises((OSError, ValueError), match="nobody has written|no value"):
            table[name][:] = 1.0
    assert_same(ours, theirs)


def follow(path, orders, answers):
    """Another program with casacore, which has the table open all the time."""
    there = open_table(path, readonly=False, ack=False, lockoptions="user")
    for order in iter(orders.get, None):
        if order == "lock":
            there.lock(write=True)
        elif order == "unlock":
            there.unlock()
        else:
            there.lock(write=False)
            answers.put((there.nrows(), {name: there.getcol(name).tolist() for name in ["A", "I", "B"]}))
            there.unlock()
            continue
        answers.put(None)
    there.close()


def test_other_programs(two):
    """One that has the table open sees new values, and one that has locked it is not disturbed."""
    columns = [describe("A", "int", (), "StandardStMan"), describe("I", "int", (), "IncrementalStMan")]
    columns.append(describe("B", "double", 1, "TiledShapeStMan"))

    def fill(there):
        there.putcol("A", np.arange(5000))
        there.putcol("I", np.arange(5000) // 100)
        there.putcol("B", np.ones((5000, 4)))

    ours, _ = two(fill, columns, 5000)
    context = multiprocessing.get_context("spawn")
    orders, answers = context.Queue(), context.Queue()
    other = context.Process(target=follow, args=(str(ours), orders, answers))
    other.start()

    def ask(order):
        orders.put(order)
        return answers.get(timeout=60)

    try:
        table = tv.Table(ours, "r+")
        assert ask("read")[1]["A"][:3] == [0, 1, 2]
        for value in [7, 8]:
            table["A"][1:3] = value
            table["I"][50:4000] = torch.arange(3950) + value
            table["B"][2] = float(value)
            rows, found = ask("read")
            assert rows == 5000 and found["A"][:4] == [0, value, value, 3] and found["B"][2] == [value] * 4
            assert found["I"][49:52] == [0, value, value + 1] and found["I"][3999:4001] == [3949 + value, 40]
        ask("lock")
        with pytest.raises(OSError, match="another program has locked this table"):
            table["A"][0] = 100
        ask("unlock")
        table["A"][0] = 100
        assert ask("read")[1]["A"][0] == 100
        table["A"][table.add_rows(3000)] = 9
        table["B"][5000:] = 5.0
        rows, found = ask("read")
        assert rows == 8000 and found["A"][4999:5001] == [4999, 9] and found["I"][-1] == 49
        assert found["B"][-1] == [5] * 4 and found["B"][4999] == [1] * 4
        table.add_column("C", torch.ones(8000))
        table["A"][0] = 101
    finally:
        orders.put(None)
        other.join(60)
    assert_same_table(ours)
    assert table["A"][0] == 101 and table["C"][:].eq(1).all()


def test_new_tables(tmp_path):
    path = tmp_path / "new.cal"
    rows = 4000
    columns = {
        "TIME": torch.arange(rows, dtype=torch.float64),
        "ANTENNA1": np.arange(rows, dtype="i4") % 7,
        "FLAG_ROW": np.arange(rows) % 3 == 0,
        "GAIN": torch.randn(rows, 2, 64, dtype=torch.complex64),
        "FLAG": torch.rand(rows, 2, 64) < 0.5,
        "NAME": [f"{'long ' * (row % 100)}{row}" for row in range(rows)],
        "ANY": [None if row % 5 == 0 else np.full((row % 3 + 1, 2), row) for row in range(rows)],
        "KINDS": [["X", "Y" * (row % 30)] if row % 4 else None for row in range(rows)],
        "SMALL": list(range(rows)),
        "REAL": [0.5] * rows,
        "SURE": [True, False] * (rows // 2),
    }
    keywords = {
        "VERSION": 2.0,
        "ABOUT": {"by": "a test", "deeper": {"list": ["a", ""]}},
        "matrix": torch.eye(3),
        "z": 1 - 2j,
    }
    made = tv.Table.create(
        path, columns, keywords=keywords, column_keywords={"TIME": {"QuantumUnits": ["s"]}}, kind="Calibration"
    )
    assert len(made) == rows and made.mode == "r+" and set(made.columns) == set(columns)
    assert_same_table(path)
    assert [entry.name for entry in tmp_path.iterdir()] == ["new.cal"]
    with open_table(str(path), readonly=False, ack=False) as there:
        assert there.info()["type"] == "Calibration"
        assert there.getkeyword("VERSION") == 2.0 and there.getkeyword("ABOUT") == keywords["ABOUT"]
        assert there.getkeyword("z") == 1 - 2j and np.array_equal(there.getkeyword("matrix"), np.eye(3))
        np.testing.assert_array_equal(there.getcol("GAIN"), columns["GAIN"].numpy())
        assert there.getcol("NAME") == columns["NAME"] and there.getcell("KINDS", 7) == ["X", "Y" * 7]
        assert there.getcell("ANY", 7).tolist() == [[7, 7], [7, 7]] and not there.iscelldefined("ANY", 5)
        assert there.getcol("SURE").tolist() == columns["SURE"]
        # Casacore goes on with it.
        there.addrows(100)
        there.putcell("NAME", rows + 5, "a new text that is not short")
        there.putcell("KINDS", rows + 5, ["one", "two and more"])
        there.putcell("ANY", rows + 5, np.ones((4, 2), int))
        there.putcol("GAIN", np.ones((100, 2, 64), "c8"), rows, 100)
    assert_same_table(path)
    # Something is there already.
    with pytest.raises(OSError, match="something already"):
        tv.Table.create(path, {"A": [1]})
    assert len(tv.Table.create(path, {"A": [1]}, overwrite=True)) == 1
    (tmp_path / "file").write_text("important")
    with pytest.raises(ValueError, match="something else"):
        tv.Table.create(tmp_path / "file", {"A": [1]}, overwrite=True)
    with pytest.raises(ValueError, match="B has 2 rows, and the columns before have 1"):
        tv.Table.create(tmp_path / "b", {"A": [1], "B": [1, 2]})
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["file", "new.cal"]


@pytest.mark.parametrize("rows", [0, 1, 31, 33, 5000])
def test_tables_of_any_length(tmp_path, rows):
    path = tmp_path / "t"
    columns = {"BIT": np.arange(rows) % 2 == 0, "TEXT": ["something long"] * rows, "TILE": torch.ones(rows, 3)}
    tv.Table.create(path, columns)
    assert_same_table(path)
    with open_table(str(path), readonly=False, ack=False) as there:
        there.addrows(40)
        there.putcell("TILE", rows + 39, np.ones(5, "f4"))
        there.putcell("BIT", rows + 39, True)
        there.putcell("TEXT", rows + 39, "something else")
    assert_same_table(path)


def test_wide_tables(tmp_path):
    """The index of a table goes on in other buckets, if one is too small."""
    path = tmp_path / "t"
    tv.Table.create(path, {"BIT": np.arange(3_000_000) % 3 == 0})
    assert tv.Table(path)["BIT"][:].sum() == 1_000_000
    with open_table(str(path), ack=False) as there:
        assert there.getcol("BIT").sum() == 1_000_000
