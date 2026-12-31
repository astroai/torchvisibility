"""New rows in tables that exist: casacore finds the same as in tables where it has added them itself, and goes on with
them."""

import os
import shutil

import numpy as np
import pytest
import torchvisibility as tv
from casacore.tables import table as open_table
from casacore_compare import assert_same_table
from test_tables import EXAMPLES, describe, make, some
from test_write import assert_same

KINDS = [kind for kind in EXAMPLES if kind != "string"]
BUCKETS = ["StandardStMan", "IncrementalStMan"]
TILES = ["TiledColumnStMan", "TiledShapeStMan", "TiledCellStMan"]


def ours_and_theirs(tmp_path, columns, rows, fill=None, **more):
    with make(tmp_path / "ours", columns, rows, **more) as there:
        if fill:
            fill(there)
    shutil.copytree(tmp_path / "ours", tmp_path / "theirs")
    return tmp_path / "ours", tmp_path / "theirs"


def add(path, count):
    with open_table(str(path), readonly=False, ack=False) as there:
        there.addrows(count)


def put(path, name, rows, values):
    with open_table(str(path), readonly=False, ack=False) as there:
        for row, value in zip(rows, values, strict=True):
            there.putcell(name, int(row), value if np.ndim(value) else value.item())


@pytest.mark.parametrize("endian", ["little", "big"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("manager", BUCKETS)
@pytest.mark.parametrize("before", [0, 700])
def test_cells_in_buckets(tmp_path, before, manager, kind, endian):
    """The first new rows go to a bucket that has some already, and others to new ones.

    casacore is only asked what it reads. If it writes such arrays into new rows of an IncrementalStMan itself, an older row
    can get them as well.
    """
    shapes, any_shape = {"SCALAR": (), "FIXED": (3, 5), "ANY": 2}, (2, 4)
    wanted = {name: some(kind, (before, *(shape if name != "ANY" else any_shape))) for name, shape in shapes.items()}
    wanted["TEXT"] = np.array([f"{'text' * (row % 5)}{row // 9}" for row in range(before)], dtype="U40")
    columns = [describe(name, kind, shape, manager) for name, shape in shapes.items()]
    columns.append(describe("TEXT", "string", (), manager))
    path = tmp_path / "t"
    with make(path, columns, before, endian=endian) as there:
        for name in ["SCALAR", "FIXED", "TEXT"] if before else []:
            there.putcol(name, wanted[name])
        for row in range(before):
            there.putcell("ANY", row, wanted["ANY"][row])

    def is_right():
        with open_table(str(path), ack=False) as there:
            for name, values in wanted.items():
                found = [there.getcell(name, row) for row in range(there.nrows())]
                np.testing.assert_array_equal(np.reshape(found, values.shape), values, err_msg=name)

    table, rows = tv.Table(path, "r+"), before
    for count in [1, 30, 2, 1000]:
        new = table.add_rows(count, shapes=None if rows else {"ANY": any_shape})
        assert (new, len(table)) == (slice(rows, rows + count, 1), rows + count)
        for name, values in wanted.items():
            # An incremental value belongs to all rows up to the next one.
            last = (
                values[-1:]
                if manager == "IncrementalStMan" and rows
                else np.zeros((1, *values.shape[1:]), values.dtype)
            )
            wanted[name] = np.concatenate([values, np.repeat(last, count, 0)])
        is_right()
        for name in shapes:
            wanted[name][new] = some(kind, (count, *wanted[name].shape[1:]))
            table[name][new] = wanted[name][new]
        is_right()
        rows += count
    assert_same_table(path)

    # casacore goes on with it, and we go on after that.
    with open_table(str(path), readonly=False, ack=False) as there:
        there.addrows(40)
        there.putcell("TEXT", rows + 39, "a text that is longer than eight bytes")
        there.putcell("ANY", rows + 39, np.ones((5, 1), wanted["ANY"].dtype))
        there.putcell("SCALAR", rows + 39, wanted["SCALAR"][0].item())
        for name in ["SCALAR", "FIXED", "TEXT"]:
            wanted[name] = np.concatenate([wanted[name], there.getcol(name, rows)])
        for row in range(rows):
            np.testing.assert_array_equal(there.getcell("ANY", row), wanted["ANY"][row])
    del wanted["ANY"]
    new = tv.Table(path, "r+").add_rows(5)
    for name, values in wanted.items():
        last = values[-1:] if manager == "IncrementalStMan" else np.zeros((1, *values.shape[1:]), values.dtype)
        wanted[name] = np.concatenate([values, np.repeat(last, 5, 0)])
    is_right()
    assert [tv.Table(path)["ANY"].shape(row) for row in (rows + 39, new.stop - 1)] == [(5, 1)] * 2
    assert_same_table(path)


@pytest.mark.parametrize("endian", ["little", "big"])
@pytest.mark.parametrize("kind", ["bool", "short", "complex"])
@pytest.mark.parametrize("before", [0, 40])
@pytest.mark.parametrize("manager", TILES)
def test_cells_in_tiles(tmp_path, manager, before, kind, endian):
    """Cubes become longer, or there are new ones."""
    cell = (9, 7)
    is_cell = manager == "TiledCellStMan"
    info = {"SPEC": {"DEFAULTTILESHAPE": [4, 3] if is_cell else [4, 3, 5]}, "TYPE": manager, "NAME": "X"}
    column = describe("X", kind, cell if manager == "TiledColumnStMan" else 2, manager)
    columns = [column, describe("OTHER", "int", (), "StandardStMan")]
    hypercolumns = {"X": {"HCndim": 2 if is_cell else 3, "HCdatanames": ["X"]}}

    def fill(there):
        for row in range(before):
            there.putcell("X", row, some(kind, cell if manager == "TiledColumnStMan" else (row // 9 % 3 + 1, 7)))

    more = {"endian": endian, "dminfo": {"*1": info | {"COLUMNS": ["X"]}}, "hypercolumns": hypercolumns}
    ours, theirs = ours_and_theirs(tmp_path, columns, before, fill, **more)
    table, rows = tv.Table(ours, "r+"), before
    shapes = [cell, (3, 7), cell, (2, 2), (2, 2)] if manager != "TiledColumnStMan" else [cell] * 5
    for count, shape in zip([1, 30, 3, 100, 7], shapes, strict=True):
        new = table.add_rows(count, shapes={"X": shape})
        add(theirs, count)
        assert table["X"].shape(new.start) == shape and not table["X"].read(new, library="numpy").any()
        values = some(kind, (count, *shape))
        table["X"][new] = values
        put(theirs, "X", range(new.start, new.stop), values)
        rows += count
        assert_same(ours, theirs)
    assert_same_table(ours)
    # The files are as long as those of casacore, which chooses the same tiles.
    sizes = [
        {file: os.path.getsize(path / file) for file in os.listdir(path) if "TSM" in file} for path in (ours, theirs)
    ]
    assert sizes[0] == sizes[1]
    for path in [ours, theirs]:
        add(path, 4)
        with open_table(str(path), readonly=False, ack=False) as there:
            there.putcell("X", rows + 2, np.ones(shapes[1] if not is_cell else (4, 4), some(kind, (1,)).dtype))
    assert_same(ours, theirs)
    # Rows that nobody has written come before the next ones.
    new = tv.Table(ours, "r+").add_rows(6, like=rows + 2)
    undefined = [None if manager != "TiledColumnStMan" else cell] * 2
    found = [tv.Table(ours)["X"].shape(row) for row in (rows, rows + 3, rows + 2, new.stop - 1)]
    assert found[:2] == undefined and found[2] == found[3]
    assert_same_table(ours)


def test_a_table_of_ours(tmp_path):
    """The small columns are together in one storage manager, and each large one has its own."""
    columns = {
        "A": np.arange(5.0),
        "B": np.zeros((5, 3), "c8"),
        "NAME": ["", "short", "a longer name", "x", "y"],
        "BIG": np.ones((5, 64, 4), "c8"),
        "FLAG": np.ones((5, 64, 4), bool),
    }
    table = tv.Table.create(tmp_path / "t", columns)
    kinds = {name: table[name].manager for name in table.columns}
    assert set(kinds.values()) >= {"StandardStMan", "TiledShapeStMan"}
    for count in [1, 1, 100, 3]:
        new = table.add_rows(count)
        table["A"][new] = np.arange(new.start, new.stop)
        table["BIG"][new] = 2
    assert len(table) == 110 and table["NAME"][2:7] == ["a longer name", "x", "y", "", ""]
    np.testing.assert_array_equal(table["A"][:], np.arange(110))
    assert (table["BIG"][5:] == 2).all() and (table["BIG"][:5] == 1).all()
    assert table["FLAG"][:5].all() and not table["FLAG"][5:].any()
    assert table["BIG"].read([0, 109]).shape == (2, 64, 4)
    assert_same_table(tmp_path / "t")


def test_a_small_index_does_not_let_the_file_grow(tmp_path):
    """The buckets of an old index are used again."""
    columns = {"A": np.arange(4)}
    table = tv.Table.create(tmp_path / "t", columns)
    sizes = []
    for _ in range(300):
        table.add_rows(16)
        sizes.append(os.path.getsize(tmp_path / "t" / "table.f0"))
    rows = len(table)
    # 128 bytes of a bucket have 32 rows, and the index 8 bytes for each bucket.
    assert rows == 4804 and sizes[-1] < 512 + 3 * rows * 4
    np.testing.assert_array_equal(table["A"][:5], [0, 1, 2, 3, 0])
    assert_same_table(tmp_path / "t")
    add(tmp_path / "t", 1000)
    table = tv.Table(tmp_path / "t", "r+")
    table.add_rows(1000)
    table["A"][:] = np.arange(6804)
    assert_same_table(tmp_path / "t")


def test_rows_that_cannot_be(tmp_path):
    columns = [describe("A", "int", (), "StandardStMan"), describe("X", "float", 2, "TiledShapeStMan")]
    columns += [describe("F", "float", (2, 2), "StandardStMan"), describe("T", "string", 1, "StandardStMan")]
    ours, theirs = ours_and_theirs(tmp_path, columns, 3)
    table = tv.Table(ours, "r+")
    with pytest.raises(ValueError, match=r'mode="r\+"'):
        tv.Table(ours).add_rows(1)
    for more, error, text in [
        ({"like": 3}, ValueError, "no row 3"),
        ({"like": -4}, IndexError, "no row -4"),
        ({"shapes": {"B": (1, 1)}}, ValueError, "no column B"),
        ({"shapes": {"A": (1, 1)}}, ValueError, "no arrays"),
        ({"shapes": {"T": (1,)}}, ValueError, "no arrays"),
        ({"shapes": {"X": (1, 1, 1)}}, ValueError, "cannot have the shape"),
        ({"shapes": {"F": (1, 1)}}, ValueError, "cannot have the shape"),
    ]:
        with pytest.raises(error, match=text):
            table.add_rows(1, **more)
    with pytest.raises(NotImplementedError, match="more than 2147483647"):
        table.add_rows(2**31)
    with pytest.raises(OverflowError):
        table.add_rows(-1)
    assert table.add_rows(0) == slice(3, 3, 1)
    assert_same(ours, theirs)
    # Without anything to be like, there is no cell, as with casacore.
    table.add_rows(2)
    assert table["X"].shape(4) is None and table["F"][4].tolist() == [[0, 0], [0, 0]]
    add(theirs, 2)
    assert_same(ours, theirs)


@pytest.mark.parametrize("manager", BUCKETS)
def test_a_damaged_shape_does_not_fill_the_disk(tmp_path, manager):
    """New rows are like the last one, whose array has to be in the file."""
    columns = [describe("X", "float", 2, manager), describe("B", "bool", 2, manager)]
    path, _ = ours_and_theirs(tmp_path, columns, 2, lambda there: there.putcell("X", 1, np.ones((3, 2), "f4")))
    with open_table(str(path), readonly=False, ack=False) as there:
        there.putcell("B", 1, np.ones((3, 3), bool))
    assert tv.Table(path)["X"].shape(1) == (3, 2) and tv.Table(path)["B"].shape(1) == (3, 3)
    (file,) = path.glob("*.f?i")
    size = file.stat().st_size
    right = b"".join(n.to_bytes(4, "little") for n in (2, 2, 3))
    assert file.read_bytes().count(right) == 1
    file.write_bytes(file.read_bytes().replace(right, right[:7] + b"\x01" + right[8:]))
    with pytest.raises(OSError, match="column X"):
        tv.Table(path, "r+").add_rows(1)
    assert len(tv.Table(path)) == 2 and file.stat().st_size == size


def test_somebody_was_interrupted(tmp_path):
    """Then the files have more rows than the table, and the next ones take their place."""
    before = 50
    names = {"S": "StandardStMan", "I": "IncrementalStMan", "C": "TiledColumnStMan"}
    names |= {"T": "TiledShapeStMan", "E": "TiledCellStMan", "A": "StandardStMan"}
    shapes = {"S": (), "I": (), "C": (4, 2), "T": 2, "E": 2, "A": 2}
    columns = [describe(name, "float", shapes[name], manager) for name, manager in names.items()]
    info = {"TYPE": "TiledColumnStMan", "NAME": "C", "COLUMNS": ["C"], "SPEC": {"DEFAULTTILESHAPE": [2, 4, 8]}}
    path, given = tmp_path / "t", {name: (4, 2) for name in "TEA"}
    with make(path, columns, before, dminfo={"*1": info}) as there:
        for name, shape in shapes.items():
            for row in range(before):
                there.putcell(name, row, np.full((4, 2), row, "f4") if shape else float(row))
    wanted = {name: tv.Table(path)[name].read(library="numpy") for name in names}
    old = {name: (path / name).read_bytes() for name in ["table.dat", "table.lock"]}
    for count, other in [(1, (4, 2)), (300, (3, 3)), (7, (4, 2)), (90, (4, 2))]:
        tv.Table(path, "r+").add_rows(count, shapes={name: other for name in given})
        for name, data in old.items():
            (path / name).write_bytes(data)
        # Everything that was there still is.
        assert len(tv.Table(path)) == before
        for name, values in wanted.items():
            np.testing.assert_array_equal(tv.Table(path)[name].read(library="numpy"), values)
    table = tv.Table(path, "r+")
    table.add_rows(20, shapes=given)
    for name in names:
        new = np.full((20, 4, 2)[: 3 if shapes[name] else 1], before - 1.0 if name == "I" else 0.0, "f4")
        both = np.concatenate([wanted[name], new])
        np.testing.assert_array_equal(table[name].read(library="numpy"), both, err_msg=name)
    assert_same_table(path)


def test_managers_without_new_rows(tmp_path):
    """The error comes before anything changes."""
    path = tmp_path / "t"
    columns = [describe("A", "int", (), "StandardStMan"), describe("B", "int", (), "StManAipsIO")]
    with make(path, columns, 5) as there:
        there.putcol("A", np.arange(5))
    with pytest.raises(NotImplementedError, match="column B: its storage manager cannot have new rows"):
        tv.Table(path, "r+").add_rows(3)
    assert len(tv.Table(path)) == 5 and tv.Table(path)["A"][:].tolist() == [0, 1, 2, 3, 4]
    assert_same_table(path)
