"""Compares tables with what python-casacore reads from them."""

import collections
import itertools

import numpy as np
import torchvisibility as tv
from casacore.tables import table as open_table

# What python-casacore calls the types.
TYPES = {
    "boolean": "bool",
    "uchar": "uint8",
    "short": "int16",
    "ushort": "uint16",
    "int": "int32",
    "integer": "int32",
    "uint": "uint32",
    "int64": "int64",
    "float": "float32",
    "double": "float64",
    "complex": "complex64",
    "dcomplex": "complex128",
    "string": "string",
    "record": "record",
}
# How many bytes were compared of each kind of column, to see that the comparison has something to say.
COMPARED = collections.Counter()
# Bytes of one comparison, so that large columns fit into memory.
PIECE = 1 << 26


def tables_in(path):
    """The folder of a table and those of all tables inside of it."""
    return sorted(file.parent for file in path.rglob("table.dat"))


def assert_same_table(path):
    """Everything that can be read has to be the same: columns, types, keywords, shapes and values."""
    ours, theirs = tv.Table(path), open_table(str(path), ack=False)
    assert len(ours) == theirs.nrows()
    assert sorted(ours.columns) == sorted(theirs.colnames())
    assert_same_keywords(ours.keywords, theirs.getkeywords())
    for name in ours.columns:
        try:
            assert_same_column(ours[name], theirs, name)
        except Exception as error:
            error.add_note(f"in the column {name} of {path}, which {ours[name].manager} has written")
            raise


def assert_same_column(ours, table, name):
    assert ours.dtype == TYPES[table.coldatatype(name)]
    assert ours.is_array != table.isscalarcol(name)
    assert_same_keywords(ours.keywords, table.getcolkeywords(name))
    for first, end, shape in runs(table, name):
        assert ours.shape(first) == shape and ours.shape(end - 1) == shape
        if shape is None or ours.dtype == "record":
            continue
        # casacore cannot read several cells at once from this layout.
        is_single = ours.manager == "TiledCellStMan"
        step = 1 if is_single else max(1, PIECE // (max(1, int(np.prod(shape))) * 16))
        for start in range(first, end, step):
            n = min(step, end - start)
            theirs = table.getcell(name, start)[None] if is_single else table.getcol(name, start, n)
            assert_same_values(ours, slice(start, start + n), theirs)


def assert_same_values(ours, rows, theirs):
    if ours.dtype == "string":
        if isinstance(theirs, dict):
            theirs = np.array(theirs["array"], dtype=object).reshape(theirs["shape"]).reshape(theirs["shape"][0], -1)
            theirs = theirs.tolist()
        assert ours.read(rows) == theirs
        return
    mine = ours.read(rows, library="numpy")
    assert mine.dtype == ours.dtype
    if ours.dtype == "uint8":
        theirs = theirs.astype(np.uint8)  # python-casacore returns 16 bits
    # An empty array loses its other axes in python-casacore.
    assert mine.shape == theirs.shape or mine.size == theirs.size == 0
    COMPARED[ours.manager, ours.dtype, ours.is_array] += mine.nbytes
    # The same bits, also for numbers that are none.
    assert mine.tobytes() == np.ascontiguousarray(theirs).tobytes()


def runs(table, name):
    """Rows that follow each other and have cells of the same shape. It is None where nobody wrote a cell."""
    n = table.nrows()
    if table.isscalarcol(name):
        yield from [(0, n, ())] if n else []
        return
    defined = [table.iscelldefined(name, row) for row in range(n)]
    for is_defined, rows in itertools.groupby(range(n), key=defined.__getitem__):
        rows = list(rows)
        if not is_defined:
            yield rows[0], rows[-1] + 1, None
            continue
        texts = table.getcolshapestring(name, rows[0], len(rows))
        if len(texts) == 1:
            texts = texts * len(rows)
        first = rows[0]
        for text, same in itertools.groupby(texts):
            end = first + len(list(same))
            yield first, end, tuple(int(length) for length in text.strip("[]").split(",") if length.strip())
            first = end


def assert_same_keywords(ours, theirs):
    if isinstance(theirs, dict) and set(theirs) == {"array", "shape"}:  # an array of strings
        # An empty array has no axes there.
        theirs = np.array(theirs["array"], dtype=object).reshape(theirs["shape"] or [0])
    if isinstance(theirs, dict):
        assert list(ours) == list(theirs)
        for name in theirs:
            assert_same_keywords(ours[name], theirs[name])
    elif isinstance(theirs, str) and theirs.startswith("Table: "):
        assert theirs.endswith(ours.lstrip("./"))
    elif isinstance(theirs, np.ndarray):
        assert ours == theirs.tolist()
    else:
        assert ours == theirs
