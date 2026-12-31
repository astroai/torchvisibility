"""What can stand between brackets: every library means the same by it, and what makes no sense is an error."""

import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torchvisibility as tv
import zarr
from test_ms2 import make

ROWS = 60


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    path = tmp_path_factory.mktemp("choices") / "a.ms"
    return path, make(path, rows=ROWS)


def chosen(made, rows):
    """The same rows of a part and of a column, which have to be the ones that NumPy takes for these numbers."""
    path, values = made
    found = tv.open(path, library="numpy").parts[0].read(rows, quantities=["time"])["time"]
    np.testing.assert_array_equal(tv.Table(path)["TIME"].read(rows, library="numpy"), found)
    return found, values["TIME"]


LISTS = {
    "torch": torch.tensor,
    "torch int32": lambda rows: torch.tensor(rows, dtype=torch.int32),
    "numpy": np.array,
    "numpy int8": lambda rows: np.array(rows, "i1"),
    "numpy int16 swapped": lambda rows: np.array(rows, ">i2"),
    "every second one": lambda rows: np.repeat(rows, 2)[::2],
    "jax": jnp.array,
    "list": list,
    "tuple": tuple,
    "list of NumPy": lambda rows: [np.int64(row) for row in rows],
    "list of PyTorch": lambda rows: [torch.tensor(row) for row in rows],
}


@pytest.mark.parametrize("make_list", LISTS.values(), ids=LISTS)
def test_lists_of_rows(made, make_list):
    """Also a list with a single row stays a list, or batches would lose an axis when they are small."""
    for rows in ([5], [3, -1, 3, 0], [59, 2]):
        found, values = chosen(made, make_list(rows))
        np.testing.assert_array_equal(found, values[rows], strict=True)


@pytest.mark.parametrize("dtype", ["u1", "u2", "u4", "u8"])
def test_rows_without_signs(made, dtype):
    found, values = chosen(made, np.array([3, 59, 0], dtype))
    np.testing.assert_array_equal(found, values[[3, 59, 0]], strict=True)
    with pytest.raises(IndexError, match="is not on axis 0|too large"):
        chosen(made, np.array([np.iinfo(dtype).max], dtype))


@pytest.mark.parametrize("make_list", [torch.tensor, np.array, jnp.array, list], ids=["torch", "numpy", "jax", "list"])
def test_booleans(made, make_list):
    """They say of each row whether it is wanted. In Python, `True` is also the number 1."""
    wanted = [row % 7 == 3 for row in range(ROWS)]
    found, values = chosen(made, make_list(wanted))
    np.testing.assert_array_equal(found, values[wanted], strict=True)
    with pytest.raises(IndexError, match="has 59 entries, and the axis has 60"):
        chosen(made, make_list(wanted[1:]))


@pytest.mark.parametrize("row", [7, -7, np.int64(7), np.array(7), torch.tensor(7), jnp.array(7)], ids=repr)
def test_a_single_row(made, row):
    found, values = chosen(made, row)
    assert found.shape == () and found == values[int(row)]


@pytest.mark.parametrize(
    "rows", [[], (), range(0), np.array([]), torch.tensor([]), jnp.array([]), slice(9, 3)], ids=repr
)
def test_no_rows(made, rows):
    assert chosen(made, rows)[0].shape == (0,)


@pytest.mark.parametrize(
    ("rows", "error"),
    [
        (True, TypeError),
        (np.bool_(True), TypeError),
        (torch.tensor(True), TypeError),
        ([True, 5], TypeError),
        ([5, "a"], TypeError),
        ([[1, 2], [3, 4]], TypeError),
        (1.5, TypeError),
        ("TIME", TypeError),
        (np.array([1.0, 2.0]), TypeError),
        (torch.ones(2, 2, dtype=torch.int64), IndexError),
        (60, IndexError),
        ([0, -61], IndexError),
        ([10**30], IndexError),
        (slice(None, None, -1), ValueError),
    ],
    ids=repr,
)
def test_rows_that_make_no_sense(made, rows, error):
    with pytest.raises(error):
        tv.Table(made[0])["TIME"][rows]
    with pytest.raises(error):
        tv.open(made[0]).parts[0][rows]


def test_other_axes(made):
    path, values = made
    part, column = tv.open(path, library="numpy").parts[0], tv.Table(path)["DATA"]
    np.testing.assert_array_equal(part[2:9:3, np.int64(-1), "YY"]["vis"], values["DATA"][2:9:3, -1, 1])
    np.testing.assert_array_equal(column[4, ..., torch.tensor(1)], values["DATA"][4, ..., 1])
    for channels in ([0, 1], torch.tensor([1]), np.array([0, 2])):
        with pytest.raises(TypeError, match="only rows can be a list or a tensor"):
            part[:, channels]
        with pytest.raises(TypeError, match="only rows can be a list or a tensor"):
            column[:, channels]
    with pytest.raises(TypeError, match="an index has numbers, slices"):
        column[:, True]
    with pytest.raises(IndexError, match="a part has rows, channels and polarizations"):
        part[0, 0, 0, 0]


def test_names_with_mistakes(made):
    """They would do nothing, and nobody would see that."""
    part = tv.open(made[0]).parts[0]
    with pytest.raises(ValueError, match="there is no quantity viz"):
        part.read(quantities=["viz"])
    with pytest.raises(ValueError, match="there is a type for uwv, which is no quantity"):
        part.read(dtypes={"uwv": "float32"})
    with pytest.raises(ValueError, match="there is a tensor for time, which is not among the quantities"):
        part.read(quantities=["uvw"], out={"time": torch.empty(ROWS, dtype=torch.float64)})
    with pytest.raises(ValueError, match="uvw is there twice"):
        part.read(quantities=["uvw", "vis", "uvw"])
    # One set of types can serve for many reads.
    assert part.read(quantities=["uvw"], dtypes={"uvw": "float32", "weights": "float16"})["uvw"].dtype == torch.float32


def test_results_in_the_same_memory(made):
    part = tv.open(made[0]).parts[0]
    both = torch.empty(2 * ROWS, dtype=torch.int32)
    with pytest.raises(ValueError, match="share their memory"):
        part.read(out={"antenna1": both[:ROWS], "antenna2": both[ROWS - 1 : -1]})
    part.read(out={"antenna2": both[ROWS:], "antenna1": both[:ROWS]})
    np.testing.assert_array_equal(both, np.concatenate([made[1]["ANTENNA1"], made[1]["ANTENNA2"]]))


@pytest.mark.filterwarnings("ignore")
def test_text(made, tmp_path):
    """It has no tensors, so parts of cells or a tensor for the result would be passed over."""
    column = tv.Table(made[0]).subtable("ANTENNA")["NAME"]
    assert column[...] == column[:] == ["A", "B", "C"] and column[1] == "B" and column[[2, 0]] == ["C", "A"]
    with pytest.raises(TypeError, match="text comes as a list"):
        column[0, 0]
    with pytest.raises(TypeError, match="text comes as a list"):
        column.read(out=torch.empty(3))
    zarr.open_group(tmp_path, mode="w").create_array("name", shape=(3,), dtype="<U1")[...] = np.array(["A", "B", "C"])
    variable = tv.Group(tmp_path)["name"]
    assert variable[...] == variable.read() == ["A", "B", "C"]
    with pytest.raises(TypeError, match="text comes as a list"):
        variable.read(out=torch.empty(3))
    with pytest.raises(IndexError, match="first axis only"):
        variable[0, 0]


def test_what_a_store_says_about_itself(tmp_path):
    group = zarr.open_group(tmp_path, mode="w")
    group.create_group("inner").create_array("x", shape=(5, 2), dtype="f4")
    ours = tv.Group(tmp_path)
    assert repr(ours) == f"Group({tmp_path}, 0 variables, 1 groups)" and str(ours["inner"].path) == f"{tmp_path}/inner"
    variable = ours["inner/x"]
    assert repr(variable) == f"Variable({tmp_path}/inner/x, float32, [5, 2])"
    assert len(variable) == 5 and variable and str(variable.path) == f"{tmp_path}/inner/x"
