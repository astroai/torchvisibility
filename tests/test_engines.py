"""Tables that python-casacore cannot make, and which other systems than its own can read here as well."""

import pathlib
import shutil

import numpy as np
import pytest
import torchvisibility as tv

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


@pytest.mark.parametrize("name", ["cubes", "big_cubes"])
def test_cubes_made_one_by_one(made, name):
    """TiledDataStMan: rows go along two axes of a cube, and most columns are in the header."""
    # The number of a cube, its channels and baselines, and its times.
    chunks = [(0, 6, 5, [10, 10.5, 11]), (1, 9, 5, [20, 20.5]), (2, 1, 4, [40, 40.5, 41]), (1, 9, 5, [30])]
    rows = [(i, n, 100 * i + b, t) for i, n, baselines, times in chunks for t in times for b in range(baselines)]
    table = tv.Table(made / name)
    assert len(table) == len(rows) == 42
    for column, place in {"ID": 0, "BASELINE": 2, "TIME": 3}.items():
        want = np.array([row[place] for row in rows])
        for some in (slice(None), slice(3, 40, 7), [41, 0, 17, 17, 30]):
            np.testing.assert_array_equal(table[column][some].numpy(), want[some], err_msg=column)
    for row, (number, channels, _, _) in enumerate(rows):
        data = (100 * row + np.arange(2 * channels)).reshape(channels, 2)
        np.testing.assert_array_equal(table["DATA"][row].numpy(), data)
        np.testing.assert_array_equal(table["FLAG"][row].numpy(), data % 3 == 0)
        np.testing.assert_array_equal(table["FREQUENCY"][row].numpy(), 1e9 * (number + 1) + 1e6 * np.arange(channels))
        np.testing.assert_array_equal(table["CORRELATION"][row].numpy(), [5 + number, 8 + number])
    # The same several rows at a time, also through the borders of tiles and of cubes.
    of_row = 100 * np.arange(42)[:, None, None]
    for some in (slice(0, 15), slice(2, 14, 3), [14, 3, 3, 9]):
        want = (of_row + np.arange(12).reshape(6, 2))[some]
        np.testing.assert_array_equal(table["DATA"][some].numpy(), want)
        np.testing.assert_array_equal(table["DATA"][some, 1:5:2, 1].numpy(), want[:, 1:5:2, 1])
        np.testing.assert_array_equal(table["FLAG"][some].numpy(), want % 3 == 0)
        np.testing.assert_array_equal(table["FREQUENCY"][some, 2:].numpy()[0], 1e9 + 1e6 * np.arange(2, 6))
    some = [*range(15, 25), *range(37, 42)]
    want = (of_row + np.arange(18).reshape(9, 2))[some]
    np.testing.assert_array_equal(table["DATA"][some].numpy(), want)
    with pytest.raises(ValueError, match="shape"):
        table["DATA"][10:20]


def test_change_cubes_made_one_by_one(made):
    table = tv.Table(made / "cubes", "r+")
    want = [table["DATA"][row].numpy() for row in range(42)]
    values = np.arange(3 * 9 * 2, dtype="f4").reshape(3, 9, 2) - 1000
    table["DATA"][[24, 37, 16]] = values
    for row, value in zip([24, 37, 16], values, strict=True):
        want[row] = value
    table["FLAG"][3:7] = True
    table = tv.Table(made / "cubes")
    for row in range(42):
        np.testing.assert_array_equal(table["DATA"][row].numpy(), want[row])
    assert table["FLAG"][3:7].all() and not table["FLAG"][7].all()
    table = tv.Table(made / "cubes", "r+")
    with pytest.raises(NotImplementedError, match="coordinate"):
        table["TIME"][3] = 5.0
    with pytest.raises(NotImplementedError, match="new rows"):
        table.add_rows(1)
