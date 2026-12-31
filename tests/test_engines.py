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
