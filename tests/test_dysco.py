"""Columns that casacore has written with Dysco have to give the same bits here."""

import shutil

import numpy as np
import pytest
import torch
import torchvisibility as tv
from casacore.tables import maketabdesc
from casacore.tables import table as open_table
from conftest import DATA
from test_tables import describe, make, some_slice

RANDOM = np.random.default_rng(1)
SPEC = {
    "distribution": "TruncatedGaussian",
    "normalization": "AF",
    "distributionTruncation": 2.5,
    "studentTNu": 0.0,
    "dataBitCount": 10,
    "weightBitCount": 12,
}


def dysco(path, times=3, antennas=5, shape=(7, 4), endian="little", columns=("DATA", "WEIGHT_SPECTRUM"), **spec):
    """A table with all pairs of antennas at some times, and random values with a few that are not finite."""
    first, second = np.triu_indices(antennas)
    rows = times * len(first)
    kinds = {name: "float" if "WEIGHT" in name else "complex" for name in columns}
    described = [
        *(describe(name, "int", (), "StandardStMan") for name in ("ANTENNA1", "ANTENNA2", "FIELD_ID", "DATA_DESC_ID")),
        describe("TIME", "double", (), "IncrementalStMan"),
        *(describe(name, kind, shape, "DyscoStMan") for name, kind in kinds.items()),
    ]
    info = {"NAME": "DyscoStMan", "SEQNR": 1, "TYPE": "DyscoStMan", "COLUMNS": list(columns), "SPEC": SPEC | spec}
    with make(path, described, rows, endian, {"*1": info}) as table:
        table.putcol("ANTENNA1", np.tile(first, times))
        table.putcol("ANTENNA2", np.tile(second, times))
        table.putcol("TIME", np.repeat(5e9 + 10.0 * np.arange(times), len(first)))
        for name, kind in kinds.items():
            scale = 10 ** RANDOM.uniform(-2, 2, (rows, 1, 1))
            values = RANDOM.normal(size=(rows, *shape, 2)) * scale[..., None]
            if kind == "float":
                table.putcol(name, np.abs(values[..., 0]).astype("f4"))
                continue
            values[RANDOM.random(values.shape) < 0.02] = np.nan
            table.putcol(name, values.astype("f4").view("c8")[..., 0])
    return rows


def compress(source, target, **spec):
    """A copy of a Measurement Set, with its visibilities and weights in Dysco."""
    shutil.copytree(source, target)
    names = ["DATA", "WEIGHT_SPECTRUM"]
    info = {"NAME": "DyscoStMan", "SEQNR": 100, "TYPE": "DyscoStMan", "COLUMNS": names, "SPEC": SPEC | spec}
    with open_table(str(target), ack=False, readonly=False) as table:
        values = {name: table.getcol(name) for name in names}
        shape = values["DATA"].shape[1:]
        table.removecols(names)
        kinds = zip(names, ["complex", "float"])
        table.addcols(maketabdesc([describe(name, kind, shape, "DyscoStMan") for name, kind in kinds]), info)
        for name, value in values.items():
            table.putcol(name, value)


def assert_same_bits(ours, theirs):
    """Values that are not a number can have any bits that say so."""
    ours, theirs = (np.ascontiguousarray(x).view("f4") for x in (ours, theirs))
    assert ours.shape == theirs.shape
    same = (ours.view("u4") == theirs.view("u4")) | (np.isnan(ours) & np.isnan(theirs))
    assert same.all(), f"{(~same).sum()} of {same.size} are different"


def assert_same(path, names=("DATA", "WEIGHT_SPECTRUM")):
    ours = tv.Table(path)
    with open_table(str(path), ack=False) as theirs:
        for name in names:
            assert ours[name].manager == "DyscoStMan"
            assert_same_bits(ours[name][:].numpy(), theirs.getcol(name))


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8, 10, 12, 16])
@pytest.mark.parametrize("normalization", ["AF", "RF", "Row"])
@pytest.mark.parametrize("distribution", ["Gaussian", "Uniform", "StudentT", "TruncatedGaussian"])
def test_all_kinds(tmp_path, distribution, normalization, bits):
    more = {"dataBitCount": bits, "weightBitCount": bits, "studentTNu": 2.5}
    dysco(tmp_path / "t", distribution=distribution, normalization=normalization, **more)
    assert_same(tmp_path / "t")


@pytest.mark.parametrize("normalization", ["AF", "RF", "Row"])
@pytest.mark.parametrize("shape", [(1, 1), (5, 1), (3, 2), (33, 4), (2, 3)])
@pytest.mark.parametrize("endian", ["little", "big"])
def test_shapes(tmp_path, endian, shape, normalization):
    names = ("DATA", "WEIGHT_SPECTRUM", "MODEL_DATA")
    dysco(tmp_path / "t", shape=shape, endian=endian, normalization=normalization, columns=names, dataBitCount=6)
    assert_same(tmp_path / "t", names)


def test_a_time_with_fewer_rows(tmp_path):
    """The last block has room for all pairs, and only some of them are there."""
    path = tmp_path / "t"
    rows, more = dysco(path), 7
    with open_table(str(path), ack=False, readonly=False) as table:
        table.addrows(more)
        for name in ("ANTENNA1", "ANTENNA2"):
            table.putcol(name, table.getcol(name, 0, more), rows, more)
        table.putcol("TIME", np.full(more, 6e9), rows, more)
        for name in ("DATA", "WEIGHT_SPECTRUM"):
            table.putcol(name, np.nan_to_num(table.getcol(name, 0, more)), rows, more)
    ours = {name: tv.Table(path)[name][rows:].numpy() for name in ("DATA", "WEIGHT_SPECTRUM")}
    # casacore asks for the antennas of all rows that a block has room for.
    with open_table(str(path), ack=False, readonly=False) as table:
        table.addrows(15 - more)
    with open_table(str(path), ack=False) as table:
        for name, values in ours.items():
            assert np.abs(values).max() > 0
            assert_same_bits(values, table.getcol(name, rows, more))


@pytest.mark.parametrize("bits", [3, 10, 16])
@pytest.mark.parametrize("normalization", ["AF", "RF", "Row"])
def test_sections(tmp_path, normalization, bits):
    """Any rows and any part of the cells are the same as from everything."""
    shape, more = (53, 3), {"dataBitCount": bits, "weightBitCount": bits}
    rows = dysco(tmp_path / "t", times=6, shape=shape, normalization=normalization, **more)
    table = tv.Table(tmp_path / "t")
    for name in ("DATA", "WEIGHT_SPECTRUM"):
        column = table[name]
        value = column[:].numpy()
        assert_same_bits(value, open_table(str(tmp_path / "t"), ack=False).getcol(name))
        for _ in range(60):
            some_rows = [some_slice(rows), RANDOM.integers(-rows, rows, 13), int(RANDOM.integers(rows))]
            channel = int(RANDOM.integers(53))
            for chosen in some_rows:
                for channels in [some_slice(53), channel, slice(channel, channel + 4), slice(channel, None, 7)]:
                    key = (channels, some_slice(3))
                    expected = value[chosen][(slice(None),) * (not isinstance(chosen, int)) + key]
                    for threads in (1, 3):
                        assert_same_bits(column.read(chosen, key, threads=threads).numpy(), expected)


def test_rows_that_nobody_has_written(tmp_path):
    rows = dysco(tmp_path / "t")
    with open_table(str(tmp_path / "t"), ack=False, readonly=False) as table:
        table.addrows(20)
    ours = tv.Table(tmp_path / "t")
    assert len(ours["DATA"][:rows]) == rows
    for name in ("DATA", "WEIGHT_SPECTRUM"):
        with pytest.raises(OSError, match="is it complete"):
            ours[name][:]


def test_wrong_antennas(tmp_path):
    dysco(tmp_path / "t")
    for antenna in (5, -1):
        with open_table(str(tmp_path / "t"), ack=False, readonly=False) as table:
            table.putcell("ANTENNA2", 3, antenna)
        ours = tv.Table(tmp_path / "t")
        assert ours["WEIGHT_SPECTRUM"][:].isfinite().all()
        with pytest.raises(OSError, match=f"none with the number {antenna}"):
            ours["DATA"][:]


@pytest.mark.parametrize("normalization", ["AF", "RF", "Row"])
def test_an_observation(tmp_path, normalization):
    """A Measurement Set with compressed columns is an observation like others, on every device."""
    path = DATA / "small_meerkat.ms"
    if not path.exists():
        pytest.skip(f"{path} is not here")
    compress(path, tmp_path / "small.ms", normalization=normalization)
    assert_same(tmp_path / "small.ms")
    plain, ours = (tv.open(path).parts[0] for path in (path, tmp_path / "small.ms"))
    plain, ours = plain.read(channels=slice(3, 20)), ours.read(channels=slice(3, 20))
    assert ours.keys() == plain.keys()
    for name in ours.keys() - {"vis", "weights"}:
        assert torch.equal(ours[name], plain[name])
    with open_table(str(tmp_path / "small.ms"), ack=False) as table:
        first = table.query("DATA_DESC_ID == 0").getcol("DATA")[:, 3:20]
    assert_same_bits(
        np.sort_complex(np.nan_to_num(ours["vis"].numpy().ravel())), np.sort_complex(np.nan_to_num(first.ravel()))
    )


def pairs(antennas, times):
    """The first and the second antenna of each row, without those of an antenna with itself."""
    first, second = np.triu_indices(antennas, 1)
    return np.tile(first, times), np.tile(second, times)


def noise(antennas=12, times=4, shape=(16, 4)):
    """Visibilities of antennas and channels that are not alike, with a source."""
    first, second = pairs(antennas, times)
    gains, band = 10 ** RANDOM.uniform(-0.5, 0.5, antennas), 10 ** RANDOM.uniform(-0.3, 0.3, shape)
    values = 2 + RANDOM.normal(size=(len(first), *shape)) + 1j * RANDOM.normal(size=(len(first), *shape))
    return (values * (gains[first] * gains[second])[:, None, None] * band).astype("c8")


def rounded(path, values, antennas=12, name="DATA", **spec):
    """A table that casacore has made, with these values in Dysco."""
    first, second = pairs(antennas, times := len(values) // (antennas * (antennas - 1) // 2))
    names = ("ANTENNA1", "ANTENNA2", "FIELD_ID", "DATA_DESC_ID")
    described = [*(describe(name, "int", (), "StandardStMan") for name in names)]
    described += [describe("TIME", "double", (), "StandardStMan")]
    kind = "complex" if values.dtype == "c8" else "float"
    described += [describe(name, kind, values.shape[1:], "DyscoStMan")]
    info = {"NAME": "DyscoStMan", "SEQNR": 1, "TYPE": "DyscoStMan", "COLUMNS": [name], "SPEC": SPEC | spec}
    with make(path, described, len(values), "little", {"*1": info}) as table:
        table.putcol("ANTENNA1", first)
        table.putcol("ANTENNA2", second)
        table.putcol("TIME", np.repeat(5e9 + 10.0 * np.arange(times), len(first) // times))
        table.putcol(name, values)


def loss(found, values):
    found = found.numpy() if isinstance(found, torch.Tensor) else found
    return np.sqrt(np.mean(np.abs(found - values) ** 2) / np.mean(np.abs(values) ** 2))


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8, 10, 12, 16])
@pytest.mark.parametrize("normalization", ["AF", "RF", "Row"])
@pytest.mark.parametrize("distribution", ["Gaussian", "Uniform", "StudentT", "TruncatedGaussian"])
def test_write_all_kinds(tmp_path, distribution, normalization, bits):
    """Values lose no more than with casacore, both in its own column and in a new one, and it reads the same bits."""
    path, values = tmp_path / "t", noise()
    rounded(path, values, distribution=distribution, normalization=normalization, dataBitCount=bits, studentTNu=5.0)
    theirs = loss(tv.Table(path)["DATA"][:], values)
    values[5, 3, 1], values[7, :, 2], values[9] = complex(np.nan, 2), 0, 0
    known = np.nan_to_num(values)
    table = tv.Table(path, "r+")
    table["DATA"][:] = values
    dysco = tv.Dysco(bits, normalization=normalization, distribution=distribution, nu=5.0)
    table.add_column("NEW", values, like="DATA", compress=dysco)
    for name in ("DATA", "NEW"):
        assert_same(path, [name])
        found = tv.Table(path)[name][:].numpy()
        assert np.isnan(found[5, 3, 1].real) and np.isfinite(found[5, 3, 1].imag) and np.isnan(found).sum() == 1
        assert not found[7, :, 2].any() and not found[9].any()
        assert loss(np.nan_to_num(found), known) < 1.1 * theirs + 1e-6
    with open_table(str(path), ack=False) as table:
        spec = {info["COLUMNS"][0]: info for info in table.getdminfo().values()}["NEW"]
    assert spec["TYPE"] == "DyscoStMan"
    assert spec["SPEC"]["dataBitCount"] == bits and spec["SPEC"]["normalization"] == normalization
    assert spec["SPEC"]["distribution"] == distribution.replace("tT", "tsT")  # as casacore calls it


def test_the_mean_is_right(tmp_path):
    """Values of 4 bits are far apart, but the mean of many is not wrong, even if all of them are the same."""
    values = np.full((66 * 40, 64, 2), 0.31 + 0.07j, "c8")
    values[:, ::8] = 1 + 1j
    rounded(tmp_path / "t", values, normalization="Row", dataBitCount=4)
    column = tv.Table(tmp_path / "t", "r+")["DATA"]
    column[:] = values
    found = column[:, 1].numpy()
    assert len(np.unique(found)) > 1 and np.abs(found - values[:, 1]).max() > 0.02
    assert abs(found.mean() - values[0, 1, 0]) < 0.003


@pytest.mark.parametrize("normalization", ["AF", "RF", "Row"])
def test_write_a_part(tmp_path, normalization):
    path, values = tmp_path / "t", noise(times=6)
    rounded(path, values, normalization=normalization)
    table = tv.Table(path, "r+")
    before = table["DATA"][:].numpy()
    # Values like those before them leave all other rows as they are.
    some = np.sort(RANDOM.choice(len(values), 40, replace=False))
    new = before[some] * np.complex64(0.5 + 0.5j)
    table["DATA"][some] = new
    after = tv.Table(path)["DATA"][:].numpy()
    others = np.setdiff1d(np.arange(len(values)), some)
    np.testing.assert_array_equal(after[others], before[others])
    assert loss(after[some], new) < 0.005
    # Some channels of any rows, also twice.
    wanted = after.copy()
    for rows, channels in [([5, 5, 300, 7], slice(2, 9, 3)), (slice(10, 200, 7), 4), (slice(None), slice(0, 2))]:
        shape = wanted[rows][:, channels].shape
        new = (RANDOM.normal(size=shape) + 1j * RANDOM.normal(size=shape)).astype("c8")
        table["DATA"][rows, channels] = new
        for row, value in zip(np.arange(len(values))[rows], new, strict=True):
            wanted[row, channels] = value
    assert loss(tv.Table(path)["DATA"][:], wanted) < 0.008
    assert_same(path, ["DATA"])


@pytest.mark.parametrize("normalization", ["AF", "RF", "Row"])
def test_write_piece_by_piece(tmp_path, normalization):
    """Pieces that do not end where a block does are not much worse than everything at once."""
    path, values = tmp_path / "t", noise(times=8)
    rounded(path, noise(times=8), normalization=normalization)
    column = tv.Table(path, "r+")["DATA"]
    column[:] = values
    at_once = loss(column[:], values)

    def write():
        for start in range(0, len(values), 100):
            column[start : start + 100] = values[start : start + 100]

    column[:] = noise(times=8)
    write()
    assert loss(column[:], values) < 1.6 * at_once
    # Factors of antennas are for all rows of a block. Stronger ones would ruin the others.
    column[:] = noise(times=8) * 1000
    if normalization == "AF":
        with pytest.raises(ValueError, match="row 66 .* Write all rows from 66 to 132 at once, .* every 66 rows"):
            write()
    else:
        write()
        assert loss(column[:], values) < 1.6 * at_once
    assert_same(path, ["DATA"])


def test_write_weights(tmp_path):
    values = np.abs(noise()).astype("f4")
    values[:] = values[..., :1]
    path = tmp_path / "t"
    rounded(path, values, name="WEIGHT_SPECTRUM")
    table = tv.Table(path, "r+")
    np.testing.assert_allclose(table["WEIGHT_SPECTRUM"][:], values, atol=values.max() / 4000)
    before = table["WEIGHT_SPECTRUM"][:]
    table["WEIGHT_SPECTRUM"][:] = before
    np.testing.assert_allclose(table["WEIGHT_SPECTRUM"][:], before, rtol=1e-6)
    new = values[::-1] * 3
    new[4, 2] = [5, 1, 3, 2]
    table["WEIGHT_SPECTRUM"][:] = new
    with pytest.raises(ValueError, match="are called WEIGHT_SPECTRUM"):
        table.add_column("SIGMA_SPECTRUM", new, compress=tv.Dysco())
    new[4, 2] = 1  # casacore takes the smallest as well
    np.testing.assert_allclose(table["WEIGHT_SPECTRUM"][:], new, atol=new.max() / 4000)
    table["WEIGHT_SPECTRUM"][3:9, 1:3] = 0.5
    new[3:9, 1:3] = 0.5
    np.testing.assert_allclose(table["WEIGHT_SPECTRUM"][:], new, atol=new.max() / 3000)
    assert_same(path, ["WEIGHT_SPECTRUM"])
    before = table["WEIGHT_SPECTRUM"][:]
    for wrong in (np.nan, np.inf, -1.0):
        with pytest.raises(ValueError, match="no weight"):
            table["WEIGHT_SPECTRUM"][3] = wrong
    assert (table["WEIGHT_SPECTRUM"][:] == before).all()
    table.add_column("WEIGHT_SPECTRUM", new.astype("f8"), replace=True, compress=tv.Dysco(weight_bits=16))
    np.testing.assert_allclose(table["WEIGHT_SPECTRUM"][:], new, atol=new.max() / 60000)
    assert_same(path, ["WEIGHT_SPECTRUM"])


def test_autocorrelations(tmp_path):
    """Factors of antennas have no room for them, and nobody should lose them without a word."""
    dysco(path := tmp_path / "t", columns=("DATA",))
    table = tv.Table(path, "r+")
    is_auto = table["ANTENNA1"][:] == table["ANTENNA2"][:]
    values = torch.randn(table["DATA"].read().shape, dtype=torch.complex64)
    values[is_auto] = 1000 + 3 * values[is_auto].real.to(torch.complex64)
    before = table["DATA"][:]
    with pytest.raises(ValueError, match="with itself are .* times too strong"):
        table["DATA"][:] = values
    np.testing.assert_array_equal(table["DATA"][:], before)
    table.add_column("RF", values, compress=tv.Dysco())
    found = table["RF"][:]
    for chosen in (is_auto, ~is_auto):
        assert loss(found[chosen], values[chosen].numpy()) < 0.004
    table["DATA"][:] = torch.where(is_auto[:, None, None], values / 1000, values)
    assert_same(path, ["DATA", "RF"])


@pytest.mark.parametrize("normalization", ["AF", "RF", "Row"])
def test_new_rows(tmp_path, normalization):
    """They are zero, also in a block that has been there before. casacore needs all rows of a block."""
    path = tmp_path / "t"
    rows = dysco(path, normalization=normalization)
    table = tv.Table(path, "r+")
    before = {name: table[name][:].numpy() for name in ("DATA", "WEIGHT_SPECTRUM")}
    for count in (7, 3, 20):
        new = table.add_rows(count)
        for name in ("ANTENNA1", "ANTENNA2"):
            table[name][new] = torch.arange(count) % 5
        for name, old in before.items():
            found = table[name][:].numpy()
            assert_same_bits(found[: len(old)], old)
            assert not found[len(old) :].any()
            values = np.abs(old[RANDOM.choice(rows, count)])
            table[name][new] = np.nan_to_num(values)
            before[name] = table[name][:].numpy()
    assert len(before["DATA"]) == rows + 30
    assert_same(path)


def test_new_columns(tmp_path):
    path, values = tmp_path / "t", noise()
    rounded(path, values)
    table = tv.Table(path, "r+")
    table.add_column("MODEL_DATA", like="DATA", compress=tv.Dysco())
    assert table["MODEL_DATA"].manager == "DyscoStMan" and not table["MODEL_DATA"][:].any()
    table["MODEL_DATA"][:] = values
    size = (path / "table.f2").stat().st_size
    assert size < values.nbytes / 2.7
    table.add_column("SAME", values.astype("c16"), compress=tv.Dysco())
    # Chance is the same for everybody.
    assert (path / "table.f2").read_bytes() == (path / "table.f3").read_bytes()
    assert_same(path, ["DATA", "MODEL_DATA", "SAME"])
    files = len([*path.glob("table.f*")])
    table.add_column("DATA", values, replace=True, compress=tv.Dysco(6))
    assert len([*path.glob("table.f*")]) == files
    assert_same(path, ["DATA"])
    for wrong in (values[:, 0, 0], np.repeat(values[..., None], 2, axis=3), values != 0):
        with pytest.raises(ValueError, match="channels and polarizations|complex64 for visibilities"):
            table.add_column("OTHER", wrong, compress=tv.Dysco())
    with pytest.raises(ValueError, match="and not 5"):
        tv.Dysco(5)


@pytest.mark.parametrize("rows", [1, 3, 97, 1000, 1001, 2 * 1009])
def test_times_with_other_numbers_of_rows(tmp_path, rows):
    """casacore can read all rows, also if no two times have the same number of them."""
    path, values = tmp_path / "t", noise(antennas=30, times=5, shape=(5, 2))[:rows]
    first, second = pairs(30, 5)
    times = np.sort(RANDOM.integers(0, 1 + rows // 300, rows)).astype("f8")
    whole = {"ANTENNA1": first, "ANTENNA2": second, "FIELD_ID": first * 0, "DATA_DESC_ID": first * 0}
    columns = {name: value[:rows].astype("i4") for name, value in whole.items()}
    tv.Table.create(path, columns | {"TIME": times})
    table = tv.Table(path, "r+")
    for name in ("AF", "RF", "Row"):
        table.add_column(name, values, compress=tv.Dysco(12, normalization=name))
        assert loss(table[name][:], values) < 0.002
    assert_same(path, ["AF", "RF", "Row"])
