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
