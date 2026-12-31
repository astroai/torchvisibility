"""Version 2 of the Measurement Set has to give what python-casacore finds in its tables."""

import pickle
import shutil

import numpy as np
import pytest
import torch
import torchvisibility as tv
from casacore.tables import default_ms, makearrcoldesc, makescacoldesc, maketabdesc, taql
from casacore.tables import table as open_table
from conftest import corpus

NAMES = "? I Q U V RR RL LR LL XX XY YX YY".split()


def sets_in(folder):
    """The Measurement Sets in a folder."""
    tables = [file.parent for file in folder.rglob("table.dat")]
    return sorted(path for path in tables if "UVW" in tv.Table(path))


@pytest.mark.parametrize("observation", [name for name in corpus() if ".ms" in name.lower()] + ["rasg"], indirect=True)
def test_real_sets(observation):
    for path in sets_in(observation):
        assert_same_set(path)


def assert_same_set(path):
    ours, main = tv.open(path, library="numpy"), open_table(str(path), ack=False)
    sub = {name: open_table(f"{path}/{name}", ack=False) for name in main.keywordnames() if (path / name).is_dir()}
    assert ours.antenna_names == sub["ANTENNA"].getcol("NAME")
    np.testing.assert_array_equal(ours.antenna_positions, sub["ANTENNA"].getcol("POSITION"))
    np.testing.assert_array_equal(ours.antenna_diameters, sub["ANTENNA"].getcol("DISH_DIAMETER"))
    assert ours.field_names == sub["FIELD"].getcol("NAME")
    kinds = np.unique(main.getcol("DATA_DESC_ID"))
    assert len(ours.parts) == len(kinds)
    for kind, part in zip(kinds, ours.parts):
        rows = taql(f"select from {path} where DATA_DESC_ID == {kind}")
        window = sub["DATA_DESCRIPTION"].getcell("SPECTRAL_WINDOW_ID", kind)
        setup = sub["DATA_DESCRIPTION"].getcell("POLARIZATION_ID", kind)
        np.testing.assert_array_equal(part.frequencies, sub["SPECTRAL_WINDOW"].getcell("CHAN_FREQ", window))
        # Nearly every file has a list of the codes for the frames.
        about = sub["SPECTRAL_WINDOW"].getcolkeywords("CHAN_FREQ")["MEASINFO"]
        frames = dict(zip(about.get("TabRefCodes", []), about.get("TabRefTypes", [])))
        code = sub["SPECTRAL_WINDOW"].getcell("MEAS_FREQ_REF", window)
        assert part.frequency_frame == frames.get(code, part.frequency_frame)
        assert part.polarizations == [NAMES[code] for code in sub["POLARIZATION"].getcell("CORR_TYPE", setup)]
        assert_same_part(part, rows)


def assert_same_part(part, rows):
    names = rows.colnames()
    expected = {
        "flags": rows.getcol("FLAG") | rows.getcol("FLAG_ROW")[:, None, None],
        "uvw": rows.getcol("UVW"),
        "time": rows.getcol("TIME"),
        "integration_time": rows.getcol("EXPOSURE"),
        "antenna1": rows.getcol("ANTENNA1"),
        "antenna2": rows.getcol("ANTENNA2"),
        "field": rows.getcol("FIELD_ID"),
        "scan": rows.getcol("SCAN_NUMBER"),
    }
    if "WEIGHT_SPECTRUM" in names and rows.iscelldefined("WEIGHT_SPECTRUM", 0):
        expected["weights"] = rows.getcol("WEIGHT_SPECTRUM")
    elif rows.iscelldefined("WEIGHT", 0):
        expected["weights"] = np.broadcast_to(rows.getcol("WEIGHT")[:, None], expected["flags"].shape)
    assert set(part.quantities) == {"vis", "direction", *expected}
    for name in part.data:
        expected["vis"] = rows.getcol(name)
        found = part.read(quantities=list(expected), data=name)
        assert set(found) == set(expected)
        for quantity, value in found.items():
            assert value.dtype == expected[quantity].dtype
            np.testing.assert_array_equal(value, expected[quantity], err_msg=quantity)
    found = part.read(slice(5, 40, 3), slice(1, None, 2), slice(None, None, 3))
    for quantity, value in found.items():
        section = (slice(5, 40, 3), slice(1, None, 2), slice(None, None, 3)) if quantity != "uvw" else slice(5, 40, 3)
        np.testing.assert_array_equal(
            value, expected[quantity][section] if quantity != "vis" else rows.getcol(part.data[0])[section]
        )


@pytest.mark.parametrize("observation", ["SNR_G55_10s.split.ms"], indirect=True)
def test_choices(observation):
    """Everything that `read` can be asked for."""
    part = tv.open(observation).parts[1]
    whole = part.read(quantities=part.quantities)
    assert len(part) == len(whole["vis"]) and part.shape == whole["vis"].shape
    assert all(isinstance(value, torch.Tensor) for value in whole.values())
    # Names of polarizations are as good as their places.
    assert part.polarizations == ["RR", "RL", "LR", "LL"]
    assert torch.equal(part.read(3, polarizations="LL")["vis"], whole["vis"][3, :, 3])
    assert torch.equal(part[2:9, 1:3, ["RR", "LL"]]["vis"], whole["vis"][2:9, 1:3, ::3])
    assert torch.equal(part[2:9, 1:3, ["LR"]]["weights"], whole["weights"][2:9, 1:3, 2:3])
    # Tensors of booleans choose rows, for example those between two antennas.
    wanted = (whole["antenna1"] == 2) & (whole["antenna2"] == 7)
    assert torch.equal(part[wanted]["uvw"], whole["uvw"][wanted]) and wanted.any()
    # Another type, and memory of the caller.
    out = {"uvw": torch.empty(100, 3), "vis": torch.empty(100, 5, 4, dtype=torch.complex64)}
    found = part.read(slice(100), out=out)
    assert found["uvw"] is out["uvw"] and torch.equal(out["uvw"], whole["uvw"][:100].float())
    assert torch.equal(out["vis"], whole["vis"][:100])
    found = part.read(slice(100), dtypes={"vis": torch.complex128, "antenna1": "int64"}, quantities=["vis", "antenna1"])
    assert torch.equal(found["vis"], whole["vis"][:100].to(torch.complex128))
    assert torch.equal(found["antenna1"], whole["antenna1"][:100].long())
    # PyTorch can keep signs in a flag instead of in memory. Rows are counted with it, and nobody writes behind it.
    rows = torch._neg_view(torch.tensor([-3, -50, -4]))
    assert torch.equal(part.read(rows)["vis"], whole["vis"][[3, 50, 4]])
    for hidden in [out["vis"].conj(), torch._neg_view(out["vis"])]:
        before = out["vis"].clone()
        with pytest.raises((ValueError, BufferError), match="read-only|written"):
            part.read(slice(200, 300), out={"vis": hidden}, quantities=["vis"])
        assert torch.equal(out["vis"], before)
    # Processes that load data get a copy.
    copy = pickle.loads(pickle.dumps(part))
    assert torch.equal(copy[:50]["vis"], whole["vis"][:50])


@pytest.mark.parametrize("observation", ["SNR_G55_10s.split.ms"], indirect=True)
def test_refusals(observation):
    part = tv.open(observation).parts[0]
    for wrong in [
        dict(polarizations="XX"),
        dict(polarizations=["RR", "RL", "LL"]),
        dict(quantities=["visibility"]),
        dict(data="CORRECTED_DATA"),
        dict(out={"vis": torch.empty(3, 5, 4)}),
    ]:
        with pytest.raises(ValueError):
            part.read(**wrong)
    with pytest.raises(IndexError):
        part.read(channels=5)
    with pytest.raises(NotImplementedError, match="no Measurement Set"):
        tv.open(observation / "ANTENNA")
    with pytest.raises(FileNotFoundError):
        tv.open(observation / "nothing")


@pytest.mark.parametrize("observation", ["SNR_G55_10s.split.ms"], indirect=True)
@pytest.mark.parametrize("device", ["cpu", "meta", "cuda"])
def test_devices(observation, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("there is no GPU")
    part, column = tv.open(observation).parts[0], tv.Table(observation)["DATA"]
    found, expected = part.read(device=torch.device(device)), part.read()
    found["column"], expected["column"] = column.read(device=device), column.read()
    for name, values in expected.items():
        assert (found[name].device.type, found[name].dtype, found[name].shape) == (device, values.dtype, values.shape)
        assert device == "meta" or torch.equal(found[name].cpu(), values)
    for read in (part.read, column.read):
        with pytest.raises(RuntimeError, match="device"):
            read(device="a computer")
        with pytest.raises(TypeError, match="device"):
            read(device=device, library="numpy")


@pytest.mark.parametrize("observation", ["SNR_G55_10s.split.ms"], indirect=True)
def test_jax(observation):
    """JAX makes 32 bits of 64 without a word, which would move the antennas."""
    jax = pytest.importorskip("jax")
    part = tv.open(observation, library="jax").parts[0]
    expected = tv.open(observation, library="numpy").parts[0][:10]
    with pytest.raises(TypeError, match="uint32|32"):
        part[:10]
    found = part.read(slice(10), dtypes={"uvw": "float32"})
    assert isinstance(found["vis"], jax.Array)
    np.testing.assert_array_equal(found["vis"], expected["vis"])
    np.testing.assert_array_equal(found["uvw"], expected["uvw"].astype("f4"))
    with jax.enable_x64(True):
        np.testing.assert_array_equal(part[:10]["uvw"], expected["uvw"])
        # A device by its name, itself, or many of them that share the rows.
        devices = jax.devices("cpu")
        mesh = jax.sharding.Mesh(devices, ["rows"])
        spread = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("rows"))
        for device in ["cpu", devices[-1], spread]:
            there = part.read(slice(8), device=device)
            np.testing.assert_array_equal(there["vis"], expected["vis"][:8])
            wanted = {devices[0]} if device == "cpu" else getattr(device, "device_set", {device})
            assert there["vis"].devices() == wanted
        with pytest.raises((RuntimeError, ValueError)):
            part.read(device="a computer")


@pytest.mark.parametrize("observation", ["SNR_G55_10s.split.ms"], indirect=True)
def test_a_selection_is_a_measurement_set(observation, tmp_path):
    """casacore writes only the numbers of the rows then, and the subtables are those of the whole."""
    taql(
        f"select from {observation} where ANTENNA1 == 2 or SCAN_NUMBER > 60 orderby ANTENNA2 giving {tmp_path}/some.ms"
    )
    assert not (tmp_path / "some.ms" / "ANTENNA").exists()
    ours, theirs = tv.open(tmp_path / "some.ms", library="numpy"), open_table(str(tmp_path / "some.ms"), ack=False)
    whole = tv.open(observation, library="numpy")
    assert ours.antenna_names == whole.antenna_names and ours.field_names == whole.field_names
    kinds = np.unique(theirs.getcol("DATA_DESC_ID"))
    assert 0 < theirs.nrows() < sum(map(len, whole.parts)) and len(ours.parts) == len(kinds)
    for kind, part in zip(kinds, ours.parts):
        assert_same_part(part, taql(f"select from {tmp_path}/some.ms where DATA_DESC_ID == {kind}"))


@pytest.mark.parametrize("observation", ["SNR_G55_10s.split.ms"], indirect=True)
def test_several_sets_in_a_row(observation, tmp_path):
    """CASA calls this a Multi-MS. Its subtables are those of the first set, except for some that go on in the others."""
    for name, scans in [("a.ms", "SCAN_NUMBER < 40"), ("b.ms", "SCAN_NUMBER >= 40")]:
        taql(f"select from {observation} where {scans} giving {tmp_path}/{name} as plain")
    both = [str(tmp_path / name) for name in ("a.ms", "b.ms")]
    with open_table(both, ack=False, concatsubtables=["HISTORY"]) as theirs:
        theirs.rename(str(tmp_path / "all.ms"))
        history = theirs.getkeyword("HISTORY")
    table = tv.Table(tmp_path / "all.ms")
    texts = [tv.Table(f"{path}/HISTORY")["MESSAGE"].read() for path in both]
    assert table.subtable("HISTORY")["MESSAGE"].read() == texts[0] + texts[1], history
    ours, whole = tv.open(tmp_path / "all.ms", library="numpy"), tv.open(observation, library="numpy")
    assert ours.antenna_names == whole.antenna_names and len(ours.parts) == len(whole.parts)
    for one, other in zip(ours.parts, whole.parts):
        found, expected = one.read(quantities=one.quantities), other.read(quantities=other.quantities)
        for quantity, values in expected.items():
            np.testing.assert_array_equal(found[quantity], values, err_msg=quantity)
        rows = np.random.default_rng(1).permutation(len(one))[:300]
        np.testing.assert_array_equal(one[rows]["vis"], expected["vis"][rows])


@pytest.mark.parametrize("observation", ["SNR_G55_10s.split.ms"], indirect=True)
def test_what_an_observation_says_about_itself(observation):
    ours = tv.open(observation, library="numpy")
    assert repr(ours) == f"Observation({observation}, Measurement Set v2, EVLA, {len(ours.parts)} parts)"
    part = ours.parts[0]
    frequencies = f"{part.frequencies[0] / 1e6:.6f} to {part.frequencies[-1] / 1e6:.6f}"
    assert repr(part) == f"Part({len(part)} rows, {part.shape[1]} channels from {frequencies} MHz, RR RL LR LL)"
    assert part
    for library in (None, "torch", "jax", "numpy"):
        ours = tv.open(observation, library)
        copy = pickle.loads(pickle.dumps(ours))
        one, other = (each.parts[0].read(slice(1), quantities=["vis"])["vis"] for each in (ours, copy))
        assert repr(copy) == repr(ours) and type(one) is type(other)


def make(path, rows=60, channels=8, codes=(9, 12), endian="little", **others):
    """A small set of one spectral window, with random numbers. `others` are values for columns, by their names."""
    random = np.random.default_rng(5)
    cell = (channels, len(codes))
    tiles = {"dataManagerType": "TiledColumnStMan", "dataManagerGroup": "data", "option": 5, "shape": list(cell)}
    data = makearrcoldesc("DATA", 0j, valuetype="complex", shape=list(cell), ndim=2)
    data["desc"].update(tiles)
    values = {
        "DATA": random.normal(size=(rows, *cell, 2)).astype("f4").view("c8")[..., 0],
        "FLAG": random.random((rows, *cell)) < 0.2,
        "FLAG_ROW": random.random(rows) < 0.1,
        "WEIGHT": random.random((rows, len(codes))).astype("f4"),
        "UVW": random.normal(size=(rows, 3)) * 100,
        "TIME": 5e9 + np.arange(rows) // 3,
        "ANTENNA1": np.arange(rows) % 3 // 2,
        "ANTENNA2": 1 + (np.arange(rows) % 3 + 1) // 2,
        "FIELD_ID": np.arange(rows) % 2,
    }
    rows_of = {
        "ANTENNA": {"NAME": ["A", "B", "C"], "POSITION": random.normal(size=(3, 3)), "DISH_DIAMETER": [13.5] * 3},
        "DATA_DESCRIPTION": {"SPECTRAL_WINDOW_ID": [0], "POLARIZATION_ID": [0]},
        "FIELD": {"NAME": ["one", "two"], "PHASE_DIR": np.array([[[0.1, 0.2]], [[0.3, 0.4]]]), "TIME": [5e9, 5e9]},
        "OBSERVATION": {"TELESCOPE_NAME": ["TEST"]},
        "POLARIZATION": {"CORR_TYPE": np.array([codes], "i4")},
        "SPECTRAL_WINDOW": {
            "CHAN_FREQ": 1e9 + 1e6 * np.arange(channels)[None],
            "CHAN_WIDTH": np.full((1, channels), 1e6),
        },
    }
    with default_ms(str(path), maketabdesc([data])) as table:
        table.addrows(rows)
        for name, value in (values | {name: value for name, value in others.items() if name in values}).items():
            table.putcol(name, value)
    for name, columns in rows_of.items():
        with open_table(f"{path}/{name}", readonly=False, ack=False) as table:
            table.addrows(len(next(iter(columns.values()))))
            for column, value in columns.items():
                table.putcol(column, others.get(f"{name}/{column}", value))
    if endian == "big":
        with open_table(str(path), ack=False) as table:
            table.copy(f"{path}.big", deep=True, endian="big").close()
        shutil.rmtree(path)
        shutil.move(f"{path}.big", path)
    return values


@pytest.mark.parametrize("endian", ["little", "big"])
def test_large_results_in_memory_of_the_caller(tmp_path, endian):
    """These go past the caches of the processor, also when one weight becomes those of all channels."""
    values = make(tmp_path / "a.ms", rows=800, channels=4000, endian=endian)
    part = tv.open(tmp_path / "a.ms").parts[0]
    out = {"vis": torch.ones(part.shape, dtype=torch.complex64), "weights": torch.ones(part.shape)}
    out["flags"] = torch.ones(part.shape, dtype=torch.bool)
    for threads in (1, 4):
        part.read(out=out, threads=threads)
        assert torch.equal(out["vis"], torch.from_numpy(values["DATA"]))
        weights = torch.from_numpy(values["WEIGHT"])
        assert torch.equal(out["weights"], weights[:, None].expand(part.shape))
        assert torch.equal(out["flags"], torch.from_numpy(values["FLAG"] | values["FLAG_ROW"][:, None, None]))
        for value in out.values():
            value.zero_()


def test_a_set_that_was_made_here(tmp_path):
    values = make(tmp_path / "a.ms", codes=(1, 99))
    ours = tv.open(tmp_path / "a.ms", library="numpy")
    assert (ours.telescope, ours.antenna_names, ours.field_names) == ("TEST", ["A", "B", "C"], ["one", "two"])
    assert ours.field_frames == ["J2000", "J2000"] and ours.parts[0].polarizations == ["I", "code 99"]
    np.testing.assert_array_equal(ours.field_directions, [[0.1, 0.2], [0.3, 0.4]])
    found = ours.parts[0].read(quantities=["vis", "field", "antenna1"])
    np.testing.assert_array_equal(found["vis"], values["DATA"])
    np.testing.assert_array_equal(found["field"], values["FIELD_ID"])


def test_names_of_polarizations(tmp_path):
    make(tmp_path / "a.ms", codes=range(1, 34))
    names = "I Q U V RR RL LR LL XX XY YX YY RX RY LX LY XR XL YR YL PP PQ QP QQ RCircular LCircular Linear"
    names += " Ptotal Plinear PFtotal PFlinear Pangle"
    ours = tv.open(tmp_path / "a.ms").parts[0]
    assert ours.polarizations == [*names.split(), "code 33"]
    assert ours[:5, 2, ["RX", "RY"]]["vis"].shape == (5, 2)


def of_column(path, name, change):
    """Change the keywords of a column, as in `FIELD/PHASE_DIR`."""
    table, _, column = f"/{name}".rpartition("/")
    with open_table(f"{path}{table}", readonly=False, ack=False) as table:
        keywords = table.getcolkeywords(column)
        change(keywords)
        table.putcolkeywords(column, keywords)


@pytest.mark.parametrize(
    ("column", "unit"),
    [
        ("UVW", "km"),
        ("TIME", "d"),
        ("EXPOSURE", "ms"),
        ("SPECTRAL_WINDOW/CHAN_FREQ", "GHz"),
        ("SPECTRAL_WINDOW/CHAN_WIDTH", "kHz"),
        ("ANTENNA/DISH_DIAMETER", "cm"),
        ("ANTENNA/POSITION", "km"),
        ("FIELD/PHASE_DIR", "deg"),
    ],
)
def test_other_units(tmp_path, column, unit):
    """These numbers would be wrong without a word."""
    make(tmp_path / "a.ms")
    of_column(tmp_path / "a.ms", column, lambda keywords: keywords.update(QuantumUnits=[unit]))
    with pytest.raises(NotImplementedError, match=f"{column.split('/')[-1]}: the unit is .*{unit}"):
        assert tv.open(tmp_path / "a.ms").field_directions is None


def test_frames_of_fields(tmp_path):
    """The column can have one frame for all, or say which other column has them, as names or as numbers."""
    path = tmp_path / "a.ms"
    make(path)
    with open_table(f"{path}/FIELD", readonly=False, ack=False) as table:
        table.addcols(maketabdesc([makescacoldesc("NAMES", ""), makescacoldesc("CODES", 0)]))
        table.putcol("NAMES", ["B1950", "ICRS"])
        table.putcol("CODES", np.array([21, 7], "i4"))
    codes = {"TabRefTypes": ["J2000", "ICRS", "AZEL"], "TabRefCodes": np.array([0, 21, 7], "u4")}
    for about, frames in [
        ({"Ref": "ICRS"}, ["ICRS", "ICRS"]),
        ({"VarRefCol": "NAMES"}, ["B1950", "ICRS"]),
        ({"VarRefCol": "CODES", **codes}, ["ICRS", "AZEL"]),
        ({"VarRefCol": "CODES"}, ["", ""]),
        ({}, ["", ""]),
    ]:
        of_column(
            path,
            "FIELD/PHASE_DIR",
            lambda keywords, about=about: keywords.update(MEASINFO={"type": "direction", **about}),
        )
        assert tv.open(path).field_frames == frames


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"DATA_DESCRIPTION/SPECTRAL_WINDOW_ID": [3]}, "there is no row 3"),
        ({"DATA_DESCRIPTION/POLARIZATION_ID": [-1]}, "POLARIZATION_ID is -1 in row 0"),
        ({"OTHER": 7}, "row 5 has the data description 7, which is not there"),
        ({"ORDER": 2}, "field 0 has 2 angles for its direction"),
    ],
)
def test_contradictions(tmp_path, change, message):
    make(tmp_path / "a.ms", **change)
    if "OTHER" in change:
        with open_table(str(tmp_path / "a.ms"), readonly=False, ack=False) as table:
            table.putcell("DATA_DESC_ID", 5, 7)
    if "ORDER" in change:
        with open_table(f"{tmp_path}/a.ms/FIELD", readonly=False, ack=False) as table:
            table.putcol("NUM_POLY", np.array([2, 0], "i4"))
    with pytest.raises((OSError, ValueError), match=message):
        assert tv.open(tmp_path / "a.ms").field_names is None


def test_a_cell_that_nobody_has_written(tmp_path):
    make(tmp_path / "a.ms")
    with open_table(str(tmp_path / "a.ms"), readonly=False, ack=False) as table:
        table.addrows(2)
    part = tv.open(tmp_path / "a.ms").parts[0]
    assert part[:60]["flags"].shape == (60, 8, 2)
    with pytest.raises(OSError, match=r"column FLAG: (nobody has written the cell in row 61|row 61 has no value)"):
        part[61:]
