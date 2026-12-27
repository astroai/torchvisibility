"""Version 2 of the Measurement Set has to give what python-casacore finds in its tables."""

import pickle

import numpy as np
import pytest
import torch
import torchvisibility as tv
from casacore.tables import table as open_table
from casacore.tables import taql
from conftest import corpus

NAMES = "? I Q U V RR RL LR LL XX XY YX YY".split()


def sets_in(folder):
    """The Measurement Sets in a folder."""
    tables = [file.parent for file in folder.rglob("table.dat")]
    return sorted(path for path in tables if "UVW" in tv.Table(path))


@pytest.mark.parametrize("observation", [name for name in corpus() if ".ms" in name] + ["rasg"], indirect=True)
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
    for wrong in [dict(device="a computer"), dict(device=device, library="jax")]:
        for read in (part.read, column.read):
            with pytest.raises((RuntimeError, TypeError), match="device"):
                read(**wrong)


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
