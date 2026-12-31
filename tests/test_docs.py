"""The code in the README and in the guides runs, and gives what they say.

Blocks that begin with ```python run one after the other. Those with ```py need a GPU or a server that is not here.
"""

import pathlib
import re

import numpy as np
import pytest
import torch
import torchvisibility as tv
from conftest import DATA
from test_far import server  # noqa: F401
from test_ms2 import make
from uvdata_compare import read

FOLDER = pathlib.Path(__file__).parent.parent
DOCUMENTS = [
    "README.md",
    *(f"docs/{name}.md" for name in ("coming-from", "training", "servers", "functional", "storage", "writing")),
]
# What stands for the observations in the documents.
OBSERVATIONS = {
    "observation.ms": "global_vlbi_gg084b_reduced.ms",
    "observation.ps.zarr": "Antennae_North.cal.lsrk.split.ps.zarr",
}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    for name, real in OBSERVATIONS.items():
        if not (DATA / real).exists():
            pytest.skip(f"{DATA / real} is not here")
        (tmp_path / name).symlink_to(DATA / real)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def a_set_with_everything(path):
    """None of the public ones has all that the README speaks of."""
    from casacore.tables import makearrcoldesc, maketabdesc, table

    values = make(path, rows=1200, channels=20)
    with table(str(path), readonly=False, ack=False) as t:
        t.addcols(maketabdesc([makearrcoldesc("CORRECTED_DATA", 0j, valuetype="complex", ndim=2)]))
        t.putcol("CORRECTED_DATA", 2 * values["DATA"])
        t.putcol("SIGMA", values["WEIGHT"])


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("document", DOCUMENTS)
def test_the_code_runs(document, folder, server):  # noqa: F811
    text = (FOLDER / document).read_text()
    if document == "README.md":
        (folder / "observation.ms").unlink()
        a_set_with_everything(folder / "observation.ms")
    if document == "docs/coming-from.md":
        data = read(DATA / "Antennae_North.cal.lsrk.split.ms", data_column="DATA")
        data.write_uvh5(folder / "observation.uvh5", run_check=False)
    server.folder = folder
    names, count = {"address": str(server / "observation.ps.zarr"), "__name__": "a document"}, 0
    for block in re.finditer(r"^```python\n(.*?)^```", text, re.DOTALL | re.MULTILINE):
        line = text[: block.start()].count("\n") + 1
        names.pop("new", None)
        # An error then has the line of the document.
        exec(compile("\n" * line + block[1].replace("cuda", "cpu"), document, "exec"), names)
        if "new" in names:
            old, new = np.asarray(names["old"]), torch.resolve_conj(names["new"]).numpy()
            assert old.size > 0, line
            np.testing.assert_array_equal(old, new, err_msg=f"line {line}")
            count += 1
    assert count == {"docs/coming-from.md": 7}.get(document, 0)


def test_links():
    """Files that a document names are there."""
    for path in [FOLDER / "README.md", *(FOLDER / "docs").glob("*.md")]:
        for link in re.findall(r"\]\(([^)#]+)[^)]*\)", path.read_text()):
            assert link.startswith("https://") or (path.parent / link).exists(), f"{link} in {path.name}"


def rows_of_table(library):
    """The code in both cells of each line, from the table below the heading for a library."""
    text = (FOLDER / "docs/coming-from.md").read_text().split(f"## {library}")[1].split("\n## ")[0]
    lines = [line.split(" | ") for line in text.splitlines() if line.startswith("| `")]
    return [[re.findall(r"`([^`]*)`", cell) for cell in line] for line in lines]


def test_the_table_for_casacore(folder):
    """Both sides of each line are the same."""
    from casacore.tables import table

    with table(str(folder / "observation.ms"), ack=False) as theirs:
        ours, count = tv.Table(folder / "observation.ms"), 0
        array = np.empty(theirs.getcol("DATA").shape, "c8")
        for (old, *_), (new, *_) in rows_of_table("casacore"):
            if not old.startswith("t.get") or "getkeywords" in old or "getvarcol" in old:
                continue
            old = eval(old, {"t": theirs, "array": array})
            new = eval(new, {"t": ours, "array": torch.empty(array.shape, dtype=torch.complex64)})
            np.testing.assert_array_equal(array if old is None else old, new)
            count += 1
    assert count == 4


@pytest.mark.filterwarnings("ignore")
def test_the_table_for_pyuvdata(folder):
    uv = read(DATA / "Antennae_North.cal.lsrk.split.ms", data_column="DATA")
    uv.write_uvh5(folder / "observation.uvh5", run_check=False)
    observation = tv.open("observation.uvh5")
    names, count = {"uv": uv, "observation": observation, "part": observation.parts[0]}, 0
    for olds, news in rows_of_table("pyuvdata"):
        for old, new in zip(olds, news):
            if old.endswith("_array") and not old.endswith(("ant_1_array", "polarization_array")):
                np.testing.assert_allclose(eval(new, names), eval(old, names), rtol=1e-12, err_msg=old)
                count += 1
    assert count == 5


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("observation", ["twhya_selfcal_lsrk_5chans.ps.zarr"], indirect=True)
def test_the_table_for_xradio(observation):
    open_processing_set = pytest.importorskip("xradio.measurement_set").open_processing_set
    xdt, part = open_processing_set(str(observation)), tv.open(observation).parts[0]
    lines = {old: new for (old, *_), (new, *_) in rows_of_table("XRADIO")}
    for old, name in {
        'xdt["name"].ds.VISIBILITY': None,
        'xdt["name"].xr_ms.sel(data_group_name="model")': "VISIBILITY_MODEL",
    }.items():
        found, right = (
            eval(lines[old], {"part": part}),
            eval(old.replace('"name"', "name"), {"xdt": xdt, "name": part.path.name}),
        )
        found, right = (found["vis"], right.ds[name]) if name else (found, right)
        np.testing.assert_array_equal(right.values.reshape(found.shape), found)
    attributes = eval(lines["ds.attrs"], {"tv": tv, "part": part})
    assert attributes["type"] == xdt[part.path.name].ds.attrs["type"]
