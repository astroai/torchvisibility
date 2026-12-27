"""Copies of real observations with a few wrong bytes, and with an end that is missing.

This is a small part of what `cargo run --release --example damage` does for as long as one likes.
"""

import pathlib
import random
import resource
import shutil
import subprocess
import sys

import pytest
import torchvisibility as tv
from conftest import DATA

RASG = DATA / "rasg" / "visibility_data"
OBSERVATIONS = {
    "table": DATA / "small_meerkat.ms",
    "zarr": DATA / "ms4" / "small_meerkat.ps.zarr",
    "uvfits": RASG / "VLA" / "day2_TDEM0003_10s_norx_1src_1spw.uvfits",
    "uvh5": RASG / "HERA" / "zen.2458098.45361.HH_downselected.uvh5",
}
COPIES = 150
# What an error of this library looks like in Python. Anything else, such as a panic of Rust, ends the test.
ERRORS = (OSError, ValueError, NotImplementedError, MemoryError)


@pytest.fixture(params=OBSERVATIONS)
def copy(request, tmp_path):
    path = OBSERVATIONS[request.param]
    if not path.exists():
        pytest.skip(f"{path} is not here")
    target = tmp_path / path.name
    shutil.copytree(path, target) if path.is_dir() else shutil.copy(path, target)
    return target


def files(path):
    return sorted(file for file in path.rglob("*") if file.is_file()) if path.is_dir() else [path]


def read_everything(path):
    for part in tv.open(path, library=None).parts:
        part.read(threads=1)


def damage(path, seed):
    """Read `path` with some wrong bytes. Most of them are at the start of a file, where its structure is."""
    chance = random.Random(seed)
    file = chance.choice(files(path))
    right = file.read_bytes()
    if not right:
        return
    wrong = bytearray(right)
    for _ in range(chance.choice([1, 1, 2, 8])):
        end = len(wrong) if chance.random() < 0.3 else min(len(wrong), 4096)
        wrong[chance.randrange(end)] = chance.choice([0, 1, 127, 128, 255, chance.randrange(256)])
    file.write_bytes(wrong)
    try:
        read_everything(path)
    except ERRORS:
        pass
    finally:
        file.write_bytes(right)


def test_wrong_bytes_give_an_error_or_other_numbers(copy):
    # A crash would take pytest with it, so another process does this, with 4 GB of memory.
    done = subprocess.run([sys.executable, __file__, copy], capture_output=True, text=True, timeout=100)
    assert done.returncode == 0, f"after {done.stdout.splitlines()[-1:]}: {done.stderr[-2000:]}"


def test_a_missing_end_is_an_error(copy):
    file = max(files(copy), key=lambda file: file.stat().st_size)
    read_everything(copy)
    with open(file, "r+b") as opened:
        opened.truncate(file.stat().st_size * 2 // 3)
    with pytest.raises(OSError, match=r"\w"):
        read_everything(copy)


@pytest.mark.parametrize("question", [{}, {"channels": slice(3, 7), "quantities": ["vis"]}])
@pytest.mark.parametrize("copy", ["table"], indirect=True)
def test_an_end_that_goes_missing_later_is_an_error(copy, question):
    """The system can still show the rows and channels of an open file that another program has cut off."""
    part = tv.open(copy, library=None).parts[0]
    part.read(threads=1, **question)
    for file in copy.glob("*TSM*"):
        with open(file, "r+b") as opened:
            opened.truncate(file.stat().st_size * 2 // 3)
    with pytest.raises(OSError, match=r"\w"):
        part.read(threads=1, **question)


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    for seed in range(COPIES):
        print("seed", seed, flush=True)
        damage(pathlib.Path(sys.argv[1]), seed)
