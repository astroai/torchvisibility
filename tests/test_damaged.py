"""Copies of real observations with a few wrong bytes, and with an end that is missing.

This is a small part of what `cargo run --release --example damage` does for as long as one likes.
"""

import pathlib
import random
import resource
import shutil
import subprocess
import sys
import threading
import time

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


@pytest.mark.parametrize("copy", ["table"], indirect=True)
def test_a_lock_that_is_cut_off_is_an_error(copy):
    """It has the number of rows. `table.dat` has one as well, which can be too old, and says 0 here."""
    file = copy / "table.lock"
    for size in [file.stat().st_size - 1, 270, 262, 100]:
        with open(file, "r+b") as opened:
            opened.truncate(size)
        with pytest.raises(OSError, match=r"table\.lock is cut off"):
            tv.open(copy)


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


def test_a_file_that_is_cut_off_and_written_again_never_gives_zeros(copy):
    """The system can bring zeros for the end of a file that is cut off during a read, and the size tells nothing later."""
    parts = tv.open(copy, library=None).parts

    def answers():
        return [{name: bytes(memoryview(value)) for name, value in part.read(threads=1).items()} for part in parts]

    right, file = answers(), max(files(copy), key=lambda file: file.stat().st_size)
    content, end = file.read_bytes(), time.monotonic() + 1.5

    def change():
        chance = random.Random(1)
        with open(file, "r+b", buffering=0) as opened:
            while time.monotonic() < end:
                place = chance.randrange(len(content))
                opened.truncate(place)
                opened.seek(place)
                opened.write(content[place:])
                # Some reads need more time than others until they are at work.
                time.sleep(chance.choice([0.00003, 0.0003, 0.03]))

    other = threading.Thread(target=change)
    other.start()
    wrong = 0
    while other.is_alive():
        try:
            wrong += answers() != right
        except OSError:
            pass
    assert (wrong, answers() == right) == (0, True)


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    for seed in range(COPIES):
        print("seed", seed, flush=True)
        damage(pathlib.Path(sys.argv[1]), seed)
