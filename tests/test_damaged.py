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

import numpy as np
import pytest
import torchvisibility as tv
import zarr
import zarr.codecs
from conftest import DATA
from test_dysco import compress
from variants_ms4 import ENCODINGS, write

RASG = DATA / "rasg" / "visibility_data"
OBSERVATIONS = {
    "table": DATA / "small_meerkat.ms",
    "zarr": DATA / "ms4" / "small_meerkat.ps.zarr",
    "uvfits": RASG / "VLA" / "day2_TDEM0003_10s_norx_1src_1spw.uvfits",
    "uvh5": RASG / "HERA" / "zen.2458098.45361.HH_downselected.uvh5",
}
# These are written again in a way that the standard allows and XRADIO never uses by itself.
OBSERVATIONS |= {name: OBSERVATIONS["zarr"] for name in ("shards of another order", "checksums")}
OBSERVATIONS |= {"dysco": OBSERVATIONS["table"]}
# So many, or as many as there is time for. On the shared disk of a cluster, each read waits.
COPIES, SECONDS = 150, 30
# What an error of this library looks like in Python. Anything else, such as a panic of Rust, ends the test.
ERRORS = (OSError, ValueError, NotImplementedError, MemoryError)
# Other systems than Linux do not tell of a write while it goes on. The README says so.
only_linux = pytest.mark.skipif(sys.platform != "linux", reason="only Linux tells of a write that goes on")


@pytest.fixture(params=OBSERVATIONS)
def copy(request, tmp_path):
    path = OBSERVATIONS[request.param]
    if not path.exists():
        pytest.skip(f"{path} is not here")
    target = tmp_path / path.name
    if request.param in ENCODINGS:
        write(path, request.param, target)
    elif request.param == "dysco":
        compress(path, target)
    else:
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
    done = subprocess.run([sys.executable, __file__, copy], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, f"after {done.stdout.splitlines()[-1:]}: {done.stderr[-2000:]}"


def test_a_missing_end_is_an_error(copy):
    dysco = copy / "table.f9"  # smaller than others with tiles that nobody has filled
    file = dysco if dysco.exists() else max(files(copy), key=lambda file: file.stat().st_size)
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


@only_linux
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


@only_linux
def test_opening_while_files_are_cut_off(copy):
    """Files of any kind, not only those with visibilities. Each answer is right, or an error."""

    def answer():
        observation = tv.open(copy, library="numpy")
        lists = [observation.antenna_names, observation.field_names, observation.antenna_positions.tolist()]
        return lists + [(part.shape, part.frequencies.tolist(), part.polarizations) for part in observation.parts]

    right, end = answer(), time.monotonic() + 2
    contents = {file: file.read_bytes() for file in files(copy) if 0 < file.stat().st_size < 1 << 26}

    def change():
        chance = random.Random(1)
        while time.monotonic() < end:
            file = chance.choice(list(contents))
            content = contents[file]
            with open(file, "r+b", buffering=0) as opened:
                for _ in range(20):
                    place = chance.choice(
                        [0, chance.randrange(min(len(content), 4096)), chance.randrange(len(content))]
                    )
                    opened.truncate(place)
                    opened.seek(place)
                    time.sleep(chance.choice([0, 0.0003]))
                    opened.write(content[place:])
                    time.sleep(chance.choice([0, 0.00003, 0.001]))

    other = threading.Thread(target=change)
    other.start()
    while other.is_alive():
        try:
            found = answer()
        except (OSError, NotImplementedError):
            continue
        assert found == right
    assert answer() == right


@only_linux
@pytest.mark.parametrize("copy", ["uvfits"], indirect=True)
def test_a_write_in_the_middle_of_a_read(copy):
    """Several threads read this file, and each part of it is right on its own. All of them have to be of one version."""
    part = tv.open(copy, library="numpy").parts[0]
    one = copy.read_bytes()
    # What is behind the headers and the parameters of the first groups are numbers in any case.
    start = len(one) // 10
    other = one[:start] + bytes(byte ^ 1 for byte in one[start:])
    chance, right = random.Random(1), []
    with open(copy, "r+b", buffering=0) as opened:

        def write(content, delay=0.0):
            time.sleep(delay)
            opened.seek(start)
            opened.write(content[start:])

        for content in (other, one):
            write(content)
            right.append(part.read()["vis"].tobytes())
        begin = time.perf_counter()
        part.read()
        took = time.perf_counter() - begin
        for i in range(100):
            thread = threading.Thread(target=write, args=([other, one][i % 2], chance.uniform(0, took)))
            thread.start()
            found = part.read()["vis"].tobytes()
            thread.join()
            is_right = found in right
            assert is_right, f"after {i} reads"


@pytest.mark.parametrize("copy", ["uvfits"], indirect=True)
def test_another_header_is_an_error(copy):
    """The new numbers would be read as if they had the old shape."""
    part, content = tv.open(copy, library=None).parts[0], copy.read_bytes()
    part.read()
    copy.write_bytes(content.replace(b"CRVAL4  =", b"CRVAL9  =", 1))
    with pytest.raises(OSError, match="Open it again"):
        part.read()
    copy.write_bytes(content)
    right = part.read()["vis"]
    # Older versions of Linux give the same time to all writes within some milliseconds.
    for i in range(20):
        new = copy.with_name(f"new{i}")
        new.write_bytes(content)
        part_of_new = tv.open(new, library=None).parts[0]
        part_of_new.read(slice(1))
        with open(new, "r+b") as opened:
            opened.seek(content.index(b"CRVAL4  ="))
            opened.write(b"CRVAL9")
        with pytest.raises(OSError, match="Open it again"):
            part_of_new.read(slice(1))
        new.unlink()
    # Whoever has the file open can still read it when it has no name any more.
    copy.unlink()
    assert bytes(memoryview(part.read()["vis"])) == bytes(memoryview(right))


@pytest.mark.parametrize("copy", ["table"], indirect=True)
def test_a_table_that_was_replaced_is_an_error(copy):
    """Its files are opened when somebody needs them, and then they can be those of another table."""
    part = tv.open(copy, library=None).parts[0]
    part.read(quantities=["vis"])
    copy.rename(copy.with_name("older"))
    shutil.copytree(OBSERVATIONS["table"], copy)
    # These files are still open.
    part.read(quantities=["vis"])
    with pytest.raises(OSError, match="Open it again"):
        part.read(quantities=["flags"])


@only_linux
def test_a_shard_whose_chunks_change_places(tmp_path):
    """Its table can be from before the change, and the chunks from after it. Nothing in them tells."""
    count = 4000
    values = np.arange(count * 100, dtype="f4").reshape(count, 100)
    plain = [zarr.codecs.BytesCodec()]
    shards = zarr.codecs.ShardingCodec(chunk_shape=(1, 100), codecs=plain, index_codecs=plain)
    group = zarr.open_group(tmp_path, mode="w")
    group.create_array("a", data=values, chunks=values.shape, serializer=shards, compressors=None)
    file = tmp_path / "a" / "c" / "0" / "0"
    one = file.read_bytes()
    table = np.frombuffer(one[-16 * count :], "<u8").reshape(count, 2)
    chunks = [one[start : start + size] for start, size in table]
    other = b"".join(reversed(chunks)) + table[::-1].tobytes()
    array, wrong, right = tv.Group(tmp_path)["a"], 0, 0
    array.read(library="numpy", threads=1)
    begin = time.monotonic()
    array.read(library="numpy", threads=1)
    # There has to be time for a read between two changes, also on a disk where it waits.
    end, took = time.monotonic() + 3, time.monotonic() - begin

    def change():
        chance = random.Random(1)
        while time.monotonic() < end:
            for content in (other, one):
                with open(file, "r+b", buffering=0) as opened:
                    opened.write(content)
                time.sleep(chance.uniform(0.012, 0.04) + chance.uniform(0, 3) * took)

    thread = threading.Thread(target=change)
    thread.start()
    while thread.is_alive():
        try:
            found = np.array_equal(array.read(library="numpy", threads=1), values)
            wrong, right = wrong + (not found), right + found
        except OSError:
            pass
    assert wrong == 0
    assert right > 0


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    end = time.monotonic() + SECONDS
    for seed in range(COPIES):
        if time.monotonic() > end:
            break
        print("seed", seed, flush=True)
        damage(pathlib.Path(sys.argv[1]), seed)
