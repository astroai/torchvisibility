"""Observations on servers, and on everything else that fsspec knows."""

import collections
import concurrent.futures
import http.server
import io
import json
import os
import pathlib
import pickle
import random
import shutil
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import torch
import torchvisibility as tv
import zarr
import zarr.codecs
from conftest import DATA
from variants_ms4 import ENCODINGS, write

fsspec = pytest.importorskip("fsspec")
pytest.importorskip("aiohttp")

SMALL = DATA / "ms4" / "small_meerkat.ps.zarr"
VERSION_2 = DATA / "Antennae_North.cal.lsrk.ps.zarr"
UVH5 = DATA / "rasg/visibility_data/HERA/zen.2458098.45361.HH_downselected.uvh5"
UVFITS = DATA / "rasg/visibility_data/VLA/day2_TDEM0003_10s_norx_1src_1spw.uvfits"
TABLE = DATA / "small_meerkat.ms"
EVERY = {"version 3": SMALL, "version 2": VERSION_2, "uvh5": UVH5, "uvfits": UVFITS, "table": TABLE}


class Server(http.server.ThreadingHTTPServer):
    """The files of a folder over HTTP."""

    daemon_threads = True
    request_queue_size = 256

    def __init__(self, folder):
        self.folder, self.delay = pathlib.Path(folder), 0
        # The path and the range of everything that somebody has asked for, and how many answers were due at most.
        self.questions, self.busy, self.most = [], 0, 0
        # What to say instead of the right answer, or None: from the path, how often it was asked for, and the bytes.
        self.change = lambda path, times, body: None
        # The status and the bytes for a file and a range, or None if this server is like others.
        self.find = lambda path, part: None
        self.times, self.lock = collections.Counter(), threading.Lock()
        super().__init__(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def __truediv__(self, name):
        return f"http://127.0.0.1:{self.server_port}/{name}"

    def take(self):
        """The questions since the last time."""
        questions, self.questions = self.questions, []
        return questions


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        server, name, part = self.server, self.path.lstrip("/"), self.headers.get("Range")
        with server.lock:
            server.questions.append((name, part))
            server.times[name, part] += 1
            times = server.times[name, part]
            server.busy += 1
            server.most = max(server.most, server.busy)
        time.sleep(server.delay)
        status, body = server.find(server.folder / name, part) or self.find(server.folder / name, part)
        status, body = server.change(name, times, body) or (status, body)
        with server.lock:
            server.busy -= 1
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(body)

    do_HEAD = do_GET

    def find(self, path, part):
        if not path.is_file():
            return 404, b""
        body = path.read_bytes()
        if part is None:
            return 200, body
        start, end = part.removeprefix("bytes=").split("-")
        body = body[-int(end) :] if not start else body[int(start) : int(end) + 1 if end else None]
        return 206, body

    def log_message(self, *text):
        pass


@pytest.fixture
def server(tmp_path):
    server = Server(tmp_path)
    yield server
    server.shutdown()
    server.server_close()


def link(server, path):
    """Put an observation on a server."""
    if not path.exists():
        pytest.skip(f"{path} is not here")
    (server.folder / path.name).symlink_to(path)
    return server / path.name


def everything(observation, *selection):
    return [part.read(*(selection or (slice(None),)), quantities=part.quantities) for part in observation.parts]


def assert_same(found, expected):
    assert len(found) == len(expected) > 0
    for one, other in zip(found, expected):
        assert one.keys() == other.keys()
        for name in other:
            assert one[name].dtype == other[name].dtype
            np.testing.assert_array_equal(one[name], other[name])


@pytest.mark.parametrize("path", EVERY.values(), ids=EVERY)
def test_same_as_on_the_disk(server, path):
    address = link(server, path)
    far, near = tv.open(address), tv.open(path)
    assert (far.path, far.format, far.telescope) == (address, near.format, near.telescope)
    assert far.antenna_names == near.antenna_names and far.field_names == near.field_names
    assert torch.equal(far.antenna_positions, near.antenna_positions)
    if path in (SMALL, VERSION_2):
        assert [part.path for part in far.parts] == [f"{address}/{part.path.name}" for part in near.parts]
    for selection in [(slice(None),), (slice(3, 200, 7), slice(1, 3), 0), ([5, 1, 100],)]:
        assert_same(everything(far, *selection), everything(near, *selection))


@pytest.mark.parametrize("path", [UVH5, UVFITS], ids=["uvh5", "uvfits"])
@pytest.mark.parametrize("kind", ["memory", "disk", "server"])
def test_a_file_that_is_open(server, kind, path):
    address = link(server, path)
    ways = {"memory": lambda: io.BytesIO(path.read_bytes()), "disk": lambda: path.open("rb")}
    with ways.get(kind, lambda: fsspec.open(address).open())() as file:
        file.seek(5)
        assert_same(everything(tv.open(file)), everything(tv.open(path)))
        if kind == "disk":
            # The place in the file belongs to whoever has opened it.
            assert file.tell() == 5


def test_bytes_and_open_files_that_are_something_else():
    with pytest.raises(TypeError, match="io.BytesIO makes one"):
        tv.open(b"SIMPLE  =")
    for some in [b"", b"hello" * 100, b"SIMPLE  ="]:
        with pytest.raises((NotImplementedError, OSError)):
            tv.open(io.BytesIO(some))


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_other_ways_to_write_it(server, encoding, tmp_path):
    if not SMALL.exists():
        pytest.skip(f"{SMALL} is not here")
    write(SMALL, encoding, tmp_path / "a.ps.zarr")
    far, near = tv.open(server / "a.ps.zarr"), tv.open(SMALL)
    assert_same(everything(far), everything(near))
    assert_same(everything(far, [7, 3], slice(2)), everything(near, [7, 3], slice(2)))


def in_time(server, trips, call):
    """What `call` returns, if it takes less time than so many answers one after the other. Other tests need the processor
    as well, so one of a few tries has to be quick enough."""
    for _ in range(5):
        server.take()
        begin = time.perf_counter()
        found = call()
        took = time.perf_counter() - begin
        if took < trips * server.delay:
            return found
    pytest.fail(f"it took {took:.2f} seconds, and one answer takes {server.delay}")


def test_few_round_trips(server):
    address = link(server, SMALL)
    fsspec.filesystem("http")
    server.delay = 0.2

    def read():
        part = tv.open(address).parts[0]
        part.read(slice(3), quantities=part.quantities)
        return part

    # One for the descriptions, one for all small arrays, and one for the first rows.
    part = in_time(server, 4, read)
    assert server.most > 20
    # The rest of the chunks is here now.
    server.take()
    part.read(slice(3, 6), quantities=part.quantities)
    assert server.take() == []


def test_few_round_trips_for_uvh5(server):
    """What is about the file comes together, wherever it is, and so do the quantities of a read."""
    h5py = pytest.importorskip("h5py")
    if not UVH5.exists():
        pytest.skip(f"{UVH5} is not here")
    with h5py.File(UVH5) as old, h5py.File(server.folder / "a.uvh5", "w") as new:
        old.copy("Data", new)
        for i, name in enumerate(old["Header"]):
            old.copy(f"Header/{name}", new.require_group("Header"), name)
            # Then all of these are far from each other.
            new[f"between/{i}"] = np.zeros(300000, "u1")
    fsspec.filesystem("http")
    server.delay = 0.2
    observation = in_time(server, 11, lambda: tv.open(server / "a.uvh5"))
    part = observation.parts[0]
    in_time(server, 3, lambda: part.read(slice(3), quantities=part.quantities))
    server.delay = 0
    assert_same(everything(tv.open(server / "a.uvh5")), everything(tv.open(UVH5)))


def test_one_round_trip_for_a_small_file(server):
    """Its size and its beginning come together, and then all of the rest."""
    address = link(server, UVH5)
    assert UVH5.stat().st_size < 1_000_000
    fsspec.filesystem("http")
    server.delay = 0.2
    in_time(server, 2, lambda: tv.open(address))
    server.take()
    everything(tv.open(address))
    assert len(server.take()) == 3


@pytest.mark.parametrize("name", ["small_meerkat.ms", "gmrt.ms", "ska_low_sim_18s.ms"])
def test_few_round_trips_for_a_table(server, name):
    """Two for the descriptions, two for the sizes of about 100 files and for what they have, and one for any read."""
    address = link(server, DATA / name)
    fsspec.filesystem("http")
    server.delay = 0.2
    observation = in_time(server, 6.5, lambda: tv.open(address))
    part, rows = observation.parts[0], iter([slice(i, i + 3) for i in range(30, 60, 3)])
    in_time(server, 1.9, lambda: part.read(next(rows), quantities=["vis", "flags", "weights", "uvw", "time", "scan"]))


def test_few_round_trips_for_uvfits(server):
    address = link(server, UVFITS)
    fsspec.filesystem("http")
    server.delay = 0.2
    observation = in_time(server, 3.5, lambda: tv.open(address))
    in_time(server, 1.9, lambda: observation.parts[0].read(slice(100, 104)))


def test_a_long_file_of_a_table(server, tmp_path):
    """Files over a megabyte do not come as a whole."""
    ct = pytest.importorskip("casacore.tables")
    options = {"datamanagertype": "StandardStMan"}
    columns = [ct.makescacoldesc("A", 0.0, **options), ct.makearrcoldesc("B", 0, ndim=1, **options)]
    columns += [ct.makescacoldesc("C", "", datamanagertype="IncrementalStMan")]
    with ct.table(str(tmp_path / "t"), ct.maketabdesc(columns), nrow=300_000, ack=False) as table:
        table.putcol("A", np.arange(300_000.0))
        table.putcol("C", [str(i // 5) for i in range(300_000)])
        for row in range(0, 300_000, 1000):
            table.putcell("B", row, np.arange(row, row + 7))
    far, near = tv.Table(server / "t"), tv.Table(tmp_path / "t")
    sizes = {file.name: file.stat().st_size for file in (tmp_path / "t").glob("table.f*")}
    assert sum(size > 1 << 20 for size in sizes.values()) == 2
    server.take()
    assert far["A"][123_456] == 123_456 and far["C"].read(slice(123_456, 123_459)) == ["24691"] * 3
    asked = [part.removeprefix("bytes=").split("-") for _, part in server.take()]
    assert sum(int(end) - int(start) + 1 for start, end in asked) < 1 << 20
    np.testing.assert_array_equal(far["A"][:], near["A"][:])
    assert far["C"].read() == near["C"].read()
    np.testing.assert_array_equal(far["B"][5000], np.arange(5000, 5007))


def test_tables(server, tmp_path):
    ct = pytest.importorskip("casacore.tables")
    address, near = link(server, TABLE), tv.Table(TABLE)
    far = tv.Table(address)
    assert far.path == address and far.subtables == near.subtables and len(far) == len(near)
    names, expected = far.subtable("ANTENNA"), near.subtable("ANTENNA")
    assert names.path == f"{address}/ANTENNA" and names["NAME"].read() == expected["NAME"].read()
    assert tv.Table(f"{address}/ANTENNA")["NAME"].read() == expected["NAME"].read()
    with pytest.raises(FileNotFoundError, match=r"table\.dat"):
        tv.Table(server / "nothing")
    # The rows are in another table, next to this one.
    with ct.table(str(TABLE), ack=False) as table:
        table.selectrows([3, 5]).copy(str(tmp_path / "few"))
    with pytest.raises(NotImplementedError, match="outside of what was opened"):
        tv.Table(server / "few")
    # Old Measurement Sets have their own rows in another order inside.
    shutil.copytree(TABLE, tmp_path / "old.ms")
    with ct.table(str(tmp_path / "old.ms"), readonly=False, ack=False) as table:
        table.selectrows([3, 5]).copy(str(tmp_path / "old.ms/SORTED_TABLE")).close()
        table.putkeyword("SORTED_TABLE", f"Table: {tmp_path / 'old.ms/SORTED_TABLE'}")
    rows = tv.Table(server / "old.ms").subtable("SORTED_TABLE")
    np.testing.assert_array_equal(rows["UVW"][:], near["UVW"][[3, 5]])


@pytest.mark.parametrize("name", ["venus_ephem_test.ms", "small_lofar.ms"])
def test_a_table_in_a_store_that_lists_its_files(tmp_path, name):
    """No keyword names the table with an ephemeris."""
    path = DATA / name
    if not path.exists():
        pytest.skip(f"{path} is not here")
    shutil.make_archive(tmp_path / "a", "zip", path)
    mapper = fsspec.get_mapper(f"zip://::{tmp_path / 'a.zip'}")
    observation = pickle.loads(pickle.dumps(tv.open(mapper)))
    assert_same(everything(observation), everything(tv.open(path)))


@pytest.mark.parametrize("cores", ["one core", "all cores"])
def test_few_round_trips_for_many_chunks(server, tmp_path, cores):
    if not SMALL.exists():
        pytest.skip(f"{SMALL} is not here")
    shutil.copytree(SMALL, tmp_path / "a.ps.zarr")
    store = zarr.open_group(tmp_path / "a.ps.zarr", use_consolidated=False)
    for _, part in store.groups():
        for name in ("time", "scan_name", "field_name"):
            old = part[name]
            about = {"attributes": dict(old.attrs), "dimension_names": old.metadata.dimension_names, "overwrite": True}
            part.create_array(name, data=old[:], chunks=(16,), **about)
    zarr.consolidate_metadata(tmp_path / "a.ps.zarr")
    address, before = server / "a.ps.zarr", os.sched_getaffinity(0)
    fsspec.filesystem("http")
    if cores == "one core":
        os.sched_setaffinity(0, {min(before)})
    try:
        server.delay = 0.3
        observation = in_time(server, 3, lambda: tv.open(address))
    finally:
        os.sched_setaffinity(0, before)
    assert len(observation.parts) == 3
    assert max(collections.Counter(server.take()).values()) == 1


def test_no_question_twice(server):
    observation = tv.open(link(server, SMALL))
    server.take()
    everything(observation)
    assert max(collections.Counter(server.take()).values()) == 1


@pytest.mark.parametrize("at", ["start", "end"])
def test_neighbours_in_a_shard_come_together(server, tmp_path, at):
    values = np.random.default_rng(1).normal(size=(64, 50)).astype("f4")
    group = zarr.open_group(tmp_path / "a.zarr", mode="w")
    codec = zarr.codecs.ShardingCodec(chunk_shape=(2, 50), index_location=at)
    group.create_array("values", shape=(96, 50), chunks=(32, 50), dtype="f4", serializer=codec, compressors=None)
    # Nobody has written the last shard, and one chunk of the first.
    group["values"][:64] = values
    values[4:6] = 0
    group["values"][4:6] = 0
    variable = tv.Group(server / "a.zarr")["values"]
    server.take()
    np.testing.assert_array_equal(variable[:], np.concatenate([values, np.zeros((32, 50))]))
    # Three tables, and the chunks of two shards.
    assert len(server.take()) == 5
    np.testing.assert_array_equal(variable[62:64], values[62:64])
    assert len(server.take()) == 1


def test_a_large_array_comes_bit_by_bit(server, tmp_path):
    values = np.arange(1000 * 16, dtype="i4").reshape(1000, 16)
    zarr.open_group(tmp_path / "a.zarr", mode="w").create_array("values", data=values, chunks=(1, 16))
    variable = tv.Group(server / "a.zarr")["values"]
    server.take()
    server.most, server.delay = 0, 0.005
    np.testing.assert_array_equal(variable[:], values)
    assert len(server.take()) == 1000 and 16 < server.most <= 128


def test_files_that_only_fsspec_knows(tmp_path):
    if not SMALL.exists():
        pytest.skip(f"{SMALL} is not here")
    memory, name = fsspec.filesystem("memory"), f"/{tmp_path.name}"
    memory.put(str(SMALL), f"{name}/a.ps.zarr", recursive=True)
    near = everything(tv.open(SMALL))
    assert_same(everything(tv.open(f"memory:/{name}/a.ps.zarr")), near)
    mapper = memory.get_mapper(f"{name}/a.ps.zarr")
    observation = tv.open(mapper)
    assert_same(everything(observation), near)
    assert_same(everything(pickle.loads(pickle.dumps(observation))), near)
    assert observation.path.startswith("memory://") and observation.path.endswith(f"{name}/a.ps.zarr")
    shutil.make_archive(tmp_path / "a", "zip", SMALL)
    assert_same(everything(tv.open(f"zip://::{tmp_path / 'a.zip'}")), near)
    memory.rm(name, recursive=True)


def test_a_store_without_a_summary(tmp_path):
    values = np.arange(60, dtype="i4").reshape(6, 10)
    for version in 2, 3:
        root = zarr.open_group(tmp_path / f"{version}.zarr", mode="w", zarr_format=version, attributes={"a": 1})
        root.create_group("inner").create_array("values", data=values, chunks=(4, 4))
        memory, name = fsspec.filesystem("memory"), f"/{tmp_path.name}{version}"
        memory.put(str(tmp_path / f"{version}.zarr"), name, recursive=True)
        group = tv.Group(f"memory:/{name}")
        assert group.attributes == {"a": 1} and group.groups == ["inner"] and group.variables == []
        assert group["inner"].variables == ["values"] and "inner/values" in group and "other" not in group
        np.testing.assert_array_equal(group["inner/values"][:], values)
        memory.rm(name, recursive=True)


@pytest.mark.parametrize("path", [SMALL, TABLE, UVFITS], ids=["zarr", "table", "uvfits"])
def test_several_threads(server, path):
    far, near = tv.open(link(server, path)), tv.open(path)
    expected = everything(near)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for found in pool.map(lambda _: everything(far), range(24)):
            assert_same(found, expected)


class Rows(torch.utils.data.Dataset):
    def __init__(self, observation):
        self.part = observation.parts[0]

    def __len__(self):
        return len(self.part)

    def __getitems__(self, rows):
        return [self.part.read(rows, quantities=["vis"])]


@pytest.mark.parametrize("way", ["fork", "spawn"])
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_data_loader(server, way):
    observation, near = tv.open(link(server, SMALL)), tv.open(SMALL).parts[0]
    # The parent has read something, so there are threads that a child does not have.
    observation.parts[0].read(slice(3))
    options = {"num_workers": 2, "multiprocessing_context": way, "timeout": 60}
    loader = torch.utils.data.DataLoader(Rows(observation), batch_size=100, collate_fn=lambda x: x[0]["vis"], **options)
    if way == "spawn":
        loader.collate_fn = first
    assert torch.equal(torch.cat(list(loader)), near.read(slice(None), quantities=["vis"])["vis"])


def first(found):
    return found[0]["vis"]


# A program of its own, because it can wait for ever.
FORKS = """
import gc, os, sys
import torch, torchvisibility as tv

address, near, goes_on = sys.argv[1], tv.open(sys.argv[2]).parts[0].read(), sys.argv[3] == "True"
# After a fork, PyTorch waits for ever with more.
torch.set_num_threads(1)

def is_right(observation):
    return all(torch.equal(value, near[name]) for name, value in observation.parts[0].read().items())

observation = tv.open(address)
assert is_right(observation)
for _ in range(4):
    if not goes_on:
        # Only fsspec knows the connections now. It forgets them in a new process, and then they could be closed.
        observation = None
    if child := os.fork():
        assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    else:
        code = 1
        try:
            found = is_right(observation or tv.open(address))
            observation = None
            gc.collect()
            code = 0 if found else 2
        finally:
            os._exit(code)
    # The connections of this process are still what it waits for.
    assert is_right(observation or tv.open(address))
print("done")
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="this system has no fork")
@pytest.mark.parametrize("goes_on", [True, False])
def test_after_a_fork(server, goes_on):
    """A child must not close what its parent waits for."""
    command = [sys.executable, "-c", FORKS, link(server, SMALL), SMALL, str(goes_on)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    assert done.stdout == "done\n", done.stderr[-2000:]


async def inside_of_a_loop(path, folder):
    system = fsspec.filesystem("http", asynchronous=True)
    mapper = fsspec.FSMap(path, system)
    return everything(tv.open(mapper))


def test_the_file_system_of_a_program_with_a_loop(server):
    import asyncio

    address = link(server, SMALL)
    assert_same(asyncio.run(asyncio.wait_for(inside_of_a_loop(address, server.folder), 60)), everything(tv.open(SMALL)))


def test_a_server_that_is_busy(server):
    address = link(server, SMALL)
    server.change = lambda path, times, body: (503, b"") if times == 1 else None
    assert_same(everything(tv.open(address)), everything(tv.open(SMALL)))


@pytest.mark.parametrize("status", [401, 403, 500])
def test_an_error_is_no_missing_file(server, status):
    observation = tv.open(link(server, SMALL))
    server.change = lambda path, times, body: (status, b"") if "/VISIBILITY/" in path else None
    part = observation.parts[0]
    with pytest.raises(OSError, match=f"VISIBILITY.*{status}"):
        part.read(slice(None))
    # What went wrong once is asked for again.
    server.change = lambda path, times, body: None
    assert_same(everything(observation), everything(tv.open(SMALL)))


def test_nobody_may_know_what_is_missing(server):
    """S3 says so about every file that is not there, unless one may list the files."""
    for path in EVERY.values():
        address = link(server, path)
        server.change = lambda path, times, body: None if body else (403, b"")
        assert_same(everything(tv.open(address), slice(9)), everything(tv.open(path), slice(9)))
    with pytest.raises(OSError, match="403"):
        tv.open(server / "nothing.ps.zarr")


def test_a_server_without_parts(server, tmp_path):
    """It sends the whole file, whatever one asks for."""
    values = np.random.default_rng(2).normal(size=(8, 50)).astype("f4")
    group = zarr.open_group(tmp_path / "a.zarr", mode="w")
    group.create_array("whole", data=values, chunks=(4, 50))
    group.create_array("shards", data=values, chunks=(2, 50), shards=(4, 50))
    server.change = lambda path, times, body: (200, (tmp_path / path).read_bytes()) if body else None
    found = tv.Group(server / "a.zarr")
    np.testing.assert_array_equal(found["whole"][:], values)
    with pytest.raises(OSError, match="the server has sent"):
        found["shards"][:]


def is_behind(path, part):
    """Whether a file ends before this part of it does."""
    start, _, end = part.removeprefix("bytes=").partition("-")
    return bool(start and end) and int(end) >= path.stat().st_size


@pytest.mark.parametrize(
    ("protocol", "path"),
    [("http", SMALL), ("http", VERSION_2), ("http", UVH5), ("s3", SMALL)],
    ids=["version 3", "version 2", "uvh5", "s3"],
)
@pytest.mark.parametrize("knows", ["the last bytes", "no last bytes"])
def test_a_server_that_refuses_parts_behind_the_end(server, protocol, path, knows):
    """The standard says that such a server sends what there is, but that of ESA's Sentinel-2 samples says that there is
    no such part. This is about descriptions and chunks, of which nobody knows the length before."""
    refused = []

    def find(file, part):
        if (
            part
            and file.is_file()
            and (is_behind(file, part) or knows == "no last bytes" and part.startswith("bytes=-"))
        ):
            refused.append(file.name)
            return 416, b""
        return None

    server.find = find
    address = link(server, path)
    if protocol == "s3":
        pytest.importorskip("s3fs")
        (server.folder / "bucket").symlink_to(server.folder)
        options = {"anon": True, "endpoint_url": server / "", "skip_instance_cache": True}
        address = fsspec.filesystem("s3", **options).get_mapper(f"bucket/{path.name}")
    assert_same(everything(tv.open(address)), everything(tv.open(path)))
    # Once is enough to learn it. The first questions are on their way together.
    assert len(refused) <= 8 and (refused or path == UVH5)


def test_files_with_nothing_in_them(server, tmp_path):
    """No server has a part of them, which is no reason to ask for others in another way."""
    values = np.arange(12, dtype="i2").reshape(3, 4)
    group = zarr.open_group(tmp_path / "a.zarr", mode="w")
    group.create_array("a", data=values, chunks=(1, 4), compressors=None)
    (tmp_path / "a.zarr/a/c/1/0").write_bytes(b"")
    server.find = lambda file, part: (416, b"") if part and file.is_file() and not file.stat().st_size else None
    found = tv.Group(server / "a.zarr")["a"]
    with pytest.raises(OSError, match="a chunk has 0 bytes"):
        found[:]
    server.take()
    np.testing.assert_array_equal(found[2], values[2])
    assert [part[:8] for _, part in server.take()] == ["bytes=0-"]


def test_a_server_that_does_not_list_its_files(server, tmp_path):
    """Then nobody knows what there is, and nothing would be a wrong answer."""
    group = zarr.open_group(tmp_path / "a.zarr", mode="w")
    group.create_group("inner").create_array("a", data=np.arange(3))
    found = tv.Group(server / "a.zarr")
    for names in ("variables", "groups"):
        with pytest.raises(OSError, match="does not list"):
            getattr(found, names)
    assert repr(found) == f"Group({server / 'a.zarr'})" and found["inner/a"][:].tolist() == [0, 1, 2]
    zarr.consolidate_metadata(tmp_path / "a.zarr")
    found = tv.Group(server / "a.zarr")
    assert (found.groups, found.variables, found["inner"].variables) == (["inner"], [], ["a"])


def test_what_is_not_there(server, tmp_path):
    (tmp_path / "text").write_text("hello")
    with pytest.raises(NotImplementedError, match="no format"):
        tv.open(server / "text")
    with pytest.raises(NotImplementedError, match="no format"):
        tv.open(server / "nothing")
    # The name of a file only says what to try first.
    with pytest.raises(NotImplementedError, match="no format"):
        tv.open(server / "nothing.uvh5")
    if SMALL.exists():
        (tmp_path / "small.h5").symlink_to(SMALL)
        assert tv.open(server / "small.h5").format == tv.open(SMALL).format
    with pytest.raises(FileNotFoundError):
        tv.Group(server / "nothing")
    with pytest.raises(TypeError, match="address"):
        tv.open(3)


@pytest.mark.parametrize("path", [SMALL, TABLE, UVFITS], ids=["zarr", "table", "uvfits"])
def test_damaged_answers(server, path):
    """Bytes that are wrong or missing give an error, or the same numbers."""
    address, near = link(server, path), everything(tv.open(path))
    # One file takes a few questions, and the others many.
    rng, chance = random.Random(3), 0.2 if path == UVFITS else 0.02

    def change(path, times, body):
        if not body or rng.random() > chance:
            return None
        body = bytearray(body)
        if rng.random() < 0.5:
            del body[rng.randrange(len(body)) :]
        else:
            body[rng.randrange(len(body))] ^= 1 << rng.randrange(8)
        return 206, bytes(body)

    server.change, results = change, collections.Counter()
    for _ in range(40):
        try:
            found = everything(tv.open(address))
        except (OSError, ValueError, NotImplementedError, MemoryError) as error:
            assert "panic" not in str(error)
            results["error"] += 1
        else:
            # A byte of an attribute, or of a chunk without a checksum, can be wrong without anybody noticing.
            results["read"] += len(found) == len(near)
    assert results["error"] > 5 and results["read"] > 5


def test_a_description_that_is_too_long(server, tmp_path):
    (tmp_path / "a.zarr").mkdir()
    with open(tmp_path / "a.zarr" / "zarr.json", "wb") as file:
        file.truncate((1 << 26) + 1)
    with pytest.raises(OSError, match="more than"):
        tv.Group(server / "a.zarr")
    about = {"zarr_format": 3, "node_type": "group", "consolidated_metadata": {"metadata": 3}}
    (tmp_path / "a.zarr" / "zarr.json").write_text(json.dumps(about))
    with pytest.raises(OSError, match="invalid type"):
        tv.Group(server / "a.zarr")


def test_a_key_stops_it(server):
    observation = tv.open(link(server, SMALL))
    server.delay = 5
    begin = time.perf_counter()
    # A shell starts what runs in the background with this signal ignored.
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGINT)).start()
        with pytest.raises(KeyboardInterrupt):
            observation.parts[0].read(slice(None))
    finally:
        signal.signal(signal.SIGINT, before)
    assert time.perf_counter() - begin < 4
    server.delay = 0
    assert_same(everything(observation), everything(tv.open(SMALL)))
