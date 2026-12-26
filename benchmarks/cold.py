"""How long the first read of an observation takes, when nothing of it is in the memory of the system.

The libraries take turns, because shared storage is faster at some times than at others, and what counts is the median. Each
turn is a new process, because a library can remember what a process has read before. It has read the same once, so that
nobody measures how long it takes to load a library.

python benchmarks/cold.py FILE... [--threads 1 4] [--only torchvisibility casacore arcae xradio] [--what all channels rows]
"""

import argparse
import contextlib
import io
import itertools
import multiprocessing
import os
import pathlib
import statistics
import time
import warnings

import read


def forget(path):
    """Ask the system to drop the pages of every file. It does so for files that nobody has open or writes to."""
    for file in [path] if path.is_file() else (file for file in path.rglob("*") if file.is_file()):
        handle = os.open(file, os.O_RDONLY)
        os.posix_fadvise(handle, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(handle)


def turn(name, path, what, threads):
    """Seconds for one read."""
    warnings.filterwarnings("ignore")
    work = getattr(read, name)(path, what, threads)
    with contextlib.redirect_stderr(io.StringIO()):
        work()
        forget(path)
        start = time.perf_counter()
        work()
        return time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=pathlib.Path)
    parser.add_argument("--what", nargs="+", default=["all", "channels", "rows"])
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--only", nargs="+", default=["torchvisibility", "casacore", "arcae", "xradio"])
    options = parser.parse_args()
    warnings.filterwarnings("ignore")
    processes = multiprocessing.get_context("spawn")
    for path, what, threads in itertools.product(options.files, options.what, options.threads):
        times = {name: [] for name in options.only if getattr(read, name)(path, what, threads)}
        for name in list(times) * options.repeat:
            with processes.Pool(1) as pool:
                times[name].append(pool.apply(turn, (name, path, what, threads)))
        line = [f"{name} {statistics.median(values):.3f}" for name, values in times.items()]
        print(f"{path.name[:30]:30} {what:8} {threads} threads, s: {', '.join(line)}", flush=True)


if __name__ == "__main__":
    main()
