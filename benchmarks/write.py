"""How fast observations get into files, next to the libraries that people use now.

python benchmarks/write.py FILE... [--to column ms zarr uvh5 uvfits] [--threads 1 4] [--repeat 3] [--folder /tmp]

`column` writes all visibilities into a column of a Measurement Set that is there. The others make a new observation of a
file in the format of another one. This library reads the file while it writes, and so does xradio. pyuvdata has read it
before the clock starts, because it can only write from memory. The best of some runs counts, because other programs can
only make them slower.
"""

import argparse
import contextlib
import functools
import io
import itertools
import logging
import pathlib
import shutil
import tempfile
import time
import warnings

SUFFIXES = {"ms": ".ms", "zarr": ".ps.zarr", "uvh5": ".uvh5", "uvfits": ".uvfits"}


def torchvisibility(path, to, threads):
    import torchvisibility as tv

    if to != "column":
        return lambda target: tv.open(path).write(target, overwrite=True, threads=threads)
    if not (path / "table.dat").exists():
        return None
    name = visibilities(path)
    values = tv.Table(path)[name][:]

    def write(target):
        tv.Table(target, mode="r+")[name].write(values, threads=threads)

    return write


def visibilities(path):
    import torchvisibility as tv

    return next(name for name in ("DATA", "CORRECTED_DATA", "FLOAT_DATA") if name in tv.Table(path))


def casacore(path, to, threads):
    from casacore.tables import table

    if to != "column" or threads > 1 or not (path / "table.dat").exists():
        return None
    name = visibilities(path)
    with table(str(path), ack=False) as main:
        values = main.getcol(name)

    def write(target):
        with table(str(target), ack=False, readonly=False) as main:
            main.putcol(name, values)

    return write


@functools.cache
def in_memory(path):
    from pyuvdata import UVData

    data = UVData()
    data.read(str(path), run_check=False, fix_old_proj=False)
    return data


def pyuvdata(path, to, threads):
    if threads > 1 or to not in ("ms", "uvh5", "uvfits") or path.suffix not in (".uvfits", ".uvh5", ".ms"):
        return None
    data = in_memory(path)
    options = {"uvfits": {}}.get(to, {"clobber": True})
    return lambda target: getattr(data, f"write_{to}")(str(target), run_check=False, **options)


def xradio(path, to, threads):
    if to != "zarr" or threads > 1 or not (path / "table.dat").exists():
        return None
    from xradio.measurement_set import convert_msv2_to_processing_set

    return lambda target: convert_msv2_to_processing_set(str(path), str(target), persistence_mode="w")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=pathlib.Path)
    parser.add_argument("--to", nargs="+", default=["column", *SUFFIXES])
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--folder", type=pathlib.Path, help="where the new files go, for a while")
    parser.add_argument("--only", nargs="+", default=["torchvisibility", "casacore", "pyuvdata", "xradio"])
    options = parser.parse_args()
    warnings.filterwarnings("ignore")
    logging.disable()
    for path, to, threads in itertools.product(options.files, options.to, options.threads):
        line = []
        with tempfile.TemporaryDirectory(dir=options.folder) as folder:
            target = pathlib.Path(folder) / f"new{SUFFIXES.get(to, '.ms')}"
            if to == "column" and path.is_dir():
                shutil.copytree(path, target)
            for name in options.only:
                times = []
                try:
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        write = globals()[name](path, to, threads)
                        for _ in range(options.repeat if write else 0):
                            start = time.perf_counter()
                            write(target)
                            times.append(time.perf_counter() - start)
                except Exception as error:
                    line.append(f"{name}: {type(error).__name__}")
                if times:
                    line.append(f"{name} {1000 * min(times):.0f}")
        if line:
            print(f"{path.name[:30]:30} {to:7} {threads} threads, ms: {', '.join(line)}", flush=True)


if __name__ == "__main__":
    main()
