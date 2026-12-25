"""How fast everything of an observation gets into memory, next to the libraries that people use now.

python benchmarks/read.py FILE... [--threads 1 4] [--repeat 5]

Every library reads visibilities, flags, weights and uvw of the whole file, in the way that its manual recommends. The
files are in the page cache. The best of some runs counts, because other programs can only make them slower.
"""

import argparse
import contextlib
import io
import pathlib
import time
import warnings

import numpy as np

QUANTITIES = ["vis", "flags", "weights", "uvw"]


def torchvisibility(path, threads):
    import torchvisibility as tv

    def read():
        parts = tv.open(path).parts
        return [part.read(quantities=[q for q in QUANTITIES if q in part.quantities], threads=threads) for part in parts]

    return read


def casacore(path, threads):
    from casacore.tables import table

    if threads > 1 or not (path / "table.dat").exists():
        return None

    def read():
        main = table(str(path), ack=False)
        kinds = np.unique(main.getcol("DATA_DESC_ID"))
        # Rows with other shapes have to be read on their own.
        selections = [main] if len(kinds) == 1 else [main.query(f"DATA_DESC_ID == {kind}") for kind in kinds]
        weights = "WEIGHT_SPECTRUM" if has_spectrum(main) else "WEIGHT"
        return [[rows.getcol(name) for name in ("DATA", "FLAG", weights, "UVW")] for rows in selections]

    return read


def has_spectrum(table):
    return "WEIGHT_SPECTRUM" in table.colnames() and table.iscelldefined("WEIGHT_SPECTRUM", 0)


def arcae(path, threads):
    from arcae.lib.arrow_tables import Table

    if not (path / "table.dat").exists():
        return None

    def read():
        main = Table.from_filename(str(path), ninstances=threads, readonly=True)
        kinds = main.getcol("DATA_DESC_ID")
        found = []
        for kind in np.unique(kinds):
            rows = np.flatnonzero(kinds == kind)
            index = None if len(rows) == len(kinds) else (rows,)
            names = ["DATA", "FLAG", "WEIGHT_SPECTRUM", "UVW"]
            with contextlib.suppress(Exception):
                found.append([main.getcol(name, index) for name in names])
                continue
            names[2] = "WEIGHT"
            found.append([main.getcol(name, index) for name in names])
        return found

    return read


def pyuvdata(path, threads):
    from pyuvdata import UVData

    if threads > 1 or path.suffix not in (".uvfits", ".uvh5", ".ms"):
        return None

    def read():
        data = UVData()
        data.read(str(path), run_check=False, fix_old_proj=False)
        return [[data.data_array, data.flag_array, data.nsample_array, data.uvw_array]]

    return read


def xradio(path, threads):
    if path.suffix != ".zarr":
        return None
    import dask
    from xradio.measurement_set import load_processing_set

    def read():
        with dask.config.set(num_workers=threads):
            tree = load_processing_set(str(path))
        return [[part.ds[name].values for name in part.ds.data_vars if name in part.ds] for part in tree.values()]

    return read


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=pathlib.Path)
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--only", nargs="+", default=["torchvisibility", "casacore", "arcae", "pyuvdata", "xradio"])
    options = parser.parse_args()
    warnings.filterwarnings("ignore")
    for path in options.files:
        for threads in options.threads:
            line = []
            for name in options.only:
                read = globals()[name](path, threads)
                if read is None:
                    continue
                times = []
                try:
                    with contextlib.redirect_stderr(io.StringIO()):
                        for _ in range(options.repeat):
                            start = time.perf_counter()
                            found = read()
                            times.append(time.perf_counter() - start)
                except Exception as error:
                    line.append(f"{name}: {type(error).__name__}")
                    continue
                line.append(f"{name} {1000 * min(times):.1f} ms")
                if name == "torchvisibility":
                    size = sum(array.nbytes for part in found for array in part.values())
            print(f"{path.name[:36]:36} {size / 1e6:7.1f} MB, {threads} threads: {', '.join(line)}", flush=True)


if __name__ == "__main__":
    main()
