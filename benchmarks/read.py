"""How fast observations get into memory, next to the libraries that people use now.

python benchmarks/read.py FILE... [--what all channels rows] [--threads 1 4] [--repeat 5]

`all` is visibilities, flags, weights and uvw of the whole file. `channels` is an eighth of the channels of all rows,
and `rows` is 1000 random rows, both visibilities only. Every library does it in the way that its manual recommends.
The files are in the page cache. The best of some runs counts, because other programs can only make them slower.
"""

import argparse
import contextlib
import io
import itertools
import pathlib
import time
import warnings

import numpy as np

QUANTITIES = ["vis", "flags", "weights", "uvw"]


def some_rows(n):
    return np.sort(np.random.default_rng(0).choice(n, min(n, 1000), replace=False))


def some_channels(n):
    """An eighth of them, from the middle."""
    count = max(n // 8, 1)
    return slice((n - count) // 2, (n - count) // 2 + count)


def torchvisibility(path, what, threads):
    import torchvisibility as tv

    def read():
        parts = tv.open(path).parts
        if what == "all":
            return [
                part.read(quantities=[q for q in QUANTITIES if q in part.quantities], threads=threads) for part in parts
            ]
        if what == "channels":
            return [
                part.read(channels=some_channels(part.shape[1]), quantities=["vis"], threads=threads) for part in parts
            ]
        return [parts[0].read(some_rows(parts[0].shape[0]), quantities=["vis"], threads=threads)]

    return read


def casacore(path, what, threads):
    from casacore.tables import table

    if threads > 1 or not (path / "table.dat").exists():
        return None

    def read():
        main = table(str(path), ack=False)
        kinds = np.unique(main.getcol("DATA_DESC_ID"))
        # Rows with other shapes have to be read on their own.
        selections = [main] if len(kinds) == 1 else [main.query(f"DATA_DESC_ID == {kind}") for kind in kinds]
        if what == "all":
            weights = "WEIGHT_SPECTRUM" if has_spectrum(main) else "WEIGHT"
            return [[rows.getcol(name) for name in (visibilities(main), "FLAG", weights, "UVW")] for rows in selections]
        if what == "channels":
            found = []
            for rows in selections:
                channels, polarizations = rows.getcell(visibilities(main), 0).shape
                part = some_channels(channels)
                found.append(rows.getcolslice(visibilities(main), [part.start, 0], [part.stop - 1, polarizations - 1]))
            return found
        return [selections[0].selectrows(some_rows(selections[0].nrows())).getcol(visibilities(main))]

    return read


def visibilities(table):
    return next(name for name in ("DATA", "CORRECTED_DATA", "FLOAT_DATA") if name in table.colnames())


def has_spectrum(table):
    return "WEIGHT_SPECTRUM" in table.colnames() and table.iscelldefined("WEIGHT_SPECTRUM", 0)


def arcae(path, what, threads):
    from arcae.lib.arrow_tables import Table

    if not (path / "table.dat").exists():
        return None

    def read():
        main = Table.from_filename(str(path), ninstances=threads, readonly=True)
        kinds = main.getcol("DATA_DESC_ID")
        name = next(name for name in ("DATA", "CORRECTED_DATA", "FLOAT_DATA") if name in main.columns())
        found = []
        for kind in np.unique(kinds):
            rows = np.flatnonzero(kinds == kind)
            index = None if len(rows) == len(kinds) else (rows,)
            if what == "rows":
                return [main.getcol(name, (rows[some_rows(len(rows))],))]
            if what == "channels":
                channels = main.getcol(name, (rows[:1],)).shape[1]
                found.append(main.getcol(name, (slice(None) if index is None else rows, some_channels(channels))))
                continue
            columns = [name, "FLAG", "UVW", "WEIGHT_SPECTRUM"]
            try:
                found.append([main.getcol(name, index) for name in columns])
            except Exception:  # many files have this column, and nothing in it
                found.append([main.getcol(name, index) for name in [*columns[:3], "WEIGHT"]])
        return found

    return read


def pyuvdata(path, what, threads):
    from pyuvdata import UVData

    if threads > 1 or path.suffix not in (".uvfits", ".uvh5", ".ms") or what == "rows":
        return None

    def read():
        data = UVData()
        options = {"run_check": False, "fix_old_proj": False}
        if what == "channels":
            if path.suffix == ".ms":
                raise ValueError("it reads whole tables only")
            data.read(str(path), read_data=False, **options)
            data.read(str(path), freq_chans=np.arange(data.Nfreqs)[some_channels(data.Nfreqs)], **options)
            return data.data_array
        data.read(str(path), **options)
        return [[data.data_array, data.flag_array, data.nsample_array, data.uvw_array]]

    return read


def xradio(path, what, threads):
    if path.suffix != ".zarr":
        return None
    import dask
    from xradio.measurement_set import open_processing_set

    def read():
        with dask.config.set(scheduler="threads", num_workers=threads):
            found = []
            for part in open_processing_set(str(path)).children.values():
                names = [n for n in ("VISIBILITY", "FLAG", "WEIGHT", "UVW") if n in part.ds.data_vars]
                if what == "channels":
                    channels = some_channels(part.sizes["frequency"])
                    found.append(part.ds["VISIBILITY"].isel(frequency=channels).values)
                elif what == "rows":
                    # It has no rows, so these are whole times with about as many of them.
                    times = max(1000 // part.sizes["baseline_id"], 1)
                    return [part.ds["VISIBILITY"].isel(time=slice(times)).values]
                else:
                    found.append([part.ds[name].values for name in names])
            return found

    return read


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=pathlib.Path)
    parser.add_argument("--what", nargs="+", default=["all", "channels", "rows"])
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--only", nargs="+", default=["torchvisibility", "casacore", "arcae", "pyuvdata", "xradio"])
    options = parser.parse_args()
    warnings.filterwarnings("ignore")
    for path, what, threads in itertools.product(options.files, options.what, options.threads):
        line = []
        for name in options.only:
            read = globals()[name](path, what, threads)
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
            line.append(f"{name} {1000 * min(times):.1f}")
            if name == "torchvisibility":
                size = sum(array.nbytes for part in found for array in part.values())
        about = f"{path.name[:30]:30} {what:8} {size / 1e6:6.1f} MB, {threads} threads"
        print(f"{about}, ms: {', '.join(line)}", flush=True)


if __name__ == "__main__":
    main()
