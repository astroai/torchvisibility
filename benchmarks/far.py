"""How long it takes to open a Measurement Set v4 on a server and to read all of it, next to xarray.

The server is on this machine, answers as many questions at once as it gets, and takes some milliseconds for each. The
libraries take turns, and what counts is the median. Everybody opens the observation anew each time.

python benchmarks/far.py STORE.ps.zarr... [--delay 0.03] [--repeat 5]
"""

import argparse
import asyncio
import multiprocessing
import pathlib
import statistics
import time
import warnings


def serve(folder, delay, port):
    from aiohttp import web

    async def answer(request):
        await asyncio.sleep(delay)
        path = folder / request.path.lstrip("/")
        return web.FileResponse(path) if path.is_file() else web.Response(status=404)

    async def run():
        app = web.Application()
        app.router.add_get("/{path:.*}", answer)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port.put(site._server.sockets[0].getsockname()[1])
        await asyncio.Event().wait()

    asyncio.run(run())


def with_torchvisibility(address):
    import torchvisibility as tv

    start = time.perf_counter()
    observation = tv.open(address, "numpy")
    opened = time.perf_counter()
    wanted = ("vis", "flags", "weights", "uvw", "integration_time")
    parts = [part.read(quantities=[name for name in wanted if name in part.quantities]) for part in observation.parts]
    end = time.perf_counter()
    return opened - start, end - opened, sum(values.nbytes for part in parts for values in part.values())


def with_xarray(address):
    import xarray

    start = time.perf_counter()
    tree = xarray.open_datatree(address, engine="zarr", chunks=None)
    opened = time.perf_counter()
    wanted = ("VISIBILITY", "SPECTRUM", "FLAG", "WEIGHT", "UVW", "EFFECTIVE_INTEGRATION_TIME")
    parts = [{name: part[name].values for name in wanted if name in part} for part in tree.children.values()]
    end = time.perf_counter()
    return opened - start, end - opened, sum(values.nbytes for part in parts for values in part.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stores", nargs="+", type=pathlib.Path)
    parser.add_argument("--delay", type=float, default=0.03)
    parser.add_argument("--repeat", type=int, default=5)
    options = parser.parse_args()
    warnings.filterwarnings("ignore")
    processes = multiprocessing.get_context("spawn")
    libraries = {"torchvisibility": with_torchvisibility, "xarray": with_xarray}
    for store in options.stores:
        port = processes.Queue()
        server = processes.Process(target=serve, args=(store.resolve().parent, options.delay, port), daemon=True)
        server.start()
        address = f"http://127.0.0.1:{port.get(timeout=60)}/{store.name}"
        times = {name: [] for name in libraries}
        # The first turn loads the libraries.
        for name in list(libraries) * (options.repeat + 1):
            times[name].append(libraries[name](address))
        server.terminate()
        for name, turns in times.items():
            opening, reading, size = map(statistics.median, zip(*turns[1:]))
            print(f"{store.name[:40]:40} {name:16} open {opening:6.3f} s, read {size / 1e6:4.0f} MB {reading:6.3f} s")


if __name__ == "__main__":
    main()
