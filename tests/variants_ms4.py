"""Writes a Measurement Set v4 again in ways that the standard allows, and that few programs use.

python tests/variants_ms4.py SET FOLDER    a store for each of them
"""

import pathlib
import sys

import numpy as np
import xarray as xr
import zarr.codecs as codecs
from astropy.time import Time

UNIX = 40587 * 86400
LARGE = ("VISIBILITY", "SPECTRUM", "FLAG", "WEIGHT", "UVW")


def as_type(name, dtype):
    """One of the arrays with another type."""

    def change(part):
        part[name] = part[name].astype(dtype).assign_attrs(part[name].attrs)

    return change


def flag_bits(dtype, bit):
    """Flags with a bit for every reason, one of which is always there."""

    def change(part):
        about = part.FLAG.attrs | {"flag_bits": [f"BIT_{i}" for i in range(bit + 1)]}
        part["FLAG"] = (part.FLAG.astype(dtype) << dtype(bit)).assign_attrs(about)

    return change


def times(name):
    """The same moments, counted from another one. All files of XRADIO have them on the clock UTC since 1970."""

    def change(part):
        moments = Time(part.time.values, format="unix")
        seconds = part.time.values + UNIX if name == "mjd" else moments.to_value(name)
        part.coords["time"] = ("time", seconds, part.time.attrs | {"format": name})

    return change


def integration_time_of_each_channel(part):
    old, like = part.EFFECTIVE_INTEGRATION_TIME, part.FLAG
    channels = xr.DataArray(np.linspace(0.5, 1, part.sizes["frequency"]), dims="frequency")
    part["EFFECTIVE_INTEGRATION_TIME"] = (old * channels * xr.ones_like(like, float)).transpose(*like.dims)
    part.EFFECTIVE_INTEGRATION_TIME.attrs = old.attrs


def mixed_polarizations(part):
    """Every third baseline has circular ones."""
    count, axis = part.sizes["polarization"], part.FLAG.dims[1]
    names = [["RR", "RL", "LR", "LL"] if i % 3 == 0 else ["XX", "XY", "YX", "YY"] for i in range(part.sizes[axis])]
    part.coords["polarization"] = ("polarization", ["PP", "PQ", "QP", "QQ"][:count], part.polarization.attrs)
    part.coords["polarization_mixed"] = ((axis, "polarization"), np.array(names)[:, :count])


def names_of_scans(part):
    names = [f"scan {'ab'[2 * i // part.sizes['time']]}" for i in range(part.sizes["time"])]
    part.coords["scan_name"] = ("time", names, part.scan_name.attrs)


CHANGES = {
    "flags of 8 bits": flag_bits(np.uint8, 3),
    "flags of 16 bits": flag_bits(np.uint16, 9),
    "flags of 32 bits": flag_bits(np.uint32, 20),
    "flags of 64 bits": flag_bits(np.uint64, 40),
    "weights of 16 bits": as_type("WEIGHT", "f2"),
    "weights of 64 bits": as_type("WEIGHT", "f8"),
    "uvw of 16 bits": as_type("UVW", "f2"),
    "uvw of 32 bits": as_type("UVW", "f4"),
    "visibilities of 128 bits": as_type("VISIBILITY", "c16"),
    "spectra of 16 bits": as_type("SPECTRUM", "f2"),
    "integration times of channels": integration_time_of_each_channel,
    "times in mjd": times("mjd"),
    "times in gps": times("gps"),
    "times in cxcsec": times("cxcsec"),
    "mixed polarizations": mixed_polarizations,
    "names of scans": names_of_scans,
}


def shards(array):
    chunks = tuple(-(-length // 3) for length in array.shape)
    return {"chunks": chunks, "shards": tuple(2 * chunk for chunk in chunks)}


def other_order(array):
    return {"filters": [codecs.TransposeCodec(order=tuple(reversed(range(array.ndim))))]}


ENCODINGS = {
    "nothing": lambda array: {"compressors": None},
    "zstd": lambda array: {"compressors": [codecs.ZstdCodec()]},
    "gzip": lambda array: {"compressors": [codecs.GzipCodec()]},
    "bitshuffle": lambda array: {"compressors": [codecs.BloscCodec(cname="zstd", shuffle="bitshuffle")]},
    "checksums": lambda array: {"compressors": [codecs.ZstdCodec(), codecs.Crc32cCodec()]},
    "big endian": lambda array: {"serializer": codecs.BytesCodec(endian="big")},
    "other order": other_order,
    "shards": shards,
    "shards of another order": lambda array: shards(array) | other_order(array),
}


def write(source, name, target):
    """Write the set `source` as `target`, with the change of this name, or in the encoding of this name."""
    tree = xr.open_datatree(source, engine="zarr").load()
    encoding = {}
    for part in list(tree.children):
        dataset = tree[part].to_dataset(inherit=False)
        if name in CHANGES:
            CHANGES[name](dataset)
            tree[part].dataset = dataset
        else:
            encode = ENCODINGS[name]
            encoding[f"/{part}"] = {array: encode(dataset[array]) for array in LARGE if array in dataset}
    tree.to_zarr(target, mode="w", zarr_format=3, encoding=encoding)


if __name__ == "__main__":
    source, folder = map(pathlib.Path, sys.argv[1:])
    single_dish = "SPECTRUM" in next(iter(xr.open_datatree(source, engine="zarr").children.values()))
    # The one has no spectra, and the other one neither uvw nor visibilities.
    missing = ("uvw", "visibilities") if single_dish else ("spectra",)
    for name in [*CHANGES, *ENCODINGS]:
        if not name.startswith(missing):
            write(source, name, folder / f"{name.replace(' ', '_')}.ps.zarr")
