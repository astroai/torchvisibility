"""Radio visibilities of all common formats, straight into tensors of PyTorch and JAX."""

from . import functional
from ._core import Array, Column, Group, Observation, Part, Table, Variable, keep_unpacked

__all__ = [
    "Array",
    "Column",
    "Group",
    "Observation",
    "Part",
    "Table",
    "Variable",
    "functional",
    "keep_unpacked",
    "open",
]


def open(path, library="torch", *, mode="r", while_written=False):
    """Open visibilities in any format that this library knows.

    Args:
        path: a Measurement Set of version 2 or 4, or a file in UVFITS or UVH5. On a server, it is an address such as
            `s3://bucket/name`, or a mapper of fsspec, a store of Zarr, or a path of universal_pathlib, which also have
            options such as passwords. A file can also be one that is open in Python, such as `io.BytesIO`.
        library: whose tensors to return: torch, jax or numpy, or None for arrays that any of them takes over.
        mode: "r" to read, or "r+" to write into it as well, with `part.write(...)`.
        while_written: also open a file in UVH5 that another program has open to write, or that it has never closed. What
            this program has not written yet is missing in it. The other formats say nothing about this.
    """
    return Observation(path, library, while_written, mode)
