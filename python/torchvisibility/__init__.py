"""Radio visibilities of all common formats, straight into tensors of PyTorch and JAX."""

from ._core import Array, Column, Group, Observation, Part, Table, Variable, keep_unpacked

__all__ = ["Array", "Column", "Group", "Observation", "Part", "Table", "Variable", "keep_unpacked", "open"]


def open(path, library="torch"):
    """Open visibilities in any format that this library knows.

    Args:
        path: a Measurement Set of version 2 or 4, or a file in UVFITS or UVH5. Version 4 and UVH5 can be on a server:
            then this is an address such as `s3://bucket/name`, or a mapper of fsspec, a store of Zarr, or a path of
            universal_pathlib, which also have options such as passwords.
        library: whose tensors to return: torch, jax or numpy, or None for arrays that any of them takes over.
    """
    return Observation(path, library)
