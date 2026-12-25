"""Radio visibilities of all common formats, straight into tensors of PyTorch and JAX."""

from ._core import Array, Column, Group, Observation, Part, Table, Variable

__all__ = ["Array", "Column", "Group", "Observation", "Part", "Table", "Variable", "open"]


def open(path, library="torch"):
    """Open visibilities in any format that this library knows.

    Args:
        path: a Measurement Set, or a file in UVFITS or UVH5.
        library: whose tensors to return: torch, jax or numpy, or None for arrays that any of them takes over.
    """
    return Observation(path, library)
