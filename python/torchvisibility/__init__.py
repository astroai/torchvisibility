"""Radio visibilities of all common formats, straight into tensors of PyTorch and JAX."""

from . import functional
from ._core import Array, Column, Dysco, Group, Observation, Part, Table, Variable, keep_unpacked

__all__ = [
    "Array",
    "Column",
    "Dysco",
    "Group",
    "Observation",
    "Part",
    "Table",
    "Variable",
    "from_tensors",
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


def from_tensors(
    parts,
    *,
    antenna_names,
    antenna_positions,
    antenna_diameters=None,
    antenna_mounts=None,
    field_names=(),
    field_directions=None,
    field_frames="ICRS",
    telescope="",
    time_scale="UTC",
    scan_names=(),
    library="torch",
):
    """An observation whose numbers are in memory. `write` makes a file of it, in any format.

    Args:
        parts: a dictionary for each part. It has a tensor of any library on any device for each quantity that
            `Part.read` has, at least for `vis`, `uvw`, `time`, `antenna1` and `antenna2`. Besides these, it has
            `frequencies`, `channel_widths` and `polarizations`, and it can have `frequency_frame` and
            `mixed_polarizations`, all as `Part` has them. `vis` can be a dictionary with a tensor for each name, such as
            {"DATA": ..., "MODEL_DATA": ...}.
        antenna_names: what `antenna1` and `antenna2` count.
        antenna_positions: metres from the centre of the Earth, in the shape (antennas, 3).
        antenna_diameters: metres.
        antenna_mounts: how each of them stands, by the names of casacore, such as ALT-AZ or EQUATORIAL.
        field_names: what `field` counts. Without fields, no format but the Measurement Set v2 has room for it.
        field_directions: two angles in radians for each field, where the phases are zero.
        field_frames: what the angles are, for all fields or in a list with one for each.
        telescope: its name.
        time_scale: how the clock of the times runs, such as UTC or TAI.
        scan_names: if scans have names, `scan` counts these.
        library: whose tensors to return when somebody reads from it.
    """
    frames = [field_frames] * len(field_names) if isinstance(field_frames, str) else list(field_frames)
    return Observation.from_tensors(
        list(parts),
        list(antenna_names),
        antenna_positions,
        antenna_diameters,
        None if antenna_mounts is None else list(antenna_mounts),
        list(field_names),
        field_directions,
        frames,
        telescope,
        time_scale,
        list(scan_names),
        library,
    )
