import pathlib
from collections.abc import Mapping, Sequence
from types import EllipsisType
from typing import Any, Literal, SupportsIndex

# A path, an address such as `s3://bucket/name`, or an object of fsspec, Zarr or universal_pathlib that names a place there.
Source = str | pathlib.Path | Any
Library = Literal["torch", "jax", "numpy"] | None
# To read, or to change what is there as well.
Mode = Literal["r", "r+"]
Quantity = Literal[
    "vis", "flags", "weights", "uvw", "time", "integration_time", "antenna1", "antenna2", "field", "scan", "direction"
]
# A number, a slice, or a list or tensor of numbers or booleans.
Rows = SupportsIndex | slice | EllipsisType | Sequence[int] | Sequence[bool] | Any
Place = SupportsIndex | slice

class Array:
    """Numbers that belong to no library. PyTorch, JAX and NumPy can take them over without a copy."""

    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> str: ...
    @property
    def nbytes(self) -> int: ...
    @property
    def address(self) -> int: ...
    def __dlpack__(self, **options: Any) -> Any: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...

class Dysco:
    """Visibilities and weights in a few bits."""

    def __new__(
        cls,
        bits: int = 10,
        weight_bits: int = 12,
        *,
        normalization: Literal["RF", "AF", "Row"] = "RF",
        distribution: Literal["TruncatedGaussian", "Gaussian", "Uniform", "StudentT"] = "TruncatedGaussian",
        truncation: float = 2.5,
        nu: float | None = None,
    ) -> Dysco: ...

class Observation:
    """A file with visibilities, or a folder of files, in any format that this library knows."""

    def __new__(
        cls, path: Source, library: Library = "torch", while_written: bool = False, mode: Mode = "r"
    ) -> Observation: ...
    @staticmethod
    def from_tensors(
        parts: list[dict[str, Any]],
        antenna_names: list[str],
        antenna_positions: Any,
        antenna_diameters: Any | None,
        antenna_mounts: list[str] | None,
        field_names: list[str],
        field_directions: Any | None,
        field_frames: list[str],
        telescope: str,
        time_scale: str,
        scan_names: list[str],
        library: Library,
    ) -> Observation: ...
    def with_parts(self, parts: Sequence[Part]) -> Observation: ...
    def write(
        self,
        path: str | pathlib.Path,
        format: str | None = None,
        *,
        overwrite: bool = False,
        data: str | None = None,
        compress: Dysco | None = None,
        threads: int | None = None,
    ) -> None: ...
    @property
    def path(self) -> pathlib.Path | str | None: ...
    @property
    def mode(self) -> Mode: ...
    @property
    def format(self) -> str: ...
    @property
    def telescope(self) -> str: ...
    @property
    def time_scale(self) -> str: ...
    @property
    def antenna_names(self) -> list[str]: ...
    @property
    def antenna_positions(self) -> Any: ...
    @property
    def antenna_diameters(self) -> Any | None: ...
    @property
    def antenna_mounts(self) -> list[str] | None: ...
    @property
    def field_names(self) -> list[str]: ...
    @property
    def field_directions(self) -> Any: ...
    @property
    def field_frames(self) -> list[str]: ...
    @property
    def scan_names(self) -> list[str]: ...
    @property
    def parts(self) -> list[Part]: ...

class Part:
    """Rows with the same frequencies and polarizations. Every row is one pair of antennas at one time."""

    @property
    def path(self) -> pathlib.Path | str | None: ...
    @property
    def shape(self) -> tuple[int, int, int]: ...
    @property
    def frequencies(self) -> Any: ...
    @property
    def channel_widths(self) -> Any: ...
    @property
    def frequency_frame(self) -> str: ...
    @property
    def polarizations(self) -> list[str]: ...
    @property
    def mixed_polarizations(self) -> dict[tuple[int, int], list[str]] | None: ...
    @property
    def data(self) -> list[str]: ...
    @property
    def quantities(self) -> list[Quantity]: ...
    def __len__(self) -> int: ...
    def __getitem__(self, key: Rows | tuple[Any, ...]) -> dict[str, Any]: ...
    def __setitem__(self, key: Rows | tuple[Any, ...], values: dict[str, Any]) -> None: ...
    def select(
        self,
        rows: Rows | None = None,
        channels: Place | None = None,
        polarizations: Place | str | Sequence[str] | None = None,
        data: str | None = None,
    ) -> Part: ...
    def replace(self, values: dict[str, Any]) -> Part: ...
    def write(
        self,
        values: dict[str, Any],
        rows: Rows | None = None,
        channels: Place | None = None,
        polarizations: Place | str | Sequence[str] | None = None,
        *,
        data: str | None = None,
        threads: int | None = None,
    ) -> None: ...
    def read(
        self,
        rows: Rows | None = None,
        channels: Place | None = None,
        polarizations: Place | str | Sequence[str] | None = None,
        *,
        quantities: Sequence[Quantity] | None = None,
        data: str | None = None,
        dtypes: Mapping[str, Any] | None = None,
        out: Mapping[str, Any] | None = None,
        library: Library = ...,
        device: Any | None = None,
        threads: int | None = None,
    ) -> dict[str, Any]: ...

class Table:
    """A table of casacore."""

    def __new__(cls, path: Source, mode: Mode = "r") -> Table: ...
    @staticmethod
    def create(
        path: str | pathlib.Path,
        columns: Mapping[str, Any],
        *,
        keywords: Mapping[str, Any] | None = None,
        column_keywords: Mapping[str, Mapping[str, Any]] | None = None,
        kind: str = "",
        overwrite: bool = False,
    ) -> Table: ...
    @property
    def path(self) -> pathlib.Path | str: ...
    @property
    def mode(self) -> Mode: ...
    @property
    def columns(self) -> list[str]: ...
    @property
    def subtables(self) -> list[str]: ...
    @property
    def keywords(self) -> dict[str, Any]: ...
    def subtable(self, name: str) -> Table: ...
    def add_column(
        self,
        name: str,
        values: Any | None = None,
        *,
        like: str | None = None,
        comment: str | None = None,
        keywords: Mapping[str, Any] | None = None,
        replace: bool = False,
        compress: Dysco | None = None,
        threads: int | None = None,
    ) -> Column: ...
    def add_rows(
        self, count: int, *, like: int | None = None, shapes: Mapping[str, Sequence[int]] | None = None
    ) -> slice: ...
    def __getitem__(self, name: str) -> Column: ...
    def __contains__(self, name: str) -> bool: ...
    def __len__(self) -> int: ...

class Column:
    """A column of a table. `column[rows, ...]` reads from it, as from a tensor."""

    @property
    def name(self) -> str: ...
    @property
    def comment(self) -> str: ...
    @property
    def dtype(self) -> str: ...
    @property
    def is_array(self) -> bool: ...
    @property
    def keywords(self) -> dict[str, Any]: ...
    @property
    def manager(self) -> str | None: ...
    def shape(self, row: int) -> tuple[int, ...] | None: ...
    def __len__(self) -> int: ...
    def __getitem__(self, key: Any) -> Any: ...
    def __setitem__(self, key: Any, values: Any) -> None: ...
    def write(
        self,
        values: Any,
        rows: Rows | None = None,
        section: tuple[Place, ...] | None = None,
        *,
        threads: int | None = None,
    ) -> None: ...
    def read(
        self,
        rows: Rows | None = None,
        section: tuple[Place, ...] | None = None,
        *,
        out: Any | None = None,
        library: Library = "torch",
        device: Any | None = None,
        threads: int | None = None,
    ) -> Any: ...

class Group:
    """A folder or store of Zarr with variables and other groups."""

    def __new__(cls, path: Source) -> Group: ...
    @property
    def path(self) -> pathlib.Path | str: ...
    @property
    def attributes(self) -> dict[str, Any]: ...
    @property
    def variables(self) -> list[str]: ...
    @property
    def groups(self) -> list[str]: ...
    def __getitem__(self, name: str) -> Any: ...
    def __contains__(self, name: str) -> bool: ...

class Variable:
    """An array in a group. `variable[...]` reads from it, as from a tensor."""

    @property
    def path(self) -> pathlib.Path | str: ...
    @property
    def dtype(self) -> str: ...
    @property
    def time(self) -> str | None: ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dimensions(self) -> list[str]: ...
    @property
    def attributes(self) -> dict[str, Any]: ...
    def __len__(self) -> int: ...
    def __getitem__(self, key: Any) -> Any: ...
    def read(
        self,
        section: tuple[Place, ...] | None = None,
        *,
        out: Any | None = None,
        library: Library = "torch",
        device: Any | None = None,
        threads: int | None = None,
    ) -> Any: ...

def keep_unpacked(bytes: int) -> None: ...
