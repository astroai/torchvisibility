"""What one computes with visibilities: phases, gains and polarizations.

Every function takes tensors of PyTorch, arrays of JAX or arrays of NumPy, and gives the same. PyTorch and JAX can
differentiate all of them with respect to every argument that is not a whole number, on every device. The signs are those
of docs/conventions.md. Angles are in radians, `uvw` is in metres and frequencies are in hertz.

A phase is as exact as `uvw`. Baselines have up to millions of wavelengths, so with 32 bits it is only right to about
1e-7 of the number of turns between the source and the centre: read `uvw` with its 64 bits where the device has them.
"""

import sys

__all__ = ["apply_gains", "direction_cosines", "from_stokes", "predict", "rephase", "to_stokes"]

SPEED_OF_LIGHT = 299_792_458.0
TURN = 6.283185307179586
# So many numbers are the most that `predict` makes at once.
MOST = 1 << 26
# What each pair of feeds measures of the brightness [I, Q, U, V]. An intensity is half of the sum of both feeds.
STOKES = {
    "XX": (1, 1, 0, 0),
    "XY": (0, 0, 1, 1j),
    "YX": (0, 0, 1, -1j),
    "YY": (1, -1, 0, 0),
    "RR": (1, 0, 0, 1),
    "RL": (0, 1, 1j, 0),
    "LR": (0, 1, -1j, 0),
    "LL": (1, 0, 0, -1),
    "I": (1, 0, 0, 0),
    "Q": (0, 1, 0, 0),
    "U": (0, 0, 1, 0),
    "V": (0, 0, 0, 1),
}
# The two feeds of an antenna, in the order that gains have them.
FEEDS = "XY", "RL", "PQ"


def _is_torch(array):
    # Whoever has a tensor has imported PyTorch.
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(array, torch.Tensor)


def _library(array):
    """The functions for arrays of this kind."""
    if _is_torch(array):
        return sys.modules["torch"]
    if hasattr(array, "__array_namespace__"):
        return array.__array_namespace__()
    raise TypeError(f"it takes tensors of PyTorch and arrays of JAX or NumPy, and not {type(array).__name__}")


def _real(array):
    """The type of the real part of these numbers."""
    return array.dtype.to_real() if _is_torch(array) else array.real.dtype


def _as(array, dtype, near=None):
    """The same numbers in another type, where `near` is."""
    if _is_torch(near):
        torch = sys.modules["torch"]
        # A device may not have the type that the numbers have now.
        return torch.as_tensor(array).to(dtype).to(near.device)
    if near is not None:
        return _library(near).asarray(array, dtype=dtype)
    return array.to(dtype) if _is_torch(array) else array.astype(dtype)


def _index(array, near):
    return array.to(near.device) if _is_torch(near) and _is_torch(array) else array


def _wave(turns, like):
    """cos and sin of so many turns, as exact as `like`."""
    library = _library(turns)
    # Whole turns change nothing, and without them no digits get lost.
    angle = _as((turns - library.round(turns)) * TURN, _real(like))
    return library.cos(angle), library.sin(angle)


def _complex(real, imaginary):
    return sys.modules["torch"].complex(real, imaginary) if _is_torch(real) else real + 1j * imaginary


def _stack(parts):
    library = _library(parts[0])
    return library.stack(parts, -1) if _is_torch(parts[0]) else library.stack(parts, axis=-1)


def _axes(directions):
    """Three vectors for each direction: to the east, to the north, and there."""
    library = _library(directions)
    longitude, latitude = directions[..., 0], directions[..., 1]
    (cos_a, sin_a), (cos_b, sin_b) = ((library.cos(x), library.sin(x)) for x in (longitude, latitude))
    zero = library.zeros_like(cos_a)
    east = _stack([-sin_a, cos_a, zero])
    north = _stack([-sin_b * cos_a, -sin_b * sin_a, cos_b])
    return east, north, _stack([cos_b * cos_a, cos_b * sin_a, sin_b])


def direction_cosines(directions, center):
    """How far directions are to the east and to the north of a centre, as `l` and `m`.

    Args:
        directions: longitudes and latitudes, in the shape (..., 2).
        center: where the phases are zero, such as `observation.field_directions[0]`, in the shape (2,) or (..., 2).
    """
    center = _as(center, directions.dtype, directions)
    library = _library(directions)
    difference = directions[..., 0] - center[..., 0]
    latitude, middle = directions[..., 1], center[..., 1]
    east = library.cos(latitude) * library.sin(difference)
    # The same as sin(a) * cos(b) - cos(a) * sin(b) * cos(d), without the loss of digits near the centre.
    half = library.sin(difference / 2)
    north = library.sin(latitude - middle) + 2 * library.cos(latitude) * library.sin(middle) * half * half
    return _stack([east, north])


def predict(uvw, frequencies, lm, flux):
    """The visibilities of points in the sky, in the shape (rows, channels, polarizations).

    Args:
        uvw: metres, in the shape (rows, 3).
        frequencies: hertz, in the shape (channels,).
        lm: where the points are, in the shape (points, 2), see `direction_cosines`.
        flux: real or complex, in the shape (points, polarizations) or (points, channels, polarizations). The result is
            as exact as this. `from_stokes` makes it from I, Q, U and V.
    """
    library = _library(uvw)
    frequencies, lm = _as(frequencies, uvw.dtype, uvw), _as(lm, uvw.dtype, uvw)
    square = lm[:, 0] ** 2 + lm[:, 1] ** 2
    # n - 1 without the loss of digits.
    depth = -square / (1 + library.sqrt(1 - square))
    # Metres that the waves have to go further, for each row and point.
    way = uvw[:, :1] * lm[:, 0] + uvw[:, 1:2] * lm[:, 1] + uvw[:, 2:] * depth
    waves = (frequencies / SPEED_OF_LIGHT)[:, None]
    how = "rcs,sp->rcp" if flux.ndim == 2 else "rcs,scp->rcp"
    is_complex = flux.is_complex() if _is_torch(flux) else library.iscomplexobj(flux)
    step = max(1, MOST // max(1, uvw.shape[0] * frequencies.shape[0]))
    real, imaginary = 0, 0
    for start in range(0, max(1, lm.shape[0]), step):
        cos, sin = _wave(way[:, None, start : start + step] * waves, flux)
        some = flux[start : start + step]
        plain = some.real if is_complex else some
        real, imaginary = real + library.einsum(how, cos, plain), imaginary + library.einsum(how, sin, plain)
        if is_complex:
            real = real - library.einsum(how, sin, some.imag)
            imaginary = imaginary + library.einsum(how, cos, some.imag)
    return _complex(real, imaginary)


def rephase(vis, uvw, frequencies, old, new):
    """The visibilities and `uvw` with phases that are zero in another direction.

    Args:
        vis: in the shape (rows, channels, polarizations).
        uvw: metres, in the shape (rows, 3).
        frequencies: hertz, in the shape (channels,).
        old: the direction where the phases of `vis` are zero, in the shape (2,) for all rows, or (rows, 2) as the
            quantity `direction`.
        new: where they will be zero, in one of these shapes and in the same frame.
    """
    library = _library(uvw)
    old, new = (_axes(_as(direction, uvw.dtype, uvw)) for direction in (old, new))
    baselines = sum(uvw[:, i : i + 1] * old[i] for i in range(3))
    turned = _stack([(baselines * axis).sum(-1) for axis in new])
    # The way to the new centre is so much longer. A difference of the two vectors has more digits than that of w.
    way = (baselines * (new[2] - old[2])).sum(-1)
    frequencies = _as(frequencies, uvw.dtype, uvw)
    cos, sin = _wave(way[:, None] * (frequencies / SPEED_OF_LIGHT), vis)
    return vis * library.conj(_complex(cos, sin))[..., None], turned


def _feeds(polarizations):
    """The places of both feeds of each polarization."""
    for feeds in FEEDS:
        if all(len(name) == 2 and set(name) <= set(feeds) for name in polarizations):
            return [feeds.index(name[0]) for name in polarizations], [feeds.index(name[1]) for name in polarizations]
    raise ValueError(f"the polarizations {list(polarizations)} are not those of two feeds")


def _inverse(matrix):
    a, b, c, d = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 1, 0], matrix[..., 1, 1]
    return _stack([_stack([d, -c]), _stack([-b, a])]) / (a * d - b * c)[..., None, None]


def apply_gains(vis, gains, antenna1, antenna2, polarizations=None, *, interval=None, inverse=False):
    """What antennas with these gains make of visibilities: `g[antenna1] * vis * conj(g[antenna2])`.

    Args:
        vis: in the shape (rows, channels, polarizations).
        gains: in one of the shapes (antennas, channels, 1) with the same for all polarizations, (antennas, channels, 2)
            with one for each feed, and (antennas, channels, 2, 2) with matrices, which also have what goes from one feed
            to the other. There can be 1 channel for all. The first feed is X or R, and the second one Y or L.
        antenna1: the number of an antenna for each row.
        antenna2: the same for the other one.
        polarizations: their names, `part.polarizations`, unless all have the same gain. Matrices need all four.
        interval: if gains change with time, they have one more axis in front, and this is the place there for each row.
        inverse: take the gains out of visibilities that have them, which corrects them.
    """
    library = _library(vis)
    gains, antenna1, antenna2 = (_index(some, vis) for some in (gains, antenna1, antenna2))
    has_matrices = gains.ndim - (interval is not None) == 4
    if inverse:
        gains = _inverse(gains) if has_matrices else 1 / gains
    if interval is None:
        first, second = gains[antenna1], gains[antenna2]
    else:
        interval = _index(interval, vis)
        first, second = gains[interval, antenna1], gains[interval, antenna2]
    if not has_matrices and gains.shape[-1] == 1:
        return first * vis * library.conj(second)
    if polarizations is None or len(polarizations) != vis.shape[-1]:
        raise ValueError(f"gains of feeds need the names of the {vis.shape[-1]} polarizations")
    one, two = _feeds(polarizations)
    if not has_matrices:
        return first[..., one] * vis * library.conj(second[..., two])
    places = [2 * a + b for a, b in zip(one, two)]
    if sorted(places) != [0, 1, 2, 3]:
        raise ValueError(f"matrices need all four polarizations, and there are {list(polarizations)}")
    matrix = [vis[..., places.index(place)] for place in range(4)]
    matrix = _stack([_stack([matrix[0], matrix[2]]), _stack([matrix[1], matrix[3]])])
    found = library.einsum("...ij,...jk,...lk->...il", first, matrix, library.conj(second))
    return _stack([found[..., a, b] for a, b in zip(one, two)])


def _matrix(names):
    """What each of these polarizations has of I, Q, U and V."""
    for name in names:
        if name not in STOKES:
            raise ValueError(f"nobody knows what the polarization {name} has of I, Q, U and V")
    return [[complex(part) for part in STOKES[name]] for name in names]


def _mix(array, matrix):
    """Multiply the last axis with a matrix of numbers, most of which are zero."""
    parts = []
    for row in matrix:
        terms = [array[..., i] * (part.real if part.imag == 0 else part) for i, part in enumerate(row) if part]
        parts.append(sum(terms[1:], terms[0]) if terms else array[..., 0] * 0)
    if _is_torch(array):
        torch = sys.modules["torch"]
        dtype = torch.complex64 if _real(array) == torch.float32 else torch.complex128
        return torch.stack([part.to(dtype) for part in parts], -1)
    return _stack([part + 0j for part in parts])


def from_stokes(stokes, polarizations):
    """What feeds measure of a brightness, as complex numbers with `polarizations` as the last axis.

    Args:
        stokes: I, Q, U and V on the last axis.
        polarizations: the names of what to make, such as `part.polarizations`.
    """
    if stokes.shape[-1] != 4:
        raise ValueError(f"the last axis has to be I, Q, U and V, and has {stokes.shape[-1]} places")
    return _mix(stokes, _matrix(polarizations))


def to_stokes(vis, polarizations):
    """I, Q, U and V of visibilities, on the last axis.

    Args:
        vis: with the polarizations on the last axis.
        polarizations: their names, `part.polarizations`. These have to be four that say everything, in any order.
    """
    polarizations = list(polarizations)
    whole = [set(names) for names in (("XX", "XY", "YX", "YY"), ("RR", "RL", "LR", "LL"), ("I", "Q", "U", "V"))]
    if set(polarizations) not in whole or len(polarizations) != 4 or vis.shape[-1] != 4:
        raise ValueError(f"I, Q, U and V do not follow from the polarizations {polarizations}")
    matrix = _matrix(polarizations)
    # The rows of the matrix are at right angles to each other, so its inverse needs no more than their lengths.
    lengths = [sum(abs(part) ** 2 for part in row) for row in matrix]
    return _mix(vis, [[row[i].conjugate() / length for row, length in zip(matrix, lengths)] for i in range(4)])
