# Phases, gains and polarizations

`torchvisibility.functional` has what nearly every model of an observation needs. Every function takes tensors of PyTorch
or arrays of JAX, on the CPU or on a GPU, and can be differentiated with respect to all that goes in. They also take arrays
of NumPy. The signs are those of [conventions.md](conventions.md), whatever file the numbers come from.

| function | what it does |
| --- | --- |
| `direction_cosines(directions, center)` | from longitudes and latitudes to `l` and `m` |
| `predict(uvw, frequencies, lm, flux)` | the visibilities of points in the sky |
| `rephase(vis, uvw, frequencies, old, new)` | another direction where the phases are zero, for `vis` and `uvw` |
| `apply_gains(vis, gains, antenna1, antenna2, polarizations)` | what antennas make of them, or with `inverse=True` the way back |
| `from_stokes(stokes, polarizations)`, `to_stokes(vis, polarizations)` | between I, Q, U, V and what the feeds measure |

## Learn gains and a sky together

A model of visibilities is a few of these in a row:

```python
import torch
import torchvisibility as tv
import torchvisibility.functional as F

observation = tv.open("observation.ms")
part = observation.parts[0]
batch = part.read(slice(0, 500), quantities=["vis", "flags", "uvw", "antenna1", "antenna2"])
antennas, channels = len(observation.antenna_names), len(part.frequencies)

lm = torch.zeros(1, 2, dtype=torch.float64, requires_grad=True)  # one source, in the centre
stokes = torch.tensor([[1.0, 0.0, 0.0, 0.0]], requires_grad=True)  # its I, Q, U and V
gains = torch.ones(antennas, channels, 2, dtype=torch.complex64, requires_grad=True)  # one for each feed


def model(batch):
    flux = F.from_stokes(stokes, part.polarizations)
    vis = F.predict(batch["uvw"], part.frequencies, lm, flux)
    return F.apply_gains(vis, gains, batch["antenna1"], batch["antenna2"], part.polarizations)


def loss(batch):
    good = ~batch["flags"]
    return (model(batch) - batch["vis"])[good].abs().square().mean()


optimizer = torch.optim.Adam([lm, stokes, gains], lr=1e-3)
before = loss(batch)
for _ in range(20):
    optimizer.zero_grad()
    loss(batch).backward()
    optimizer.step()
assert loss(batch) < before
```

With the gains one has, the other way around corrects the data:

```python
corrected = F.apply_gains(
    batch["vis"], gains.detach(), batch["antenna1"], batch["antenna2"], part.polarizations, inverse=True
)
stokes_i = F.to_stokes(corrected, part.polarizations)[..., 0]
```

## Gains

- `(antennas, channels, 2)` is one complex number for each feed: X and Y, or R and L. `(antennas, channels, 1)` is the same
  for all, and `(antennas, channels, 2, 2)` has matrices, for what goes from one feed to the other.
- One channel, as in `(antennas, 1, 2)`, is for all of them.
- For gains that change with time, put an axis for the intervals in front, and say with `interval=` which one each row is in:
  `torch.searchsorted(starts, time, right=True) - 1`.

An intensity is the mean of both feeds: `XX = I + Q` and `YY = I - Q`, as in CASA. Some programs take the sum.

## How exact

A phase needs `uvw` in `float64`, as `read` gives it. The result has the type of the flux or of the visibilities, so
nothing else has to be that long. GPUs of a Mac and JAX without `jax_enable_x64` have no `float64`. With `float32`, a
source that is 10,000 wavelengths of delay away from the centre is wrong by about a thousandth of a turn. If that is too
much, call `rephase` on the CPU to bring the centre close to the source.

`predict` takes time and memory for each row, channel and point. That is right for some hundred sources, and too slow for
an image with a million pixels.
