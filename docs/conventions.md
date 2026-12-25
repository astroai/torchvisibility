# What the numbers mean

Every format has its own habits. `torchvisibility` gives the same observation in the same way, whichever file it comes
from, and changes nothing else.

| | what you get | what files have |
| --- | --- | --- |
| sign of the phases | as in Measurement Sets and UVFITS | UVH5 has the complex conjugate, and the opposite sign for u, v and w. Both are turned around |
| `uvw` | metres, `float64` | UVFITS has seconds |
| `time` | seconds since the Modified Julian Day 0, `float64`, on the clock `observation.time_scale` | days since the Julian Day 0 (UVFITS, UVH5), seconds since 1970 (Measurement Set v4) |
| `integration_time` | seconds | |
| `frequencies`, `channel_widths` | hertz, `float64`. The widths can be missing, as in Measurement Sets v4 without them | an offset and a step (UVFITS) |
| `antenna1`, `antenna2`, `field` | indices into `antenna_names` and `field_names` | numbers of antennas, or names |
| `flags` | True for what should not be used | UVFITS has weights that are zero or negative |
| `polarizations` | their names, such as `XX`, `RL` or `I` | codes |
| positions of antennas | metres from the centre of the Earth | metres from the centre of the array (UVFITS, UVH5) |
| directions of fields | radians, with the names of casacore for the frames: `ICRS`, `J2000`, `B1950` | degrees (UVFITS) |

Visibilities keep the type of the file: `complex64` nearly always, `complex128` where the file has it. Pairs of 32-bit
integers, as HERA writes them, become `complex128`, because `complex64` cannot hold all of them exactly. Another type is
yours if you ask for it: `dtypes={"vis": "complex64"}`.

## Rows

A row is one pair of antennas at one time.

- A Measurement Set has rows in any order, and a part has those with the same `DATA_DESC_ID`, in the order of the file.
- Version 4 has a grid of times and baselines, and rows go through it with the baselines first. The grid can have places
  that nobody observed. Their numbers are NaN, and **their flags are True here**, although the file does not flag them.

## Weights

A Measurement Set v2 has `WEIGHT_SPECTRUM`, or `WEIGHT` with one number for all channels, which is repeated for each of
them. These weights belong to `CORRECTED_DATA`; those of `DATA` would be `1 / SIGMA ** 2`. You get the same column for all
data, as most programs do, and `Table(path)["SIGMA"]` for the rest. Version 4 has weights for each of its data groups.

## Several kinds of data

`part.data` names them: `DATA`, `CORRECTED_DATA` and `MODEL_DATA` in version 2, and the data groups in version 4, with
the one called `base` first. `part.read(data="CORRECTED_DATA")` reads another than the first. In version 4, flags, weights
and uvw come from the same group.

## What is refused

These are errors that say what the file has, because the numbers would be wrong or a guess:

- units other than those that the standard demands, and scaled visibilities in UVFITS;
- UVFITS with several arrays of antennas, with a lower sideband, or with left-handed positions of antennas;
- columns that Dysco has compressed, and storage managers that are hardly used: `StManAipsIO`, `MultiFile`, `Adios2`;
- Zarr with sharding or with filters, and stores that are not a folder on a disk;
- UVH5 with polarizations of their own for each spectral window, or with antennas that are not on the Earth.
