# What the numbers mean

Every format has its own habits. `torchvisibility` gives the same observation in the same way, whichever file it comes
from, and changes nothing else.

| | what you get | what files have |
| --- | --- | --- |
| sign of the phases | as in Measurement Sets and UVFITS | UVH5 has the complex conjugate, and the opposite sign for u, v and w. Both are turned around |
| `uvw` | metres, `float64` | UVFITS has seconds |
| `time` | seconds since the Modified Julian Day 0, `float64`, on the clock `observation.time_scale` | days since the Julian Day 0 (UVFITS, UVH5), seconds since 1970 or another moment (Measurement Set v4) |
| `integration_time` | seconds | |
| `frequency_frame` | for whom the frequencies are right, with the names of casacore: `TOPO`, `LSRK`. Empty if the file does not say, as UVH5 never does | other names (UVFITS, Measurement Set v4) |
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

## Measurement Set v4

Version 4.0.2 of the [schema](https://xradio.readthedocs.io/en/latest/measurement_set/schema.html) allows more than most
programs write. Visibilities, spectra and all that belongs to them are read in every type, shape and format of times that
it allows, and compared with XRADIO 1.4.0 for each:

- `vis` are visibilities, or the spectra of single dishes. Both ends of a "pair" are then the same antenna.
- A flag with any of its bits is True. The bits themselves are in `Group(part.path)["FLAG"]`, and their names in its
  attribute `flag_bits`.
- Weights and spectra with 16 bits stay `float16`, and `uvw` always is `float64`.
- `integration_time` has one number for each row, or the shape of `vis` where the file has one for each channel and
  polarization.
- `time` counts from the Modified Julian Date 0, also where the file counts from another moment. Times of the formats `gps`
  and `cxcsec` run with the clocks `TAI` and `TT`, as Astropy defines them, and `time_scale` says so. Times of the format
  `unix` count from 1970 on the clock that the file names, as XRADIO writes them.
- If antennas have polarizations of different kinds, `polarizations` are `PP`, `PQ`, `QP` and `QQ`, and
  `mixed_polarizations` has the true ones for each pair of antennas. Everywhere else that is None.
- `scan` is the number of the scan. If scans have names that are no numbers, it is the place in `observation.scan_names`.
- Something that moves, such as a planet, has the direction that it had first. All of them are in the group of the field.
- Weights without polarizations are repeated for each of them.

`tv.Group(part.path)` has what lies beside the visibilities: pointings, the weather, calibrations of the system, and
elements of phased arrays. The numbers are as in the file.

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
- Zarr with filters of version 2, or with several compressors after another, and stores that are not a folder on a disk;
- UVH5 with polarizations of their own for each spectral window, or with antennas that are not on the Earth.
