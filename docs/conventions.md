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
| directions of fields | radians, with the names of casacore for the frames: `ICRS`, `J2000`, `B1950`. A frame is empty if the file does not say it | degrees (UVFITS) |

Visibilities keep the type of the file: `complex64` nearly always, `complex128` where the file has it. Pairs of 32-bit
integers, as HERA writes them, become `complex128`, because `complex64` cannot hold all of them exactly. Another type is
yours if you ask for it: `dtypes={"vis": "complex64"}`.

## The phases

A source with the flux S, in the direction that is `l` to the east and `m` to the north of where the phases are zero, has
the visibilities

    vis = S * exp(+2i * pi * (u * l + v * m + w * (n - 1)) * frequency / c)        n = sqrt(1 - l**2 - m**2)

with `u, v, w = uvw` in metres. This is what Measurement Sets have, whatever some descriptions of the format say about the
sign. A test finds it in an observation of ALMA: only so do neighbouring pointings see the same clouds in the same places.
Gains of antennas turn it into `g[antenna1] * vis * conj(g[antenna2])`.
[functional.md](functional.md) has functions for both.

## Rows

A row is one pair of antennas at one time.

- A Measurement Set has rows in any order, and a part has those with the same `DATA_DESC_ID`, in the order of the file.
- A UVFITS file can have several arrays of antennas, mostly because somebody has joined several observations. Rows of all
  arrays are in the same parts, and `antenna_names` has each antenna once, unless its position is not the same everywhere.
  Times are those of the file. The task DBCON of AIPS can move the second array by 5 days, the third one by 10 and so on,
  and no file says whether that has happened. MIRIAD takes these days off again; casacore, Difmap and this library do not.
  In all nine such files that we have from [astrogeo.org](https://astrogeo.org/vlbi_images/), `uvw` shows that the times
  are right as they are.
- A UVFITS file without the table `AIPS AN`, such as those of GILDAS (IRAM), has only numbers of antennas in its rows.
  Then `antenna_names` are these numbers, and `antenna_positions` are NaN.
- Many UVFITS files of VLBI until 2010 have mirrored positions of antennas, with the second axis to the west, and do
  not say so with `XYZHAND`. `uvw` tells it, because it is the difference of two positions as the source sees it. This
  library looks at 32 rows of such files, and `antenna_positions` are right. casacore and Astropy give them as they are.
- Version 4 has a grid of times and baselines, and rows go through it with the baselines first. The grid can have places
  that nobody observed. Their numbers are NaN, and **their flags are True here**, although the file does not flag them.
- `part[rows]` takes a number, a slice, or numbers or booleans in a list or a tensor. A list with one number is still a
  list, so the first axis stays. Booleans say of each row whether it is wanted, and there have to be as many as rows.

## Directions

The phases of a row are zero in one direction of the sky. `field_directions[field]` is that direction for everything that
stands still. `quantities=["direction"]` gives it for each row at the time of the row, so it is also right for planets,
the Sun, satellites, and fields that are at a fixed distance from one of these. For them, `field_directions` has only where
they were at first.

- **Measurement Set v2** can have an ephemeris for a field, a table with positions at some times. The direction of the
  field is then an offset from that. As in CASA, the way between two positions is a straight line in space, and the
  offset is an angle on the sky and not a difference of longitudes. `field_directions` is for the `TIME` of the field.
  Observations of Venus, Jupiter and the Sun agree with CASA to 1e-12 radians. If a field has rates instead
  (`NUM_POLY`), they count from the same time.
- XRADIO adds such an offset to longitude and latitude. So its files of version 4 can be up to half an arcsecond away from
  that for the outer pointings of a mosaic. `torchvisibility` gives what the file has.
- **Measurement Set v4** and **UVH5** have a direction for each time. Rows with other times give an error.
- **UVFITS and UVH5** can have a proper motion for a source, and where it seems to be at the time of the observation.
  Neither is applied: `field_directions` is the place in the catalog.
- If UVFITS does not name the frame, the year in `EPOCH` tells it, as the FITS standard says: `B1950` for 1950, `J2000` for
  2000, `FK5 at 2015.25` for such a year, and `ICRS` if there is no year at all.
- If UVFITS does not say with `SPECSYS` for whom its frequencies are right, the older `VELREF` can say it: `TOPO` for the
  observer. For every other number, `frequency_frame` is empty.
- The ephemeris may not say its frame. CASA takes `APP` then, XRADIO `ICRS`, and `field_frames` is empty.
- If there is no ephemeris, or it does not reach the time, reading `direction` is an error and `field_directions` is NaN.
  Everything else can be read. A damaged ephemeris is an error for all that is known about the fields.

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
- Weights without polarizations are repeated for each of them.

`tv.Group(part.path)` has what lies beside the visibilities: pointings, the weather, calibrations of the system, and
elements of phased arrays. The numbers are as in the file. Those that a file calls `datetime64` or `timedelta64` come as
int64, and `variable.time` says what they count, such as `datetime64[ns]`. Where there is no time, they are the smallest
int64.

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
- UVFITS with a lower sideband, or with left-handed positions of antennas around a centre that is not that of the Earth;
- [storage managers](storage.md) that are hardly used: `Adios2StMan`, `VirtualTaQLColumn`;
- Zarr with other filters than `shuffle`, or with several compressors after another;
- tables whose files have more rows than `table.dat` says, if `table.lock` is empty or lost. casacore often writes
  a new number only there, and does not see these rows itself without it;
- fields that follow an ephemeris and have rates of their own, because CASA leaves the ephemeris out then;
- UVH5 with visibilities that are no complex numbers, with polarizations of their own for each spectral window, or with
  antennas that are not on the Earth.
