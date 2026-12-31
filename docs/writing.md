# Writing

The code here runs as a test.

```python
import torch
import torchvisibility as tv
```

## From one format to another

```python
tv.open("observation.ms").write("observation.uvh5")
```

The ending of the name says which format it is: `.ms`, `.ps.zarr`, `.uvfits` or `.uvh5`. The file gets its name when all
of it is there, so nobody opens half of one. A new file has what an observation and its parts tell. Pointings, the
weather and tables of calibration stay behind.

What a format has no room for is an error that says so:

| format | what it demands |
| --- | --- |
| all | an integration time for each row, and a field. `Part.replace` adds what a file does not have |
| Measurement Set v2, `.ms` | visibilities called `DATA`, `CORRECTED_DATA` or `MODEL_DATA`, with the same flags and weights |
| Measurement Set v4, `.ps.zarr` | channels of one width in each part |
| `.uvh5` | one kind of visibilities (`data=` says which), the same rows in all parts, the same polarizations for all antennas |
| `.uvfits` | the same as UVH5, channels at equal steps, directions in one frame, and times in UTC or TAI |

`Part.select` takes a part that fits.

## A selection, and other numbers

`select` and `replace` give parts that read from the old file, and `write` makes a file of them:

```python
observation = tv.open("observation.ms")
part = observation.parts[0]

row = part.read(quantities=["antenna1", "antenna2"])
some = part.select(row["antenna1"] != row["antenna2"], channels=slice(0, 8))
flags = some[:]["flags"] | (some[:]["vis"].abs() > 100)
cleaned = some.replace({"flags": flags})
observation.with_parts([cleaned]).write("cleaned.ms")
```

## Smaller files

Visibilities are mostly noise, and need no 32 bits. [Dysco](dysco.md) rounds them to a few, as LOFAR and the MWA do, and
casacore reads that:

```python
observation.write("small.ms", compress=tv.Dysco())  # 10 bits for each number, and 12 for weights
```

All parts need the same channels and polarizations. Visibilities that are flagged are gone, and polarizations share the
smallest of their weights. With `add_column`, a single column of a table is rounded:
`table.add_column("MODEL_DATA", like="DATA", compress=tv.Dysco(bits=8))`.

## Into a file that is there

With `mode="r+"`, numbers go into the place of those in the file. This works for Measurement Sets of both versions and for
UVH5, but not for UVFITS:

```python
part = tv.open("cleaned.ms", mode="r+").parts[0]
part[:1000] = {"flags": True}
part.write({"vis": part[:]["vis"] * 0.5})
```

A new column is a matter of tables. `like=` gives it the shape, the type and the unit of another one:

```python
table = tv.Table("cleaned.ms", mode="r+")
table.add_column("MODEL_DATA", like="DATA")  # zeros
table["MODEL_DATA"][:100] = 1 + 0j
tv.open("cleaned.ms").parts[0].read(data="MODEL_DATA")
```

So are new rows. Their numbers are zero until somebody writes them, and their arrays have the shapes of the last row, or those
of the row `like`:

```python
rows = table.add_rows(50, like=0)  # a slice for the new rows
table["DATA"][rows] = torch.ones(50, *table["DATA"].shape(0))
table["TIME"][rows] = table["TIME"][-51] + 8.0
```

`shapes={"DATA": (64, 4)}` gives them other ones, and is needed where a table has no rows yet. Columns of
`IncrementalStMan` have the value of the row before, as with casacore. If something goes wrong, such as a full disk, the
table stays as it was.

casacore and this library wait for each other's locks. [Storage managers](storage.md) says which columns can be written.

## From tensors

A simulation has no file yet. `tv.from_tensors` makes an observation of tensors, which can go on a GPU before:

```python
rows, channels = 3 * 10, 16  # three baselines at ten times
part = {
    "vis": torch.ones(rows, channels, 2, dtype=torch.complex64),
    "uvw": torch.randn(rows, 3, dtype=torch.float64),
    "time": 4.9e9 + 8.0 * torch.arange(10, dtype=torch.float64).repeat_interleave(3),
    "integration_time": torch.full((rows,), 8.0, dtype=torch.float64),
    "antenna1": torch.tensor([0, 0, 1], dtype=torch.int32).repeat(10),
    "antenna2": torch.tensor([1, 2, 2], dtype=torch.int32).repeat(10),
    "field": torch.zeros(rows, dtype=torch.int32),
    "frequencies": 1.4e9 + 1e6 * torch.arange(channels, dtype=torch.float64),
    "channel_widths": torch.full((channels,), 1e6, dtype=torch.float64),
    "polarizations": ["XX", "YY"],
}
simulated = tv.from_tensors(
    [part],
    antenna_names=["A", "B", "C"],
    antenna_positions=6.4e6 * torch.nn.functional.normalize(torch.randn(3, 3, dtype=torch.float64)),
    antenna_diameters=[12.0, 12.0, 12.0],
    field_names=["3C286"],
    field_directions=[[3.539, 0.532]],
    telescope="VLA",
)
simulated.write("simulated.ms")
simulated.write("simulated.ps.zarr")
```

The numbers mean the same as in [everything that is read](conventions.md).
