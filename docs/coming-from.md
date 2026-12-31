# Coming from another library

The code here runs as a test, and `old` and `new` are the same numbers in each of these examples.

```python
import torch
import torchvisibility as tv
```

## casacore: `casacore.tables`

`tv.open` gives what an observation means, and `tv.Table` gives a table as it is.

```python
from casacore.tables import table

with table("observation.ms", ack=False) as t:
    old = t.getcol("DATA", startrow=100, nrow=50)
new = tv.Table("observation.ms")["DATA"][100:150]
```

| casacore | `t = tv.Table("observation.ms")` |
| --- | --- |
| `t.getcol("UVW")` | `t["UVW"][...]` |
| `t.getcell("DATA", 5)` | `t["DATA"][5]` |
| `t.getcolslice("DATA", [10, 0], [19, 0])`, where the end is part of it | `t["DATA"][:, 10:20, 0:1]` |
| `t.getcolnp("DATA", array)` | `t["DATA"].read(out=array)` |
| `t.nrows()`, `t.colnames()` | `len(t)`, `t.columns` |
| `t.getkeywords()`, `t.getcolkeywords("TIME")` | `t.keywords`, `t["TIME"].keywords` |
| `table("observation.ms::ANTENNA")` | `t.subtable("ANTENNA")` |
| `t.getvarcol("DATA")` | `[t["DATA"][row] for row in range(len(t))]`, if cells have different shapes |

What TaQL does with `query` and `taql`, PyTorch does with the small columns:

```python
with table("observation.ms", ack=False) as t:
    old = t.query("ANTENNA1 == 2 and FIELD_ID != 0").getcol("UVW")
t = tv.Table("observation.ms")
new = t["UVW"][(t["ANTENNA1"][...] == 2) & (t["FIELD_ID"][...] != 0)]
```

An observation has a part for each spectral window and setup of polarizations, where `t.iter("DATA_DESC_ID")` was needed:

```python
with table("observation.ms", ack=False) as t:
    old = t.query("DATA_DESC_ID == 1").getcol("DATA")
new = tv.open("observation.ms").parts[1].read(quantities=["vis"])["vis"]
```

What `flags` has are `FLAG` and `FLAG_ROW` together, and `weights` have a number for each channel.

To write, open it with `t = tv.Table("observation.ms", mode="r+")`:

- `t["DATA"][...] = values` is `t.putcol("DATA", values)`, and `t["DATA"][5] = value` is `t.putcell("DATA", 5, value)`;
- `t.add_column("MODEL_DATA", like="DATA")` is `t.addcols(...)`, without a description of the column;
- `rows = t.add_rows(50)` is `t.addrows(50)`, and `t["DATA"][rows] = values` fills them. All arrays have a shape from the
  start, which is that of the last row if nobody says another one;
- `tv.Table.create("new", {"NAME": tensor})` makes a table.

There is no way to remove rows from a table, or to sort it.

## pyuvdata: `UVData`

UVH5 counts a baseline from its first antenna to the second one, and so does pyuvdata with every format. We do it as
Measurement Sets do, so `vis` and `uvw` have another sign:

```python
from pyuvdata import UVData

uv = UVData.from_file("observation.uvh5")
old = uv.data_array
part = tv.open("observation.uvh5").parts[0]
new = part[...]["vis"].conj()
```

| pyuvdata | `observation = tv.open("observation.uvh5")`, `part = observation.parts[0]` |
| --- | --- |
| `uv.flag_array`, `uv.nsample_array` | `part[...]["flags"]`, `part[...]["weights"]` |
| `uv.uvw_array` | `-part[...]["uvw"]` |
| `uv.time_array`, a Julian Date | `part.read(quantities=["time"])["time"] / 86400 + 2400000.5` |
| `uv.ant_1_array`, a number that the telescope gave | `part.read(quantities=["antenna1"])["antenna1"]`, a place in `observation.antenna_names` |
| `uv.freq_array`, `uv.polarization_array` | `part.frequencies`, `part.polarizations` with names |
| `uv.telescope.antenna_positions`, from the telescope on | `observation.antenna_positions`, from the centre of the Earth on |
| `uv.phase_center_catalog` | `observation.field_names`, `observation.field_directions` |
| `UVData.from_file(path, freq_chans=range(10, 20))` | `part[:, 10:20]` |

`uv.get_data` finds a baseline by the numbers of its antennas. Here, their places in the list of names do the same:

```python
first, second = uv.ant_1_array[0], uv.ant_2_array[0]
old = uv.get_data(first, second, "xx")

numbers = uv.telescope.antenna_numbers.tolist()
row = part.read(quantities=["antenna1", "antenna2"])
wanted = (row["antenna1"] == numbers.index(first)) & (row["antenna2"] == numbers.index(second))
new = part[wanted, :, "XX"]["vis"].conj()
```

## XRADIO: processing sets

```python
from xradio.measurement_set import open_processing_set

xdt = open_processing_set("observation.ps.zarr")
old = next(iter(xdt.values())).ds.VISIBILITY.values
observation = tv.open("observation.ps.zarr")
part = observation.parts[0]
new = part[...]["vis"].view(old.shape)
```

A row is one baseline at one time, and the baselines change fastest. So `view(times, baselines, channels, polarizations)`
gives the shape of XRADIO without a copy, and some times are rows that follow each other:

```python
times, baselines = old.shape[:2]
old = old[3:5]
new = part[3 * baselines : 5 * baselines]["vis"].view(2, *old.shape[1:])
```

| XRADIO | here |
| --- | --- |
| `xdt["name"].ds.VISIBILITY` | `part.read(quantities=["vis"])["vis"]` |
| `xdt["name"].xr_ms.sel(data_group_name="model")` | `part.read(data="model")`, and `part.data` has the names |
| `ds.FLAG` with bits | `tv.Group(part.path)["FLAG"][...]`. `flags` say whether any bit is there |
| `ds.time` with its format and scale | `time`, always in seconds since the Modified Julian Date 0 |
| `xdt["name"]["antenna_xds"]` | `tv.Group(part.path)["antenna_xds"]`, and `observation.antenna_names` for all parts |
| `ds.attrs` | `tv.Group(part.path).attributes` |

Nothing is lazy: a read brings the numbers. What does not fit into memory is read in batches, as the
[guide for training](training.md) shows.
