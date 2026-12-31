# Storage managers

A table of casacore says for each column which storage manager has written it. These can be read, and all of them are
compared with casacore in the tests:

| manager | what it is for | written by this library |
| --- | --- | --- |
| `StandardStMan` | nearly all columns with single values | into tables that are there, and in new ones |
| `IncrementalStMan` | values that stay the same for a while | into tables that are there |
| `TiledColumnStMan`, `TiledShapeStMan`, `TiledCellStMan`, `TiledDataStMan` | visibilities, flags, weights ([files](tiled.md)) | into tables that are there, and `TiledShapeStMan` in new ones |
| `DyscoStMan` | visibilities and weights, rounded ([files](dysco.md)) | into tables that are there, and in new ones with [`compress=`](writing.md#smaller-files) |
| `SiscoStMan` | visibilities, packed without a loss | no |
| `AntennaPairStMan`, `UvwStMan`, `StokesIStMan` | antennas, coordinates, and models that only have Stokes I | no |
| `StManAipsIO` | all columns of the oldest tables | no |
| `LofarStMan` | raw files of LOFAR's correlator, all columns but `UVW` ([below](#raw-files-of-lofar)) | visibilities into tables that are there |
| `CompressFloat`, `CompressComplex`, `CompressComplexSD` | a column that has another one as whole numbers | no |
| `ScaledArrayEngine`, `ScaledComplexData`, `MappedArrayEngine` | a column that has another one in another type | no |
| `BitFlagsEngine` | flags that come from the bits of another column | no |
| `ForwardColumnEngine`, `ForwardColumnIndexedRowEngine` | columns of another table | no |

A table can have new rows if all of its managers are in the first four lines, without `TiledDataStMan`, or make their
column from another one, as those from `CompressFloat` to `BitFlagsEngine` do. Any other one gives an error, and the table
stays as it is.

A table can also have the files of all its managers in one, `table.mf`. Those can be read, too.

`Adios2StMan`, `VirtualTaQLColumn` and the manager of ALMA that casacore does not have itself give an error that names them. So do tables whose files are all in one file of HDF5.

## Sisco

Every row depends on the earlier ones with the same antennas, field and `DATA_DESC_ID`. So a single row takes as long as
all rows before it, but whoever goes through the rows in their order pays only once: a column remembers where it was, at
four places. To train on batches in a random order, copy the visibilities to another format first:

```python
import torchvisibility as tv

tv.open("observation.ms").write("observation.zarr")
```

Antennas that change their number of channels from one time to the next are an error, because casacore has no rule for
what comes then.

## Raw files of LOFAR

The correlator writes `LofarStMan`, and casacore reads that only with the plugin of the LOFAR software. Here it needs no
plugin, and also works while the correlator still writes: a table has the times that are complete when it is opened.

There is no `uvw` in these files. The plugin works it out for every read, from the positions of the stations and from tables
of how the earth turns. This library does not do that: `Part.quantities` has no `uvw`, and `Table` gives an error for that
column. Everything else is the same as with the plugin.

## Where casacore gives something else

- `CompressComplexSD` writes one number for everything that is not finite. casacore reads that as a large number, and
  this library as NaN.
- casacore cannot read the coordinates of `UvwStMan` if the last time is not complete. This library can.
- casacore may lose flags when it writes them with `StokesIStMan`. What is in the file is what comes back here.
