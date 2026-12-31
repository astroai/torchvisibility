# Storage managers

A table of casacore says for each column which storage manager has written it. These can be read, and all of them are
compared with casacore in the tests:

| manager | what it is for | written by this library |
| --- | --- | --- |
| `StandardStMan` | nearly all columns with single values | into tables that are there, and in new ones |
| `IncrementalStMan` | values that stay the same for a while | into tables that are there |
| `TiledColumnStMan`, `TiledShapeStMan`, `TiledCellStMan`, `TiledDataStMan` | visibilities, flags, weights ([files](tiled.md)) | into tables that are there, and `TiledShapeStMan` in new ones |
| `DyscoStMan` | visibilities and weights, rounded ([files](dysco.md)) | no |
| `SiscoStMan` | visibilities, packed without a loss | no |
| `AntennaPairStMan`, `UvwStMan`, `StokesIStMan` | antennas, coordinates, and models that only have Stokes I | no |
| `StManAipsIO` | all columns of the oldest tables | no |
| `CompressFloat`, `CompressComplex`, `CompressComplexSD` | a column that has another one as whole numbers | no |
| `ScaledArrayEngine`, `ScaledComplexData`, `MappedArrayEngine` | a column that has another one in another type | no |
| `BitFlagsEngine` | flags that come from the bits of another column | no |
| `ForwardColumnEngine`, `ForwardColumnIndexedRowEngine` | columns of another table | no |

A table can also have the files of all its managers in one, `table.mf`. Those can be read, too.

`Adios2StMan`, `VirtualTaQLColumn` and the managers of LOFAR and ALMA that casacore does not have itself give an error
that names them. So do tables whose files are all in one file of HDF5.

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

## Where casacore gives something else

- `CompressComplexSD` writes one number for everything that is not finite. casacore reads that as a large number, and
  this library as NaN.
- casacore cannot read the coordinates of `UvwStMan` if the last time is not complete. This library can.
- casacore may lose flags when it writes them with `StokesIStMan`. What is in the file is what comes back here.
