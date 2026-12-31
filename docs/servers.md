# Observations on servers

Observations of every format can stay on a server. `pip install torchvisibility[remote]` adds
[fsspec](https://filesystem-spec.readthedocs.io), which knows how to talk to it. S3 needs `s3fs`, and Google needs `gcsfs`.

```py
import torchvisibility as tv

observation = tv.open("s3://bucket/observation.ps.zarr")
observation = tv.open("https://server/observation.uvh5")
observation = tv.open("gs://bucket/observation.ms")
```

An address has no options. They go into what fsspec makes of it, such as the name of a profile, or `anon=True` for what
everybody may read:

```py
import fsspec

store = fsspec.get_mapper("s3://bucket/observation.ps.zarr", profile="mine", endpoint_url="https://minio.example.org")
observation = tv.open(store)
```

`tv.open` also takes a `UPath` of universal_pathlib, and a store of Zarr. Observations that are open can be pickled, so the
workers of a `DataLoader` can use them.

UVH5 and UVFITS can also be a file that is open in Python, such as `io.BytesIO(everything)`, or what `fsspec.open` gives in a `with`.

## What travels

Only the chunks that a read needs, many at the same time. If a read needs several quantities, it asks for all of them
before it waits for the first one. This is also what makes it quick on servers that take long to answer:

```python
import fsspec
import torchvisibility as tv

observation = tv.open(address)
part = observation.parts[0]
batch = part.read(slice(0, 500), channels=slice(0, 4), quantities=["vis", "flags", "weights", "uvw"])
```

How often one waits for the server until an observation is open, whatever its size is, and for a read:

| format | to open it | for a read |
| --- | --- | --- |
| Measurement Set v4 with a summary | 2 | 1 |
| Measurement Set v2, a folder of about 100 files | 4 to 6 | 1 |
| UVFITS | 2 or 3 | 1 |
| UVH5 | 2 for a small file, up to 10 for others | 1 or 2 |

- `observation.parts[0].read(threads=...)` limits the threads that unpack, and not the questions to the server.
- What has come stays in memory if only a part of it was needed, up to the limit of `tv.keep_unpacked(bytes)`.
- An answer that fails is asked for up to four times. After that, it is an error.

## A summary

A processing set has a small file for each array of each part, so thousands of them. With a summary of all, one answer is
enough to open it. XRADIO writes one, and this adds it to a store that has none:

```py
import zarr

zarr.consolidate_metadata("observation.ps.zarr")
```

## What does not work there

- What is open must not change on the server. Files on a disk have versions, and we would notice; here, nobody could.
- `groups` and `variables` of a `tv.Group` need a summary, or a server that lists its files. Without both they are an
  error, and what has a known name can still be opened by it, as in `group["inner/values"]`.
- The table with an ephemeris has a name that only a list of the files tells. On a server without lists, `direction` is an
  error for the fields that follow one.
- A table that is a selection of rows needs the other table that has them. That has to be on a disk.
- Only a file system that is mounted, such as Lustre, NFS or sshfs, is a disk for us. It can be far away: a read asks ahead
  there as well.
