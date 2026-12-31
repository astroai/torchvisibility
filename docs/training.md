# Training with observations

All code here runs as a test.

```python
import torch
import torchvisibility as tv

observation = tv.open("observation.ms")
part = observation.parts[0]
```

## Batches

A batch is some rows, and a read takes them in any order. `torch.utils.data` does the rest:

```python
class Rows(torch.utils.data.Dataset):
    def __init__(self, part):
        self.part = part

    def __len__(self):
        return len(self.part)

    def __getitems__(self, rows):
        return self.part.read(rows, quantities=["vis", "flags", "uvw"], dtypes={"uvw": "float32"})


loader = torch.utils.data.DataLoader(Rows(part), batch_size=256, shuffle=True, collate_fn=lambda batch: batch)
batch = next(iter(loader))
assert batch["vis"].shape == (256, *part.shape[1:])
```

`__getitems__` with an s gets all numbers of a batch at once, so there is one read for each batch and not one for each
row, which would take about ten times as long.

Rows that follow each other are read quickest. If batches only have to be different, and not each row of them, shuffle
pieces of the file instead of rows:

```python
class Pieces(torch.utils.data.Dataset):
    def __init__(self, part, size):
        self.part, self.size = part, size

    def __len__(self):
        return -(-len(self.part) // self.size)

    def __getitem__(self, i):
        return self.part[i * self.size : (i + 1) * self.size]


loader = torch.utils.data.DataLoader(Pieces(part, 4096), batch_size=None, shuffle=True)
assert sum(len(batch["vis"]) for batch in loader) == len(part)
```

## Several observations and parts

Parts with the same numbers of channels and polarizations go together with `ConcatDataset`:

```python
everything = torch.utils.data.ConcatDataset([Pieces(part, 4096) for part in observation.parts])
loader = torch.utils.data.DataLoader(everything, batch_size=None, shuffle=True)
```

An observation is small in memory, so hundreds of them can be open at the same time.

## Threads or processes

One read uses all processors. For large batches that is all one needs, and `num_workers=0` is right. Processes help when a
batch needs much more work than its read. They open the file themselves, and `threads=1` leaves the other processors
alone:

```python
class Prepared(Pieces):
    def __getitem__(self, i):
        found = self.part.read(slice(i * self.size, (i + 1) * self.size), threads=1)
        found["vis"] = torch.view_as_real(found["vis"]).flatten(2)
        return found


loader = torch.utils.data.DataLoader(Prepared(part, 4096), batch_size=None, num_workers=2, persistent_workers=True)
assert next(iter(loader))["vis"].dtype == torch.float32
```

## The same memory for every batch

`out=` fills tensors that are there already, for example in memory that is shared with other processes:

```python
batch = part[:4096]
for start in range(0, len(part) - 4096, 4096):
    part.read(slice(start, start + 4096), out=batch)
```

## On a GPU

```py
batch = part.read(rows, device="cuda")
```

gives tensors on the GPU. To read the next batch while this one is still on its way, use pinned memory of your own, and not
the same for both:

```py
pinned = {name: value.pin_memory() for name, value in part[:4096].items()}
part.read(rows, out=pinned)
batch = {name: value.to("cuda", non_blocking=True) for name, value in pinned.items()}
```

## One baseline, or one antenna

The small quantities of all rows fit into memory, also for large observations. They say which rows to read:

```python
row = part.read(quantities=["antenna1", "antenna2", "field", "time"])
mine = (row["antenna1"] == 2) & (row["antenna2"] == 8) & (row["field"] == 0)
waterfall = part[mine, :, "RR"]["vis"].abs()  # times, channels
```

[examples/learn_flags.py](../examples/learn_flags.py) trains a network on such pictures.

## JAX

`tv.open(path, "jax")` gives arrays of JAX, on its CPU. `device=` says where else they go: a device of JAX, a name such
as "gpu" or "cuda:1", or a sharding, which gives each device its part of the rows:

```python
import jax

part = tv.open("observation.ms", "jax").parts[0]
batch = part.read(slice(0, 4096), quantities=["vis", "flags"], device=jax.devices()[0])
power = jax.jit(lambda vis, flags: jax.numpy.where(flags, 0, abs(vis) ** 2).sum())(batch["vis"], batch["flags"])
```

Without `jax_enable_x64`, JAX has no numbers of 64 bits, and would lose digits of `uvw` and `time`. That is an error, so
ask for `dtypes={"uvw": "float32"}` if those are enough.

## Compressed files

Zarr and HDF5 pack many rows into one chunk, and all of it has to be unpacked to get one of them. What is unpacked for the
second time stays in memory, up to 256 MB in each process. Give it more if batches are random and there is room:

```python
tv.keep_unpacked(2 << 30)
```

If you make the files yourself, chunks of about one batch are best.
