# torchvisibility

Reads radio visibilities straight into tensors of PyTorch and JAX, and writes them: Measurement Sets of version 2 and 4,
UVFITS and UVH5. It is written in Rust from the descriptions of the formats, and needs neither casacore, HDF5, dask nor
NumPy.

```python
import torchvisibility as tv

observation = tv.open("observation.ms")  # or .ps.zarr, .uvfits, .uvh5; tv.open(path, "jax") gives arrays of JAX
observation.antenna_names, observation.antenna_positions, observation.field_names
part = observation.parts[0]  # rows with the same frequencies and polarizations
part.shape  # (75895, 166, 2): rows, channels, polarizations
part.frequencies, part.polarizations  # hertz, and ['XX', 'YY']

part[:1000]  # a dict of tensors: vis, flags, weights and uvw
part[[7, 3, 900], 10:20, "XX"]  # rows in any order, ten channels, one polarization
part.read(slice(0, 512), quantities=["vis", "uvw", "time", "antenna1", "antenna2"], dtypes={"uvw": "float32"})
batch = part[:512]
part.read(slice(512, 1024), out=batch)  # into tensors that are there already
part.read(slice(512, 1024), device="cuda")  # to a GPU
part.read(data="CORRECTED_DATA")  # part.data has the names

observation.write("observation.uvh5")  # or .ms, .ps.zarr, .uvfits
```

Whatever the file is, the numbers mean the same: one sign for the phases, metres, seconds and hertz.
`quantities=["direction"]` gives where in the sky the phases are zero for each row, also for planets and other things that
move.
[docs/conventions.md](docs/conventions.md) has the details, and what is refused. It never guesses.

- [Coming from another library](docs/coming-from.md): what casacore, pyuvdata and XRADIO call it, and what it is here
- [Training](docs/training.md): batches, processes, GPUs, JAX
- [Writing](docs/writing.md): new files, smaller ones with Dysco, other numbers in a file, new rows, observations from
  tensors
- [Servers](docs/servers.md): observations that stay in a cloud
- [Phases, gains and polarizations](docs/functional.md): a model of an observation that one can differentiate
- Examples: [an image of the sky](examples/image.py), [a network that finds interference](examples/learn_flags.py), [the
  gains of antennas](examples/calibrate.py) with JAX, and [what is in a file](crates/torchvisibility/examples/summary.rs)
  in Rust

## Training

An observation and its parts can be pickled, and are safe to use from several threads and processes.
[docs/training.md](docs/training.md) has more of this:

```python
import torch


class Batches(torch.utils.data.Dataset):
    def __init__(self, part, size):
        self.part, self.size = part, size

    def __len__(self):
        return -(-len(self.part) // self.size)

    def __getitem__(self, i):
        return self.part[i * self.size : (i + 1) * self.size]


loader = torch.utils.data.DataLoader(Batches(part, 4096), batch_size=None, shuffle=True, num_workers=4)
```

A read uses all processors, or as many as `threads=` says. On a disk or a network that takes a while to answer, it asks
for what comes next before it needs it.

## Files that change

If another program writes to a file during a read, all of it is read again, so that no answer mixes two versions of a
file. There is an error if the changes do not stop, and if another observation has taken the place of the open one. In
Zarr, this holds for each chunk. In the other formats, all quantities of one read are from the same version. A program
that changes something with several writes can leave it half done between them, and nobody else can know that. Only
writes to a mapping of the file, and those past the memory of the system (`O_DIRECT`), can go unnoticed. On macOS and
Windows, so can writes over the old bytes of a file while they are read. A new file in the place of the old one is safe
everywhere. What is missing in a file is an error too, and never zeros.

A file in UVH5 that a program has open to write, or has never closed, is an error, as with h5py.
`tv.open(path, while_written=True)` reads what is in it so far, for example while a correlator still adds rows. An
observation keeps the rows that it had when it was opened, so open it again to see more.

## Servers

Observations of every format can stay where they are:

```py
observation = tv.open("s3://bucket/observation.ps.zarr")  # or https://, gs:// and all others that fsspec knows
observation = tv.open(fsspec.get_mapper("s3://bucket/observation.ps.zarr", profile="mine"))  # with options
```

`pip install torchvisibility[remote]` adds fsspec, and s3fs or gcsfs are for these clouds. Only the parts that a read
needs travel, many at the same time, and ahead of time. What is open must not change there: nobody could notice.

## Tables and stores

What an observation does not show is a level below:

```python
table = tv.Table("observation.ms")  # any table of casacore, also calibration tables and images
table.columns, table.keywords, table.subtables
table["SIGMA"][:100]
table.subtable("SPECTRAL_WINDOW")["NAME"].read()  # a list of str

part = tv.open("observation.ps.zarr").parts[0]
group = tv.Group(part.path)  # a part of a Measurement Set v4, or any other store of Zarr, version 2 or 3
group.groups, group.attributes
group["weather_xds/TEMPERATURE"][...]
```

## Rust

`crates/` has two crates that need no Python:

| crate | what it does |
| --- | --- |
| `torchvisibility` | observations of all formats; the feature `python` adds the module |
| `casatable` | tables of casacore, with [nearly all](docs/storage.md) of its storage managers |

```rust,no_run
use torchvisibility::Observation;

let observation = Observation::open("observation.ms")?;
for part in &observation.parts {
    println!("{} rows, {} channels, {:?}", part.rows, part.channels(), part.polarizations);
}
# Ok::<_, bolide_base::Error>(())
```

`Observation::open_with` has options, and `Observation::open_from` takes anything that has the trait
`bolide_far::Store`, such as a client of a server.

It stands on [bolide](https://github.com/astroai/bolide) (arrays, threads, files on disks and servers, compression), and on
the Rust code of [torchhdf5](https://github.com/astroai/torchhdf5) for UVH5 and of
[torchfits](https://github.com/sfabbro/torchfits) 2.0 for the headers and tables of UVFITS.

## Work on it

    python tools/corpus.py          # fetches 68 public files and those of RASG, 2.1 GB, to $TORCHVISIBILITY_DATA
    python tools/make_ms4.py        # converts them to version 4 with xradio
    python tests/variants_ms4.py SET FOLDER  # writes one of these in all ways that the standard allows
    maturin develop --release
    pytest -n 4                     # compares every table, observation and store with casacore, pyuvdata and zarr-python
    python benchmarks/read.py FILE  # speed, next to other libraries; far.py is for stores on a server, write.py for writing
    cargo test --release && cargo clippy --all-targets --features torchvisibility/python
    cargo run --release --example damage -- 1 60 FILE...  # reads damaged copies for a minute
    python tools/licences.py        # writes LICENSE-CRATES, after Cargo.lock has changed

`Cargo.toml` names one commit each of [bolide](https://github.com/astroai/bolide),
[torchhdf5](https://github.com/astroai/torchhdf5), [torchzarr](https://github.com/astroai/torchzarr) and
[torchfits](https://github.com/sfabbro/torchfits). The last three have to name the same commit of bolide. To change them
together with this library, clone them next to it, and write into `.cargo/config.toml` of the folder that has all five:

```toml
[patch."https://github.com/astroai/bolide"]
bolide-base = { path = "bolide/crates/bolide-base" }
# and the same for bolide-codecs, bolide-far, bolide-gather, bolide-map and bolide-pack

[patch."https://github.com/astroai/torchhdf5"]
torchhdf5 = { path = "torchhdf5" }

[patch."https://github.com/sfabbro/torchfits"]
torchfits = { path = "torchfits/rust/fits" }

[patch."https://github.com/astroai/torchzarr"]
torchzarr = { path = "torchzarr" }
```

With that, cargo takes the commits out of `Cargo.lock`. Leave this change out of what you commit.

[docs/speed.md](docs/speed.md) says how fast it is: on average about 7 times as fast as casacore, 4.5 times as fast
as arcae and 10 times as fast as xradio, and 20 to 30 times as fast as pyuvdata. [docs/tiled.md](docs/tiled.md) and
[docs/dysco.md](docs/dysco.md) describe files of casacore that no other document does, and
[docs/storage.md](docs/storage.md) says which of its storage managers can be read.
