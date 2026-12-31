# Handoff: torchvisibility

State on 31 December 2026. For whoever goes on with it, a person or an agent. The [README](README.md) says what it does and
how to work on it, and [docs/conventions.md](docs/conventions.md) what the numbers mean.

- **What it is.** Measurement Sets of versions 2 and 4, UVFITS and UVH5 into tensors and back, in Rust, without casacore,
  HDF5 and NumPy. It stands on [bolide](https://github.com/astroai/bolide), on torchzarr for version 4, on torchhdf5 for
  UVH5, and on torchfits 2.0 for UVFITS. `Cargo.toml` has the commits.
- **State.** 1,269 tests pass and 3 are skipped on Linux, with all public observations of `corpus.toml`. It is not on
  PyPI.

## What came at the end of 2026

- Writing: into parts, columns and tables that are there, new tables, new files in all four formats, and observations
  from tensors ([docs/writing.md](docs/writing.md)).
- Nearly all storage managers of casacore ([docs/storage.md](docs/storage.md)), such as Dysco and Sisco. The tables of
  `tests/casacore_engines.zip` come from `tests/casacore_engines.cc`, because python-casacore cannot make them. `tests/lofar.zip` comes from `tests/test_lofar.py` itself, which needs the plugin of
  the LOFAR software for that ([source](https://git.astron.nl/mirror/lofar-astron/LofarStMan)).
- Measurement Sets v2 on servers, gains and phases that one can differentiate
  ([docs/functional.md](docs/functional.md)), and `device=` for JAX.

## Build and test

    python tools/corpus.py                      # 60 public observations, 2.2 GB
    pip install maturin && maturin develop --release && pytest -n 4
    cargo test --release && cargo clippy --all-targets --features torchvisibility/python

## Moving to newer commits

bolide, torchfits, torchhdf5 and torchzarr have to name the same commit of bolide, because a module can only have one.
bolide's own `HANDOFF.md` has the list of who has to move together.

## Open

1. Times and uvw are `float64`, which a GPU of a Mac does not have. `device="mps"` is an error that says so, and
   `dtypes={"uvw": "float32"}` helps for uvw.
2. It has not run on a real GPU or TPU. The tests have several devices of JAX on one processor in their place.
3. Dysco and Sisco are read only, and tables cannot get new rows.
4. The tests need `numba>=0.61`. With the newest NumPy forced, there is no solution for pyuvdata.
