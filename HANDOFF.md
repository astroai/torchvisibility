# Handoff: torchvisibility

State on 29 December 2026. For whoever goes on with it, a person or an agent. The [README](README.md) says what it does and
how to work on it, and [docs/conventions.md](docs/conventions.md) what the numbers mean.

- **What it is.** Measurement Sets of versions 2 and 4, UVFITS and UVH5 into tensors, in Rust, without casacore, HDF5 and
  NumPy. It stands on [bolide](https://github.com/astroai/bolide) at `8983c4bd`, on torchhdf5 at `bd695b2f` for UVH5, and
  on torchfits at `8eddc0d0` for UVFITS.
- **State.** 806 tests pass and 3 are skipped, on Linux, on a cluster's own disk and on its shared one. It is 7.4 times as
  fast as casacore and 12.4 times as fast as xradio on 16 cores. It is private, and not on PyPI.

## The branch `torchzarr`

It takes the reader of Zarr from [torchzarr](https://github.com/astroai/torchzarr) in place of its own copy, three commits
on top of `main`. It was held back until torchzarr was on GitHub, which it is now, at the commit that the branch names. Run
`pytest -n 4` with it, and merge it.

## Build and test

    export CARGO_NET_GIT_FETCH_WITH_CLI=true    # bolide, torchhdf5 and torchzarr are private
    python tools/corpus.py                      # 49 public observations, 2 GB
    pip install maturin && maturin develop --release && pytest -n 4
    cargo test --release && cargo clippy --all-targets --features torchvisibility/python

## Open

1. Merge `torchzarr`, see above.
2. Move to the newest commits of torchhdf5 and torchfits. All of them have to name the same commit of bolide, because a
   module can only have one. bolide's own `HANDOFF.md` has the list of who has to move together.
3. It has not run on a Mac or on ARM.
4. The tests need `numba>=0.61`. With the newest NumPy forced, there is no solution for pyuvdata.
