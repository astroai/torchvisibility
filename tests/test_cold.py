"""Files that are not in memory can come in other ways, as the disk and the memory decide. The numbers are the same."""

import os

import numpy as np
import pytest
import torchvisibility as tv

OBSERVATIONS = [
    "Antennae_North.cal.lsrk.ms",
    "ms4/Antennae_North.cal.lsrk.ps.zarr",
    "rasg/visibility_data/VLA/day2_TDEM0003_10s_norx_1src_1spw.uvfits",
]
QUESTIONS = [
    {},
    {"quantities": ["vis", "time"], "channels": slice(1, None, 3)},
    {"quantities": ["flags"], "channels": slice(5, 20), "polarizations": 1},
]


def forget(path):
    """Ask the system to drop the pages of every file."""
    for file in [path] if path.is_file() else (file for file in path.rglob("*") if file.is_file()):
        handle = os.open(file, os.O_RDONLY)
        os.posix_fadvise(handle, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(handle)


@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="the system has no way to drop pages")
@pytest.mark.parametrize("observation", OBSERVATIONS, indirect=True)
@pytest.mark.parametrize("threads", [1, 4])
def test_the_same_as_from_memory(observation, threads):
    rows = np.random.default_rng(threads).permutation(len(tv.open(observation).parts[0]))
    for question in QUESTIONS:
        for some in [slice(None), slice(100, None, 2), rows[: len(rows) // 3]]:
            forget(observation)
            cold, warm = (
                tv.open(observation, library="numpy").parts[0].read(some, threads=threads, **question) for _ in range(2)
            )
            assert list(cold) == list(warm)
            for quantity, values in cold.items():
                np.testing.assert_array_equal(values, warm[quantity])
