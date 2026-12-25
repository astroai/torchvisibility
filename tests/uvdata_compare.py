"""Compares observations with what pyuvdata reads from the same files."""

import warnings

import numpy as np
import torchvisibility as tv
from pyuvdata import UVData

# The numbers that pyuvdata has for polarizations.
NAMES = {1: "I", 2: "Q", 3: "U", 4: "V", -1: "RR", -2: "LL", -3: "RL", -4: "LR", -5: "XX", -6: "YY", -7: "XY", -8: "YX"}


def read(path, **options):
    data = UVData()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data.read(path, run_check=False, fix_old_proj=False, **options)
    return data


def assert_same_observation(path, is_turned=True, **options):
    """pyuvdata counts baselines from the first antenna to the second, and we do it the other way round, like CASA.

    `is_turned` says whether it has changed the signs that are in the file to get there.
    """
    ours, theirs = tv.open(path, library="numpy"), read(path, **options)
    telescope = theirs.telescope
    centre = np.array([telescope.location.geocentric[i].to_value("m") for i in range(3)])
    assert ours.antenna_names == [name.split("\0")[0].strip() for name in telescope.antenna_names]
    np.testing.assert_allclose(ours.antenna_positions, telescope.antenna_positions + centre, atol=1e-6)
    numbers = {number: i for i, number in enumerate(telescope.antenna_numbers.tolist())}
    first = 0
    for part in ours.parts:
        channels = slice(first, first + part.shape[1])
        first = channels.stop
        np.testing.assert_allclose(part.frequencies, theirs.freq_array[channels], rtol=1e-12, atol=1)
        np.testing.assert_allclose(abs(part.channel_widths), theirs.channel_width[channels], rtol=1e-6)
        assert part.polarizations == [NAMES[number] for number in theirs.polarization_array.tolist()]
        found = part.read(quantities=part.quantities)
        np.testing.assert_array_equal(found["vis"], theirs.data_array[:, channels].conj())
        np.testing.assert_array_equal(found["flags"], theirs.flag_array[:, channels])
        np.testing.assert_array_equal(found["weights"], theirs.nsample_array[:, channels])
        np.testing.assert_allclose(found["uvw"], -theirs.uvw_array, rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(found["time"], (theirs.time_array - 2400000.5) * 86400, rtol=0, atol=1e-4)
        if "integration_time" in found:
            np.testing.assert_allclose(found["integration_time"], theirs.integration_time)
        assert found["antenna1"].tolist() == [numbers[number] for number in theirs.ant_1_array.tolist()]
        assert found["antenna2"].tolist() == [numbers[number] for number in theirs.ant_2_array.tolist()]
    assert first == theirs.Nfreqs


def assert_same_sections(part, times=25):
    """Any part of the rows, channels and polarizations is the same as from the whole."""
    random, shape = np.random.default_rng(1), part.shape
    whole = part.read(quantities=part.quantities, library="numpy")

    def some_slice(length):
        a, b = np.sort(random.integers(0, length + 1, 2)).tolist()
        return slice(a, b, int(random.integers(1, 4)))

    for i in range(times):
        rows = random.integers(0, shape[0], 40) if i % 3 == 0 else some_slice(shape[0])
        key = (rows, some_slice(shape[1]), some_slice(shape[2]) if i % 2 else slice(None))
        found = part.read(*key, quantities=part.quantities, library="numpy", threads=1 + i % 4)
        for name, value in found.items():
            np.testing.assert_array_equal(value, whole[name][key if value.ndim == 3 else rows], err_msg=f"{name} {key}")
