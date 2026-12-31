# Speed

How long reads take next to other libraries, measured from 25 to 27 December 2026 with the versions python-casacore
3.8.1, arcae 0.5.9, pyuvdata 3.2.4 and xradio 1.4.0. All of them give the same numbers for these questions, which was
checked first. Times are medians, and the libraries took turns.

## Files that the system has in memory

A virtual machine with 4 cores of an Intel Xeon at 2.1 GHz, and `io-harness speed visibilities`. A row says how many
milliseconds a read of vis, flags, weights and uvw takes. One thread, unless the row says otherwise.

| question | torchvisibility | casacore | arcae |
| --- | --- | --- | --- |
| ALMA, all of 75,895 rows × 166 channels × 2 | 50 | 272 | 136 |
| the same with 4 threads | 20 | 273 | 104 |
| 8 of its channels, only vis | 5.5 | 125 | 44 |
| 1024 random rows of it | 2.9 | 314 | 44 |
| VLA, all of 18,290 rows × 64 channels × 4 | 11 | 54 | 31 |
| VLASS, a part whose 73,536 rows alternate with others | 9.0 | 37 | 40 |
| SKA-Mid, all of 179,645 rows × 3 channels × 4 | 7.5 | 19 | 31 |
| what is in ALMA: antennas, parts, frequencies | 0.35 | 1.9 | |
| what is in VLASS | 0.88 | 2.9 | |

| question | torchvisibility | other |
| --- | --- | --- |
| ALMA in version 4, one of 92 partitions, from opening on | 36 | xradio 2,360 |
| the same with 4 threads | 14 | xradio 2,800 |
| SKA-Mid in version 4, all of 179,645 rows × 3 channels × 4, from opening on | 9.5 | xradio 53 |
| the same with 4 threads | 4.8 | xradio 47 |
| VLA in version 4, 1024 random rows, from opening on | 1.6 | xradio 101 |
| UVFITS of the VLA, everything | 1.0 | pyuvdata 27 |
| UVFITS of MWA, everything | 1.1 | pyuvdata 22 |
| UVH5 of HERA, everything | 0.4 | pyuvdata 12 |

Over 29 questions about Measurement Sets, the geometric mean is 7.0 times as fast as casacore. Over the 25 that arcae
can answer, it is 4.5 times as fast as arcae. Over 25 questions about version 4, also from disks and servers, it is 9.3
times as fast as xradio, and never less than 2.2 times. Such averages differ by a quarter between machines of the same
kind.

It is less than twice as fast as casacore for files that are not in memory (1.3 to 1.5), because then the disk decides.
All of ALMA takes 298 ms from the disk, and 284 ms if one only reads the files with its tiles and does nothing with
them.

xradio opens all partitions with their coordinates before it reads one, and that takes most of its time.
`torchvisibility` opens the partitions of a processing set with all processors, also when a read may use one thread.

## With 16 threads

A node of CANFAR with 16 cores of an Intel Xeon Platinum 8568Y+ to itself, files in memory, and the same questions of
`io-harness`. casacore always reads with one thread. xradio takes longer with 16 than with one. Milliseconds:

| question | 1 thread | 16 threads | other, 1 thread | other, 16 threads |
| --- | --- | --- | --- | --- |
| ALMA, everything | 68 | 15 | casacore 256 | 261 |
| VLA, everything | 16 | 5.0 | casacore 52 | 62 |
| VLASS, a part whose rows alternate with others | 14 | 13 | casacore 53 | 60 |
| SKA-Mid, everything | 11 | 4.7 | casacore 28 | 31 |
| HL Tau, 2.9 GB, everything | 596 | 316 | casacore 3,180 | 3,200 |
| ALMA in version 4, one of 92 partitions, from opening on | 82 | 21 | xradio 4,420 | 9,560 |
| VLA in version 4, from opening on | 21 | 14 | xradio 269 | 535 |
| the same with shards | 54 | 29 | xradio 537 | 1,370 |
| SKA-Mid in version 4, from opening on | 15 | 7.6 | xradio 90 | 192 |

The geometric mean over all questions there is 6.9 times as fast as casacore (37 questions) and 11.4 times as fast as
xradio (33 questions).

Stores with shards have many small chunks, and often one for each polarization, so their values alternate in the result
every few bytes. Several chunks are unpacked first, and then their values go to the result together, as many at a time as
fit into the cache. Milliseconds for one partition on the same node, from opening on:

| store | 1 thread | 4 | 8 | 16 |
| --- | --- | --- | --- | --- |
| VLA with shards, chunks of 1525 times × 1 baseline × 11 channels × 1 polarization | 75 | 35 | 30 | 27 |
| SKA-Mid with shards, chunks of 16 × 316 × 1 × 1 | 34 | 14 | 12 | 11 |

An array of 184 MB in 16 chunks that Zstandard has compressed takes 173 milliseconds with 4 threads and 50 with 16.

## Small batches

Whoever trains a network reads a few rows after the other. Of a compressed store, that is a small part of a block that
has to be unpacked as a whole, so a block that is unpacked for the second time stays in memory. Milliseconds for all
quantities of 64 random rows, one thread, the mean of an epoch:

| store of version 4 | first epoch | later | without keeping anything |
| --- | --- | --- | --- |
| Antennae, 18,000 rows × 166 channels × 2 | 0.20 | 0.15 | 2.0 |
| LOFAR, 13,875 rows × 15 channels × 4 | 0.08 | 0.05 | 2.3 |

These blocks take up to 256 MB in each process, which `keep_unpacked` changes. If blocks do not fit, reads take
as long as without them.

## Writing

`benchmarks/write.py` on a virtual machine with 4 cores, on 31 December 2026, with xradio 1.4.1 and pyuvdata 3.2.9.
Milliseconds, the best of a few runs, as long as nobody waits for the disk. This library and xradio also read the old
file in this time. pyuvdata has it in memory before:

| from Antennae, 200 MB, to | 1 thread | 4 threads | others |
| --- | --- | --- | --- |
| visibilities in the place of the old ones | 60 | 36 | casacore 100 |
| a new Measurement Set v2 | 240 | 130 | |
| a new Measurement Set v4 | 1,030 | 570 | xradio 3,660 |
| UVH5 | 490 | 220 | pyuvdata 1,130 |
| UVFITS | 410 | 250 | pyuvdata 1,520 |

VLASS, 53 MB in 4 parts, takes 0.3 seconds to version 4, and 20 with xradio.

Reading 400 MB of visibilities that casacore has packed with Sisco takes 3.3 seconds with one thread and 1.0 with 4.
casacore needs 3.9.

## Files on a quick disk

Seconds from opening to the end on a disk of a node of CANFAR that gives up to 6 GB/s, with nothing in memory
(`benchmarks/cold.py`, the median of 5 turns, each in a new process):

| question | torchvisibility | casacore | arcae | xradio |
| --- | --- | --- | --- | --- |
| Antennae, 200 MB, everything, 1 thread | 0.075 | 0.21 | 0.35 | |
| everything, 4 threads | 0.052 | | 0.23 | |
| visibilities of an eighth of the channels, 1 thread | 0.045 | 0.20 | 0.16 | |
| visibilities of 1000 random rows, 1 thread | 0.018 | 0.079 | 0.15 | |
| twelve times Antennae, 2.4 GB, everything, 1 thread | 1.3 | 3.0 | 4.1 | |
| everything, 4 threads | 0.64 | | 2.0 | |
| an eighth of the channels, 1 thread | 0.12 | 1.5 | 0.98 | |
| 1000 random rows, 1 thread | 0.060 | 0.92 | 1.2 | |
| Antennae in version 4, everything, 4 threads | 0.10 | | | 1.3 |
| visibilities of an eighth of the channels, 4 threads | 0.075 | | | 0.91 |
| visibilities of 1000 random rows, 4 threads | 0.023 | | | 0.64 |
| UVFITS of MWA a hundred times, 310 MB, everything, 1 thread | 0.17 | | | |

A disk like this gives a byte in less time than a processor needs to bring it to the memory of the system and to copy it
from there. So large reads go straight from the disk to the result, as long as that takes less time. Then nothing stays
in memory, and the same read needs the disk again. Once a process has lost more time with that than it takes to bring
the bytes to the memory of the system, they go there.

## Files on shared storage

On the Ceph storage of CANFAR, where one answer takes 20 to 60 milliseconds, with 4 cores and nothing in memory. Seconds
from opening to the end (`benchmarks/cold.py`, the median of 3 to 7 turns), for everything or only for the visibilities:

| question | torchvisibility | casacore | arcae | xradio |
| --- | --- | --- | --- | --- |
| Antennae, 200 MB, everything, 1 thread | 0.43 | 0.94 | 0.92 | |
| everything, 4 threads | 0.39 | | 0.67 | |
| visibilities of an eighth of the channels, 1 thread | 0.28 | 0.76 | 0.86 | |
| visibilities of 1000 random rows, 1 thread | 0.31 | 0.65 | 0.73 | |
| the same with 4 threads | 0.29 | | 0.68 | |
| twelve times Antennae, 2.4 GB, an eighth of the channels, 4 threads | 0.99 | | 3.9 | |
| visibilities of 1000 random rows of it, 4 threads | 0.97 | | 7.5 | |
| HL Tau, 2.9 GB, 25 million rows × 4 channels × 2, everything, 4 threads | 4.1 | | 17 | |
| visibilities of one of its channels, 1 thread | 2.1 | 13 | 11 | |
| visibilities of 1000 random rows of it, 1 thread | 1.1 | 9.9 | 7.2 | |
| Antennae in version 4, all four partitions, 4 threads | 0.61 | | | 2.1 |
| visibilities of an eighth of the channels, 4 threads | 0.43 | | | 1.4 |
| visibilities of 1000 random rows, 4 threads | 0.26 | | | 1.1 |

Other programs use the same storage, so the same read can take twice as long an hour later. The libraries take turns for
this reason.

A folder that answers each question after 20 milliseconds, and as many at once as one likes, gives the 200 MB of
visibilities of Antennae after 0.28 seconds. That is as long as it takes to ask for all of them at once, and one read
after the other takes 16 seconds.

## Stores on a server

Measurement Sets of version 4 from a web server on the same machine that takes 30 milliseconds for each answer, as a
store of a cloud does (`benchmarks/far.py`, the median of 5 turns). Seconds next to xarray 2026.12.0 with zarr-python
3.5.0:

| question | torchvisibility | xarray |
| --- | --- | --- |
| VLASS, 20 partitions: open | 0.35 | 11.2 |
| all of its 55 MB | 0.79 | 3.4 |
| VLA, 2 partitions: open | 0.09 | 1.3 |
| all of its 116 MB | 0.14 | 0.45 |
| Antennae, 4 partitions: open | 0.09 | 1.8 |
| all of its 344 MB | 0.37 | 1.1 |

The same server with files of UVH5, next to h5py 3.16.0 with fsspec 2026.9.0:

| question | torchvisibility | h5py |
| --- | --- | --- |
| 113 MB, not compressed: open | 0.11 | 0.41 |
| all visibilities, flags, weights, `uvw` and times | 0.20 | 0.56 |
| 18 MB, compressed: open | 0.07 | 0.04 |
| the same quantities | 0.14 | 0.73 |

fsspec reads 5 MB ahead for h5py, which has everything about the smaller file in it.

Opening an observation takes a few rounds of questions, no matter how many partitions it has, and also with one
processor. The network of a real cloud is slower than this one, and then it decides how long the numbers themselves
take.
