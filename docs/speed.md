# Speed

How long reads take next to other libraries, measured on 25 and 26 December 2026 with the versions python-casacore
3.8.1, arcae 0.5.9, pyuvdata 3.2.4 and xradio 1.4.0. All of them give the same numbers for these questions, which was
checked first. Times are medians, and the libraries took turns.

## Files that the system has in memory

A virtual machine with 4 cores of an Intel Xeon at 2.1 GHz, and `io-harness speed visibilities`. A row says how many
milliseconds a read of vis, flags, weights and uvw takes. One thread, unless the row says otherwise.

| question | torchvisibility | casacore | arcae |
| --- | --- | --- | --- |
| ALMA, all of 75,895 rows × 166 channels × 2 | 73 | 219 | 124 |
| the same with 4 threads | 25 | 212 | 73 |
| 8 of its channels, only vis | 24 | 94 | 43 |
| 1024 random rows of it | 3.4 | 302 | 42 |
| VLA, all of 18,290 rows × 64 channels × 4 | 11 | 44 | 27 |
| VLASS, a part whose 73,536 rows alternate with others | 13 | 35 | 37 |
| SKA-Mid, all of 179,645 rows × 3 channels × 4 | 10 | 18 | 29 |
| what is in ALMA: antennas, parts, frequencies | 0.31 | 1.7 | |
| what is in VLASS | 0.76 | 2.5 | |

| question | torchvisibility | other |
| --- | --- | --- |
| ALMA in version 4, one of 92 partitions, from opening on | 34 | xradio 2,710 |
| the same with 4 threads | 14 | xradio 3,160 |
| UVFITS of the VLA, everything | 1.0 | pyuvdata 27 |
| UVFITS of MWA, everything | 1.1 | pyuvdata 22 |
| UVH5 of HERA, everything | 0.4 | pyuvdata 12 |

Over 29 questions about Measurement Sets, the geometric mean is 5.2 times as fast as casacore. Over the 25 that arcae
can answer, it is 3.2 times as fast as arcae. Such averages differ by a quarter between machines of the same kind.

It is less than twice as fast as casacore for all of SKA-Mid and of LOFAR with one thread (1.7 and 1.96), and for files
that are not in memory (1.2 to 1.6), because then the disk decides. All of ALMA takes 298 ms from the disk, and 284 ms
if one only reads the files with its tiles and does nothing with them.

xradio opens all partitions with their coordinates before it reads one, and that takes most of its time.
`torchvisibility` opens the partitions of a processing set with all processors, also when a read may use one thread.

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

## Files on a quick disk

Bytes from a disk usually go to the page cache of the system first, and from there to the result. A disk that gives
several gigabytes in a second is quicker than that. When it is, and much of a file is wanted that is not in memory, the
bytes go past the page cache. Seconds from opening to the end on a disk of a node of CANFAR that gives 5.7 GB/s, with
nothing in memory (`benchmarks/cold.py`, the median of 5 turns):

| question | torchvisibility | casacore | arcae | xradio |
| --- | --- | --- | --- | --- |
| Antennae, 200 MB, everything, 1 thread | 0.113 | 0.293 | 0.321 | |
| everything, 4 threads | 0.050 | | 0.203 | |
| visibilities of an eighth of the channels, 1 thread | 0.042 | 0.262 | 0.158 | |
| visibilities of 1000 random rows, 1 thread | 0.032 | 0.116 | 0.143 | |
| twelve times Antennae, 2.4 GB, everything, 1 thread | 1.4 | 3.1 | 4.2 | |
| everything, 4 threads | 0.67 | | 1.9 | |
| an eighth of the channels, 1 thread | 0.16 | 1.4 | 0.92 | |
| 1000 random rows, 1 thread | 0.066 | 0.97 | 1.1 | |
| Antennae in version 4, everything, 4 threads | 0.099 | | | 1.2 |
| visibilities of an eighth of the channels, 4 threads | 0.079 | | | 0.84 |
| visibilities of 1000 random rows, 4 threads | 0.021 | | | 0.66 |
| UVFITS of MWA a hundred times, 310 MB, everything, 1 thread | 0.17 | | | |

## Files on shared storage

On the Ceph storage of CANFAR, where one answer takes 20 to 60 milliseconds, with 4 cores and nothing in memory. Seconds
from opening to the end (`benchmarks/cold.py`, the median of 3 to 7 turns), for everything, or only for the visibilities:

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
