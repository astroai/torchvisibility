# Speed

How long reads take next to other libraries, measured on 25 December 2026 with the versions python-casacore 3.8.1,
arcae 0.5.9, pyuvdata 3.2.4 and xradio 1.4.0. All of them give the same numbers for these questions, which was checked
first. Times are medians, and the libraries took turns.

## Files that the system has in memory

A virtual machine with 4 cores of an Intel Xeon at 2.1 GHz, and `io-harness speed visibilities`. A row says how many
milliseconds a read of vis, flags, weights and uvw takes. One thread, unless the row says otherwise.

| question | torchvisibility | casacore | arcae |
| --- | --- | --- | --- |
| ALMA, all of 75,895 rows × 166 channels × 2 | 74 | 205 | 118 |
| the same with 4 threads | 31 | 198 | 88 |
| 8 of its channels, only vis | 26 | 82 | 42 |
| 1024 random rows of it | 3.5 | 297 | 41 |
| VLA, all of 18,290 rows × 64 channels × 4 | 14 | 43 | 30 |
| VLASS, a part whose 73,536 rows alternate with others | 21 | 41 | 44 |
| SKA-Mid, all of 179,645 rows × 3 channels × 4 | 9.4 | 18 | 30 |
| what is in ALMA: antennas, parts, frequencies | 0.35 | 1.7 | |
| what is in VLASS, which has 12,205 fields | 5.5 | 2.5 | |

| question | torchvisibility | other |
| --- | --- | --- |
| ALMA in version 4, one of 92 partitions, from opening on | 14 | xradio 3,610 |
| UVFITS of the VLA, everything | 1.0 | pyuvdata 32 |
| UVFITS of MWA, everything | 1.2 | pyuvdata 24 |
| UVH5 of HERA, everything | 0.4 | pyuvdata 13 |

Over 29 questions about Measurement Sets, the geometric mean is 4.4 times as fast as casacore. Over the 25 that arcae
can answer, it is 3.2 times as fast as arcae.

Where it is less than twice as fast as casacore: files that are not in memory, because then the disk decides (1.2 to 2.2
times), and VLASS and SKA-Mid with one thread (1.95 and 1.85). It takes longer than casacore to open VLASS, because it
reads the names and directions of all fields, and the question only asks casacore for antennas and parts.

xradio opens all partitions with their coordinates before it reads one, and that takes most of its time.
`torchvisibility` opens the partitions of a processing set with all processors, also when a read may use one thread.

## Files on shared storage

On the Ceph storage of CANFAR, where each answer takes 40 to 60 milliseconds, with 4 cores and nothing in memory.
Seconds from opening to the end (`benchmarks/cold.py`), for everything, or only for the visibilities:

| question | torchvisibility | casacore | arcae | xradio |
| --- | --- | --- | --- | --- |
| Antennae, 200 MB, everything, 1 thread | 0.56 | 0.88 | 1.27 | |
| everything, 4 threads | 0.37 | | 0.65 | |
| visibilities of an eighth of the channels, 1 thread | 0.39 | 0.75 | 0.83 | |
| visibilities of 1000 random rows, 1 thread | 0.29 | 0.58 | 0.93 | |
| the same with 4 threads | 0.29 | | 0.74 | |
| twelve times Antennae, 2.4 GB, an eighth of the channels, 4 threads | 1.1 | | 4.0 | |
| visibilities of 1000 random rows of it, 4 threads | 1.1 | | 8.3 | |
| HL Tau, 2.9 GB, 25 million rows × 4 channels × 2, everything, 4 threads | 3.7 to 6.5 | | 19 | |
| visibilities of one of its channels, 1 thread | 2.5 | 17 | 14 | |
| visibilities of 1000 random rows of it, 1 thread | 1.0 | 11 | 8.3 | |
| Antennae in version 4, all four partitions, 4 threads | 0.83 | | | 2.2 |

A folder that answers each question after 20 milliseconds, and as many at once as one likes, gives the 200 MB of
visibilities of Antennae after 0.28 seconds. That is as long as it takes to ask for all of them at once, and one read
after the other takes 16 seconds.
