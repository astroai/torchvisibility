# How Dysco stores visibilities

Dysco is a storage manager of casacore that rounds visibilities and weights to a few bits. LOFAR and the MWA use it. The
idea is in [Offringa 2016](https://arxiv.org/abs/1609.02019). The paper leaves the files out, so this page has what
`crates/casatable/src/dysco.rs` relies on. It comes from files that python-casacore 3.8 has written, and from comparing
what is read from them with what casacore gives: the bits are the same.

What is lost was lost when the file was written. Reading adds nothing to that.

## Blocks

`table.fN` has a header, and then blocks of one size. All numbers have their lowest byte first, whatever the table has.

| bytes | in the header |
| --- | --- |
| 4 | where the blocks start |
| 4 | where the headers of the columns start |
| 4 | number of columns |
| 4 | length of the name of the manager, which follows |
| 4, 4, 4 | rows in a block, antennas, bytes of a block |
| 2, 2 | version, 1 and 0 |
| 1, 1 | bits of a number in visibilities, and in weights |
| 1 | distribution: 0 Gaussian, 1 uniform, 2 Student's t, 3 truncated Gaussian |
| 1 | normalization: 0 `AF`, 1 `RF`, 2 `Row` |
| 8, 8 | degrees of freedom of Student's t, and where the truncated Gaussian ends, as `float64` |

A column has a header of its own: the bytes of this header, the bytes of the column in a block, and the number of
antennas, each in 4 bytes. The columns follow each other in every block.

The rows of a block are those of one time, field and spectral window. The first block decides how many there are. A row
is in the block `row / rows in a block`, and the last block has room for rows that the table may not have.

## Visibilities

A column begins with its factors in `float32`. Then it has a number for each row, channel, polarization, and real and
imaginary part, in this order. The numbers take 2, 3, 4, 6, 8, 10, 12 or 16 bits, the lowest bit of a byte first, and
nothing is left free between rows.

| normalization | factors | factor of a visibility |
| --- | --- | --- |
| `AF` | `[channel, polarization]`, then `[polarization, antenna]` | of the channel, and of each of both antennas |
| `RF` | `[channel, polarization]`, then `[row, polarization]` | of the channel, and of the row |
| `Row` | `[row]` | of the row |

`AF` takes the antennas from the columns `ANTENNA1` and `ANTENNA2` of the table.

The largest number of so many bits says that a value is not finite. Each of the others stands for one of `n` values, and
the value `i` is the quantile `(i + 0.5) / n` of the distribution, rounded to `float32`. Two things are not in the
header: the Gaussian and the uniform distribution (from -1 to 1) are `sqrt(3)` times as wide as usual, and the truncated
Gaussian is cut on both sides. The visibility is the product of that value and the factors in `float64`, rounded once.

## Weights

A column of weights has one factor for each block, the largest weight, and then a number for each row and channel. All
polarizations have the same weight. It is `factor * number / (2 ** bits - 1)`.
