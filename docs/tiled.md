# How tiled columns of casacore are written

The data, flags and weights of nearly every Measurement Set are written by one of three tiled storage managers. Note 260
of casacore describes tables, and leaves these out. This is what `crates/casatable/src/tiled.rs` relies on. It comes from
files, and from comparing what is read from them with what casacore gives.

## Cubes and tiles

A storage manager puts the cells of its columns together to **hypercubes**. The axes of a cube are those of a cell, and
then the rows. In files, the fastest axis comes first, so `DATA` with 4 polarizations and 64 channels has cubes of the
shape `[4, 64, rows]`. Tensors have it the other way round.

Every cube is cut into **tiles** of one shape, such as `[4, 32, 128]`. Tiles at the end of an axis are written in full,
although a part of them means nothing. They follow each other in the order of the axes, the fastest one first. Tile
`(i, j, k)` of a cube that has `n` and `m` tiles along the first two axes starts at

    offset of the cube + (i + n * (j + m * k)) * bytes of a tile

Several columns can share a manager. Then each tile has all pixels of one column, then all of the next one. The column
with the largest values comes first. Among columns of the same size it is the last one of the hypercolumn first. A
column of booleans takes one bit for a pixel, the lowest bit of a byte first, and every tile begins with a new byte.

## Which rows are where

| manager | cubes | the place of a row |
| --- | --- | --- |
| `TiledColumnStMan` | one for all rows | the row itself |
| `TiledCellStMan` | one for every row | there is no axis for rows |
| `TiledShapeStMan` | one for every shape of a cell | a list of runs in the header |
| `TiledDataStMan` | whatever a program has asked for | a list of chunks in the header |

A run of `TiledShapeStMan` has three numbers: its last row, its cube, and the place of that last row in the cube. The
rows before it count down from there. The first cube is empty, and stands for rows that nobody wrote.

A chunk of `TiledDataStMan` has three numbers as well: its first row, its cube, and the place of that first row on the
last axis of the cube. In all other managers the last axis is the only one for rows. Here a cube such as
`[4, 64, baselines, times]` can have several: the rows go along the first one of them, then along the next.

## Files

The header is `table.fN`, in the format of AipsIO with the order of bytes of the table. It has the names of the files
with tiles (`table.fN_TSM0`, `table.fN_TSM1` and so on), and for every cube its shape, the shape of its tiles, its file
and its offset there. Cubes with a file number of -1 have nothing written.

A column can also be a coordinate of the cubes, such as the frequencies of a cube of visibilities. Its values are in the
header, in a record for each cube: one value for the whole cube, or one for each place on an axis. If that is an axis of
a cell, the cell is the whole list. If it is one for rows, the cell is the value for the place of the row.
