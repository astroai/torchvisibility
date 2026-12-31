//! StManAipsIO: all columns in one object of AipsIO, which is read as a whole. It was the first storage manager of
//! casacore, and small tables from before 2000 have it.

use std::sync::Arc;

use bolide_base::Result;
use bolide_gather::{Encoding, Goal, scatter};

use crate::aips::AipsIo;
use crate::arrays::ArrayFile;
use crate::cells::{Rows, Section, volume};
use crate::description::ColumnDescription;
use crate::error::{damaged, unsupported};
use crate::manager::{Context, Lazy, StorageManager, encoding, other_shape};
use crate::record::DataType;
use crate::table::Table;

/// An offset that takes 64 bits comes after this one.
const LONG: u32 = (2 << 30) + 1;

enum Content {
    /// Values in the file. Each part has its first row and its first byte.
    Numbers(Vec<(u64, usize)>),
    Strings(Vec<Vec<String>>),
    /// Where the arrays start in another file. One that starts at 0 is not there.
    Arrays(Vec<u64>),
}

struct Column {
    dtype: DataType,
    /// The shape of cells that are in this file. A scalar has no axes.
    shape: Vec<usize>,
    content: Content,
}

pub(crate) struct Whole {
    context: Context,
    bytes: Vec<u8>,
    rows: u64,
    columns: Vec<Column>,
    arrays: Lazy<ArrayFile>,
}

impl Whole {
    pub fn open(context: Context, columns: &[Arc<ColumnDescription>]) -> Result<Whole> {
        // Whatever the table says, these files have the highest byte first.
        let context = Context {
            is_big: true,
            ..context
        };
        let source = context.open("")?;
        let bytes = source.read_range(0..source.size())?;
        let mut io = AipsIo::new(&bytes, context.is_big);
        let object = io.start("StManAipsIO")?;
        if object.version > 1 {
            io.string()?; // the name of this manager
        }
        io.u32()?; // its number
        io.u32()?; // the number of files that it once had
        let (rows, n) = (io.u32()?, io.u32()? as usize);
        if n != columns.len() {
            return Err(damaged!("it has {n} columns, but the table gives it {}", columns.len()));
        }
        for column in columns {
            let code = io.i32()?;
            if code != column.dtype.code() {
                return Err(damaged!("the column {} has the type {code} there", column.name));
            }
        }
        let read = |column: &Arc<ColumnDescription>| Column::read(&mut io, column, rows, context.is_big);
        let described = columns.iter().map(read).collect::<Result<_>>()?;
        io.end(object)?;
        Ok(Whole {
            rows: rows.into(),
            columns: described,
            arrays: Lazy::default(),
            context,
            bytes,
        })
    }

    fn arrays(&self) -> Result<Arc<ArrayFile>> {
        self.arrays.get(|| ArrayFile::open(&self.context, "i"))
    }
}

impl Column {
    fn read(io: &mut AipsIo, column: &ColumnDescription, rows: u32, is_big: bool) -> Result<Column> {
        // Arrays have an object around that of the other columns.
        let is_direct = column.is_array && column.is_direct;
        let outer = match (column.is_array, is_direct) {
            (false, _) => None,
            (true, true) => Some(io.start("StManColumnArrayAipsIO")?),
            (true, false) => Some(io.start("StManColumnIndArrayAipsIO")?),
        };
        let is_first_version = outer.as_ref().is_some_and(|outer| outer.version == 1);
        if is_direct && is_first_version {
            io.u32()?; // the type
            io.position_object()?;
            io.u32()?; // the number of values
        } else if column.is_array && !is_direct {
            io.i32()?; // the type
            io.u32()?; // which of the columns with other files it is
            if is_first_version {
                return Err(unsupported!("StManAipsIO has a file for each column, as before 1996"));
            }
        }
        let shape = match (is_direct, &column.shape) {
            (true, Some(shape)) => shape.clone(),
            (true, None) => return Err(damaged!("the column {} has no shape", column.name)),
            _ => Vec::new(),
        };
        let cell = volume(&shape)?;
        let mut content = match column.dtype {
            _ if column.is_array && !is_direct => Content::Arrays(Vec::new()),
            DataType::String => Content::Strings(Vec::new()),
            _ => Content::Numbers(Vec::new()),
        };
        let inner = io.start("StManColumnAipsIO")?;
        let found = io.u32()?;
        if found != rows {
            return Err(damaged!(
                "the column {} has {found} rows, and the others {rows}",
                column.name
            ));
        }
        let mut done = 0;
        while done < rows {
            let n = match io.u32()? {
                0 => rows - done,
                n if n <= rows - done => n,
                n => return Err(damaged!("the column {} has {n} rows too many", column.name)),
            };
            let first = done;
            done += n;
            let n = n as usize;
            if let Content::Arrays(starts) = &mut content {
                for start in io.list(n, 4, |io| match io.u32()? {
                    LONG => io.u64(),
                    start => Ok(start.into()),
                })? {
                    starts.push(start);
                }
                continue;
            }
            // How many values there are in the part, which is known already.
            if !(is_direct && is_first_version) {
                io.u32()?;
            }
            let counted = is_direct && is_first_version;
            match &mut content {
                Content::Strings(strings) => {
                    for _ in 0..n {
                        if counted {
                            io.u32()?;
                        }
                        strings.push(io.list(cell, 4, AipsIo::string)?);
                    }
                }
                Content::Numbers(parts) => {
                    // With a count in front of each cell, a cell is a part.
                    let (pieces, values) = if counted { (n, cell) } else { (1, n) };
                    for i in 0..pieces {
                        if counted {
                            io.u32()?;
                        }
                        parts.push((u64::from(first) + i as u64, io.at()));
                        let bytes = match encoding(column.dtype, is_big)? {
                            // Bits of the next cell begin with a new byte, but those of scalars do not.
                            Encoding::Bits if counted => Some(cell.div_ceil(8)),
                            Encoding::Bits if is_direct => cell.div_ceil(8).checked_mul(n),
                            Encoding::Bits => Some(n.div_ceil(8)),
                            encoding if counted => values.checked_mul(encoding.size()),
                            encoding => cell.checked_mul(n).and_then(|n| n.checked_mul(encoding.size())),
                        };
                        io.take(bytes.ok_or_else(|| damaged!("no file can have so many values"))?)?;
                    }
                }
                Content::Arrays(_) => unreachable!("these are done already"),
            }
        }
        io.end(inner)?;
        if let Some(outer) = outer {
            io.end(outer)?;
        }
        Ok(Column {
            dtype: column.dtype,
            shape,
            content,
        })
    }
}

impl StorageManager for Whole {
    fn rows(&self) -> Option<u64> {
        Some(self.rows)
    }

    fn shape(&self, _table: &Table, column: usize, row: u64) -> Result<Option<Vec<usize>>> {
        let column = &self.columns[column];
        let Content::Arrays(starts) = &column.content else {
            return Ok(Some(column.shape.clone()));
        };
        match starts.get(row as usize) {
            Some(0) => Ok(None),
            Some(&start) => Ok(Some(self.arrays()?.shape(start, column.dtype)?)),
            None => Err(damaged!("the file has no row {row}")),
        }
    }

    fn read(&self, _table: &Table, column: usize, rows: &Rows, section: &Section, goal: Goal) -> Result<()> {
        let column = &self.columns[column];
        let Some(out) = goal.memory() else { return Ok(()) };
        rows.check(self.rows)
            .map_err(|_| damaged!("the file has only {} rows", self.rows))?;
        let encoding = encoding(column.dtype, self.context.is_big)?;
        let parts = match &column.content {
            Content::Arrays(starts) => {
                let starts: Vec<u64> = (0..rows.len()).map(|i| starts[rows.get(i) as usize]).collect();
                return self.arrays()?.read(|i| rows.get(i), &starts, encoding, section, out);
            }
            Content::Strings(_) => return Err(unsupported!("strings are no numbers")),
            Content::Numbers(parts) => parts,
        };
        if section.shape != column.shape {
            return Err(other_shape(rows.get(0), &column.shape, &section.shape));
        }
        let cell = volume(&column.shape)? as u64;
        let mut to = 0;
        for (mut row, mut n) in rows.runs() {
            while n > 0 {
                let part = parts.partition_point(|&(first, _)| first <= row) - 1;
                let (first, start) = parts[part];
                let end = parts.get(part + 1).map_or(self.rows, |next| next.0);
                // Bits of cells that are arrays begin with a byte each.
                let alone = encoding == Encoding::Bits && !column.shape.is_empty();
                let count = if alone { 1 } else { n.min((end - row) as usize) };
                let block = match alone {
                    true => section.block(start as u64 + (row - first) * cell.div_ceil(8), 0, to, 1),
                    false => section.block(start as u64, (row - first) * cell, to, count),
                };
                scatter(&self.bytes, 0, &block, encoding, out)?;
                (row, n, to) = (row + count as u64, n - count, to + count * section.len());
            }
        }
        Ok(())
    }

    fn strings(&self, _table: &Table, column: usize, rows: &Rows) -> Result<Vec<Vec<String>>> {
        rows.check(self.rows)
            .map_err(|_| damaged!("the file has only {} rows", self.rows))?;
        let rows = (0..rows.len()).map(|i| rows.get(i));
        match &self.columns[column].content {
            Content::Strings(strings) => Ok(rows.map(|row| strings[row as usize].clone()).collect()),
            Content::Arrays(starts) => {
                let arrays = self.arrays()?;
                let strings = rows.map(|row| match starts[row as usize] {
                    0 => Err(damaged!("row {row} has no value")),
                    start => arrays.strings(start),
                });
                strings.collect()
            }
            Content::Numbers(_) => Err(unsupported!("numbers are no strings")),
        }
    }

    fn rows_together(&self, _table: &Table, _column: usize) -> u64 {
        1
    }
}
