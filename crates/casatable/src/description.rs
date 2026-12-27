//! `table.dat`: the columns of a table, their keywords, and which storage manager has which column.

use std::sync::Arc;

use bolide_base::Result;

use crate::aips::AipsIo;
use crate::error::{damaged, unsupported};
use crate::record::{DataType, Record};

/// What a table says about a column.
#[derive(Clone, Debug)]
pub struct ColumnDescription {
    pub name: String,
    pub comment: String,
    pub dtype: DataType,
    pub is_array: bool,
    /// The number of axes that a cell has, if that is fixed.
    pub ndim: Option<usize>,
    /// The shape that every cell has, if that is fixed, with the slowest axis first.
    pub shape: Option<Vec<usize>>,
    pub keywords: Record,
    /// Cells are where the row is, and not in another file.
    pub(crate) is_direct: bool,
    /// Strings have this many bytes, or any number if it is 0.
    pub(crate) max_length: usize,
}

pub(crate) struct Manager {
    pub kind: String,
    /// Its files are called `table.f` and this number.
    pub number: u32,
    /// What it wrote into `table.dat`.
    pub notes: Vec<u8>,
    /// The places of its columns in the table.
    pub columns: Vec<usize>,
}

pub(crate) struct Plain {
    pub rows: u64,
    pub is_big: bool,
    pub columns: Vec<Arc<ColumnDescription>>,
    pub keywords: Record,
    /// Which columns are in the same tiles.
    pub hypercolumns: Record,
    pub managers: Vec<Manager>,
}

pub(crate) struct Reference {
    pub parent: String,
    /// The names of the columns here, and in the parent.
    pub names: Vec<(String, String)>,
    pub rows: Vec<u64>,
}

pub(crate) enum TableFile {
    Plain(Plain),
    /// Some rows and columns of another table.
    Reference(Reference),
    /// Several tables in a row, by their names, and the names of the subtables that are concatenated as well.
    Concatenated(Vec<String>, Vec<String>),
}

impl TableFile {
    pub fn read(bytes: &[u8]) -> Result<TableFile> {
        let mut io = AipsIo::new(bytes, true);
        let object = io.start("Table")?;
        if !(1..=3).contains(&object.version) {
            return Err(unsupported!("table.dat has version {}", object.version));
        }
        let rows = if object.version > 2 {
            io.u64()?
        } else {
            io.u32()?.into()
        };
        let is_big = io.u32()? == 0;
        let table = match io.string()?.as_str() {
            "PlainTable" => TableFile::Plain(plain(&mut io, object.version, rows, is_big)?),
            "RefTable" => TableFile::Reference(reference(&mut io)?),
            "ConcatTable" => concatenated(&mut io)?,
            kind => return Err(unsupported!("a table of the kind {kind:?}")),
        };
        io.end(object)?;
        Ok(table)
    }
}

/// The number of rows when somebody last wrote, if `table.lock` tells it. `table.dat` can be older, and even say that
/// there are none, if that program did not close the table.
pub(crate) fn rows_in_lock(lock: &[u8]) -> Result<Option<u64>> {
    // In front of it is a list of processes that wait. Before anybody has written, there is nothing else.
    const INFO: usize = 260;
    if lock.is_empty() || lock.len() == INFO {
        return Ok(None);
    }
    let cut = || damaged!("table.lock is cut off, which says how many rows there are");
    let (length, info) = lock.get(INFO..).and_then(<[u8]>::split_first_chunk).ok_or_else(cut)?;
    let info = info.get(..u32::from_be_bytes(*length) as usize).ok_or_else(cut)?;
    if info.is_empty() {
        return Ok(None);
    }
    let mut io = AipsIo::new(info, true);
    let rows = match io.start("sync")?.version {
        1 => io.u32()?.into(),
        2 => io.u64()?,
        version => return Err(unsupported!("table.lock has the version {version}")),
    };
    Ok((rows > 0).then_some(rows))
}

fn plain(io: &mut AipsIo, version: u32, rows: u64, is_big: bool) -> Result<Plain> {
    let object = io.start("TableDesc")?;
    for _ in ["name", "version", "comment"] {
        io.string()?;
    }
    let mut keywords = Record::read(io)?;
    let mut hypercolumns = Record::default();
    if object.version > 1 {
        hypercolumns = Record::read(io)?;
    }
    let n = io.u32()? as usize;
    let mut columns = io.list(n, 30, column)?;
    io.end(object)?;
    if version == 1 {
        keywords.fields.extend(Record::read(io)?.fields);
    }

    // From here on, it is about the storage managers. A number below 0 is a version, and others come from before that.
    let set = match io.i32()? {
        version if version < 0 => version.unsigned_abs(),
        _ => 1,
    };
    match set {
        1 => (),
        2 => drop(io.u32()?),
        3 => drop((io.u64()?, io.i32()?, io.i32()?)),
        version => return Err(unsupported!("the storage managers are listed in version {version}")),
    }
    io.u32()?; // the highest number of a manager so far
    let n = io.u32()? as usize;
    let mut managers = io.list(n, 8, |io| {
        Ok(Manager {
            kind: io.string()?,
            number: io.u32()?,
            notes: Vec::new(),
            columns: Vec::new(),
        })
    })?;
    // The first version has the columns in the order of their names.
    let mut order: Vec<usize> = (0..columns.len()).collect();
    if set == 1 {
        order.sort_by(|&a, &b| columns[a].name.cmp(&columns[b].name));
    }
    for place in order {
        let column = &mut columns[place];
        if io.u32()? == 1 {
            column.keywords.fields.extend(Record::read(io)?.fields);
        }
        io.string()?; // the name that it once had
        io.u32()?;
        let number = io.u32()?;
        if column.is_array && io.bool()? {
            column.shape = Some(shape(&io.position_object()?)?);
        }
        let manager = managers.iter_mut().find(|manager| manager.number == number);
        let manager = manager.ok_or_else(|| damaged!("the column {} has no storage manager", column.name))?;
        manager.columns.push(place);
    }
    for manager in &mut managers {
        let length = io.u32()? as usize;
        manager.notes = io.take(length)?.to_vec();
    }
    let columns = columns.into_iter().map(Arc::new).collect();
    Ok(Plain {
        rows,
        is_big,
        columns,
        keywords,
        hypercolumns,
        managers,
    })
}

fn column(io: &mut AipsIo) -> Result<ColumnDescription> {
    io.u32()?;
    let kind = io.string()?;
    io.u32()?;
    let (name, comment) = (io.string()?, io.string()?);
    let (_manager, _group) = (io.string()?, io.string()?);
    let dtype = DataType::from_code(io.i32()?)?;
    let options = io.i32()?;
    let ndim = usize::try_from(io.i32()?).ok().filter(|&n| n > 0);
    let is_array = kind.starts_with("ArrayColumnDesc");
    let fixed = if is_array { io.position_object()? } else { Vec::new() };
    let max_length = io.u32()? as usize;
    let keywords = Record::read(io)?;
    io.u32()?;
    match kind.split('<').next().unwrap_or_default() {
        "ArrayColumnDesc" => drop(io.bool()?),
        "ScalarColumnDesc" => skip_value(io, dtype)?,
        "ScalarRecordColumnDesc" => (),
        _ => return Err(unsupported!("the column {name} is a {kind}")),
    }
    let shape = if fixed.is_empty() { None } else { Some(shape(&fixed)?) };
    let is_direct = options & 1 == 1;
    Ok(ColumnDescription {
        name,
        comment,
        dtype,
        is_array,
        ndim,
        shape,
        keywords,
        is_direct,
        max_length,
    })
}

/// The value that cells have before somebody writes them.
fn skip_value(io: &mut AipsIo, dtype: DataType) -> Result<()> {
    match dtype.dtype() {
        Some(dtype) => drop(io.take(dtype.size())?),
        None => drop(io.string()?),
    }
    Ok(())
}

/// The axes of a file, the slowest one first.
pub(crate) fn shape(axes: &[i64]) -> Result<Vec<usize>> {
    let shape: Option<Vec<usize>> = axes.iter().rev().map(|&n| usize::try_from(n).ok()).collect();
    shape.ok_or_else(|| damaged!("the shape {axes:?} cannot be"))
}

fn reference(io: &mut AipsIo) -> Result<Reference> {
    let object = io.start("RefTable")?;
    let version = object.version;
    let parent = io.string()?;
    let map = io.start("SimpleOrderedMap")?;
    io.string()?;
    let n = io.u32()? as usize;
    io.u32()?;
    let mut names = io.list(n, 8, |io| Ok((io.string()?, io.string()?)))?;
    io.end(map)?;
    if version > 1 {
        // The order in which the columns were chosen.
        let order = strings(io)?;
        names.sort_by_key(|name| order.iter().position(|chosen| *chosen == name.0));
    }
    let number = |io: &mut AipsIo| if version > 2 { io.u64() } else { Ok(io.u32()?.into()) };
    number(io)?; // the rows of the parent
    io.bool()?;
    let n = number(io)? as usize;
    let rows = io.list(n, if version > 2 { 8 } else { 4 }, number)?;
    io.end(object)?;
    Ok(Reference { parent, names, rows })
}

fn concatenated(io: &mut AipsIo) -> Result<TableFile> {
    let object = io.start("ConcatTable")?;
    let n = io.u32()? as usize;
    let tables = io.list(n, 4, AipsIo::string)?;
    let subtables = io.block(4, AipsIo::string)?;
    io.end(object)?;
    Ok(TableFile::Concatenated(tables, subtables))
}

/// Strings in an object that casacore calls `Array` or `Block`, depending on its version.
fn strings(io: &mut AipsIo) -> Result<Vec<String>> {
    if io.next_name()? == "Block" {
        return io.block(4, AipsIo::string);
    }
    let object = io.start("Array")?;
    let ndim = io.u32()? as usize;
    if object.version < 3 {
        io.list(ndim, 4, AipsIo::i32)?;
    }
    io.list(ndim, 4, AipsIo::u32)?;
    let n = io.u32()? as usize;
    let strings = io.list(n, 4, AipsIo::string)?;
    io.end(object)?;
    Ok(strings)
}
