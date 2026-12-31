//! `table.dat`: the columns of a table, their keywords, and which storage manager has which column.

use std::ops::Range;
use std::sync::Arc;

use bolide_base::Result;

use crate::aips::{AipsIo, Writer};
use crate::error::{argument, damaged, unsupported};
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
    pub places: Places,
}

/// Where these parts are in `table.dat`, for somebody who changes some of them and keeps all other bytes.
#[derive(Default)]
pub(crate) struct Places {
    /// The version of the table, and that of the list of storage managers.
    versions: (u32, u32),
    /// The number of rows, once for the table and once for the storage managers.
    rows: [Range<usize>; 2],
    /// The description of the columns, and the number of them.
    description: usize,
    count: usize,
    columns: Vec<Range<usize>>,
    /// The number that the next storage manager gets, which is followed by the number of them.
    next: usize,
    managers: Vec<Range<usize>>,
    /// For each column, which storage manager it has.
    bindings: Vec<Range<usize>>,
    notes: Vec<Range<usize>>,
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
    pub fn into_plain(self) -> Result<Plain> {
        match self {
            TableFile::Plain(plain) => Ok(plain),
            _ => Err(unsupported!("it is a choice of rows of another table")),
        }
    }

    pub fn read(bytes: &[u8]) -> Result<TableFile> {
        let mut io = AipsIo::new(bytes, true);
        let object = io.start("Table")?;
        if !(1..=3).contains(&object.version) {
            return Err(unsupported!("table.dat has version {}", object.version));
        }
        let start = io.at();
        let rows = if object.version > 2 {
            io.u64()?
        } else {
            io.u32()?.into()
        };
        let place = start..io.at();
        let is_big = io.u32()? == 0;
        let table = match io.string()?.as_str() {
            "PlainTable" => TableFile::Plain(plain(&mut io, object.version, (rows, place), is_big)?),
            "RefTable" => TableFile::Reference(reference(&mut io)?),
            "ConcatTable" => concatenated(&mut io)?,
            kind => return Err(unsupported!("a table of the kind {kind:?}")),
        };
        io.end(object)?;
        Ok(table)
    }
}

/// `rows` is how many there are, and where that is in the file.
fn plain(io: &mut AipsIo, version: u32, rows: (u64, Range<usize>), is_big: bool) -> Result<Plain> {
    let mut places = Places {
        description: io.at(),
        ..Places::default()
    };
    let object = io.start("TableDesc")?;
    for _ in ["name", "version", "comment"] {
        io.string()?;
    }
    let mut keywords = Record::read(io)?;
    let mut hypercolumns = Record::default();
    if object.version > 1 {
        hypercolumns = Record::read(io)?;
    }
    places.count = io.at();
    let n = io.u32()? as usize;
    let (ranges, mut columns): (Vec<_>, Vec<_>) = io.list(n, 30, with_range(column))?.into_iter().unzip();
    places.columns = ranges;
    io.end(object)?;
    if version == 1 {
        keywords.fields.extend(Record::read(io)?.fields);
    }

    // From here on, it is about the storage managers. A number below 0 is a version, and others come from before that.
    let set = match io.i32()? {
        version if version < 0 => version.unsigned_abs(),
        _ => 1,
    };
    // The first version has the number of rows in this place.
    let start = if set == 1 { io.at() - 4 } else { io.at() };
    match set {
        1 => (),
        2 => drop(io.u32()?),
        3 => drop(io.u64()?),
        version => return Err(unsupported!("the storage managers are listed in version {version}")),
    }
    let (rows, first) = rows;
    places.rows = [first, start..io.at()];
    if set == 3 {
        io.take(8)?;
    }
    places.versions = (version, set);
    places.next = io.at();
    io.u32()?;
    let n = io.u32()? as usize;
    let manager = |io: &mut AipsIo| {
        Ok(Manager {
            kind: io.string()?,
            number: io.u32()?,
            notes: Vec::new(),
            columns: Vec::new(),
        })
    };
    let (ranges, mut managers): (Vec<_>, Vec<_>) = io.list(n, 8, with_range(manager))?.into_iter().unzip();
    places.managers = ranges;
    // The first version has the columns in the order of their names.
    let mut order: Vec<usize> = (0..columns.len()).collect();
    if set == 1 {
        order.sort_by(|&a, &b| columns[a].name.cmp(&columns[b].name));
    }
    places.bindings = vec![0..0; columns.len()];
    for place in order {
        let start = io.at();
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
        places.bindings[place] = start..io.at();
    }
    for manager in &mut managers {
        let start = io.at();
        let length = io.u32()? as usize;
        manager.notes = io.take(length)?.to_vec();
        places.notes.push(start..io.at());
    }
    let columns = columns.into_iter().map(Arc::new).collect();
    Ok(Plain {
        rows,
        is_big,
        columns,
        keywords,
        hypercolumns,
        managers,
        places,
    })
}

/// Read something, and say which bytes it was.
fn with_range<T>(read: impl Fn(&mut AipsIo) -> Result<T>) -> impl Fn(&mut AipsIo) -> Result<(Range<usize>, T)> {
    move |io| {
        let start = io.at();
        let value = read(io)?;
        Ok((start..io.at(), value))
    }
}

impl Plain {
    /// `table.dat` with one more column, which has a storage manager of its own with the [next](Plain::next) number. If
    /// there is a column with this name, the new one takes its place, and that of its storage manager. All other bytes
    /// stay as they are, because they can have more than this library knows.
    pub fn with_column(&self, bytes: &[u8], column: &ColumnDescription, kind: &str, notes: &[u8]) -> Result<Vec<u8>> {
        let places = &self.places;
        if places.versions.0 < 2 || places.versions.1 < 2 {
            return Err(unsupported!(
                "a new column in a table that casacore has written before 2000"
            ));
        }
        let number = self.next(bytes)?;
        let old = self.columns.iter().position(|other| other.name == column.name);
        let mut edits: Vec<(Range<usize>, Vec<u8>)> = Vec::new();
        if let Some(old) = old {
            let i = self.managers.iter().position(|manager| manager.columns.contains(&old));
            let i = i.ok_or_else(|| damaged!("the column {} has no storage manager", column.name))?;
            if self.managers[i].columns.len() > 1 {
                let others = self.managers[i].columns.iter().filter(|&&other| other != old);
                let others: Vec<_> = others.map(|&other| self.columns[other].name.as_str()).collect();
                return Err(unsupported!(
                    "the column {} shares its files with {}, and so no other one can take its place",
                    column.name,
                    others.join(", ")
                ));
            }
            for ranges in [&places.managers, &places.notes] {
                edits.push((ranges[i].clone(), Vec::new()));
            }
            for ranges in [&places.columns, &places.bindings] {
                edits.push((ranges[old].clone(), Vec::new()));
            }
        }
        let count = |before: usize| (before + usize::from(old.is_none())) as u32;
        let (columns, managers) = (count(self.columns.len()), count(self.managers.len()));
        let end_of = |ranges: &[Range<usize>], otherwise: usize| {
            let end = ranges.iter().map(|range| range.end).max().unwrap_or(otherwise);
            end..end
        };
        edits.push((places.count..places.count + 4, columns.to_be_bytes().to_vec()));
        let mut about = Writer::part();
        column.write(&mut about, kind)?;
        edits.push((end_of(&places.columns, places.count + 4), about.finish()));
        let numbers = [(number + 1).to_be_bytes(), managers.to_be_bytes()].concat();
        edits.push((places.next..places.next + 8, numbers));
        let managers_end = end_of(&places.managers, places.next + 8);
        let (mut manager, mut binding, mut last) = (Writer::part(), Writer::part(), Writer::part());
        manager.string(kind).u32(number);
        column.bind(&mut binding, number);
        last.count(notes.len()).put(notes);
        edits.push((managers_end.clone(), manager.finish()));
        edits.push((end_of(&places.bindings, managers_end.end), binding.finish()));
        edits.push((bytes.len()..bytes.len(), last.finish()));
        // What is new comes behind what goes away.
        edits.sort_by_key(|(range, _)| (range.start, range.end));
        let mut made = Vec::with_capacity(bytes.len() + 1024);
        let (mut at, mut longer) = (0, 0i64);
        for (range, new) in edits {
            made.extend_from_slice(&bytes[at..range.start]);
            made.extend_from_slice(&new);
            if range.start < places.next {
                longer += new.len() as i64 - range.len() as i64;
            }
            at = range.end;
        }
        made.extend_from_slice(&bytes[at..]);
        // Both objects say how long they are. That of the table starts behind the magic number.
        let whole = made.len() as i64 - bytes.len() as i64;
        for (place, longer) in [(4, whole), (places.description, longer)] {
            let word: &mut [u8; 4] = made[place..].first_chunk_mut().expect("the file was read");
            let length = i64::from(u32::from_be_bytes(*word)) + longer;
            *word = (length as u32).to_be_bytes();
        }
        Ok(made)
    }

    /// `table.dat` with another number of rows.
    pub fn with_rows(&self, bytes: &[u8], rows: u32) -> Vec<u8> {
        let mut made = bytes.to_vec();
        for place in &self.places.rows {
            let number = u64::from(rows).to_be_bytes();
            made[place.clone()].copy_from_slice(&number[8 - place.len()..]);
        }
        made
    }

    /// The number that the next storage manager gets.
    pub fn next(&self, bytes: &[u8]) -> Result<u32> {
        let next = bytes[self.places.next..]
            .first_chunk()
            .map(|word| u32::from_be_bytes(*word));
        let next = next.filter(|&next| next < u32::MAX && self.managers.iter().all(|manager| manager.number < next));
        next.ok_or_else(|| damaged!("table.dat does not say which number the next storage manager gets"))
    }
}

/// `table.dat` of a new table, with the kind, the columns and the notes of each storage manager.
pub(crate) fn new_table(
    rows: u32,
    keywords: &Record,
    columns: &[ColumnDescription],
    managers: &[Manager],
) -> Result<Vec<u8>> {
    let mut io = Writer::new(true);
    // 1 says that numbers have their lowest byte first.
    io.start("Table", 2).u32(rows).u32(1).string("PlainTable");
    io.start("TableDesc", 2).string("").string("").string("");
    keywords.write(&mut io, "TableRecord")?;
    Record::default().write(&mut io, "TableRecord")?;
    io.count(columns.len());
    let manager = |column: usize| {
        let manager = managers.iter().find(|manager| manager.columns.contains(&column));
        manager.expect("every column has a storage manager")
    };
    for (i, column) in columns.iter().enumerate() {
        column.write(&mut io, &manager(i).kind)?;
    }
    io.end().i32(-2).u32(rows).count(managers.len()).count(managers.len());
    for manager in managers {
        io.string(&manager.kind).u32(manager.number);
    }
    for (i, column) in columns.iter().enumerate() {
        column.bind(&mut io, manager(i).number);
    }
    for manager in managers {
        io.count(manager.notes.len()).put(&manager.notes);
    }
    io.end();
    Ok(io.finish())
}

impl ColumnDescription {
    fn write(&self, io: &mut Writer, manager: &str) -> Result<()> {
        use DataType::*;
        let dtype = match self.dtype {
            Bool => "Bool    ",
            UChar => "uChar   ",
            Short => "Short   ",
            UShort => "uShort  ",
            Int => "Int     ",
            UInt => "uInt    ",
            Int64 => "Int64   ",
            Float => "float   ",
            Double => "double  ",
            Complex => "Complex ",
            DComplex => "DComplex",
            String => "String  ",
            Char | Record => return Err(argument!("casacore has no columns of the type {:?}", self.dtype)),
        };
        let kind = if self.is_array {
            "ArrayColumnDesc"
        } else {
            "ScalarColumnDesc"
        };
        io.u32(1).string(&format!("{kind}<{dtype}")).u32(1);
        io.string(&self.name)
            .string(&self.comment)
            .string(manager)
            .string(manager);
        // A fixed shape is another option than cells that are where the row is.
        let options = i32::from(self.is_direct) | if self.shape.is_some() { 4 } else { 0 };
        io.i32(self.dtype.code()).i32(options);
        match self.ndim {
            Some(ndim) => io.count(ndim),
            None => io.i32(if self.is_array { -1 } else { 0 }),
        };
        if self.is_array {
            io.position(self.shape.as_deref().unwrap_or_default());
        }
        io.count(self.max_length);
        self.keywords
            .write(io, "TableRecord")
            .map_err(|error| error.at(format_args!("the column {}", self.name)))?;
        io.u32(1);
        // What cells have before somebody writes them, or something about arrays that nothing uses.
        match self.dtype.dtype().filter(|_| !self.is_array) {
            Some(dtype) => io.put(&vec![0; dtype.size()]),
            None if self.is_array => io.u8(0),
            None => io.string(""),
        };
        Ok(())
    }

    /// Which storage manager has the column.
    fn bind<'a>(&self, io: &'a mut Writer, manager: u32) -> &'a mut Writer {
        io.u32(2).string(&self.name).u32(1).u32(manager);
        match &self.shape {
            _ if !self.is_array => io,
            None => io.u8(0),
            Some(shape) => io.u8(1).position(shape),
        }
    }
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
