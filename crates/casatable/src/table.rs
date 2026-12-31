//! Tables: their columns, keywords and rows, whether they are written as such, or are parts of other tables.

use std::hash::Hash;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};

use bolide_base::system::FileExt;
use bolide_base::{Array, DType, Element, Error, Result, pool, publish, slow, steady, stores};
use bolide_gather::{Goal, past_the_cache};

use crate::cells::{Rows, Section, volume};
use crate::compact::{AntennaPairs, StokesI, Uvw};
use crate::create::{Cells, NewColumn, storage};
use crate::description::{ColumnDescription, Manager, Plain, TableFile};
use crate::dysco;
use crate::engines::{self, Engine, Forward};
use crate::error::{argument, damaged, unsupported};
use crate::folder::{Directory, Folder};
use crate::incremental::Incremental;
use crate::lock::{Locked, rows_in_lock};
use crate::lofar::{LOFAR, Lofar};
use crate::manager::{Context, Lazy, StorageManager};
use crate::record::{Record, Value};
use crate::sisco::Sisco;
use crate::standard::Standard;
use crate::tiled::Tiled;
use crate::whole::Whole;

/// So many bytes of a result are the work of one thread at a time.
const PART: usize = 1 << 21;
/// Tables that refer to each other. No real ones come close.
const DEEPEST: usize = 20;

/// The one storage manager whose rows depend on those before them.
const SISCO: &str = "SiscoStMan";

/// Nobody needs more strings than this at once, and a damaged table can claim to have them.
const MOST_STRINGS: usize = 1 << 26;

/// A table of casacore, open for reading. Any number of threads can use it at the same time.
#[derive(Clone)]
pub struct Table(Arc<Inner>);

struct Inner {
    folder: Arc<dyn Folder>,
    rows: u64,
    keywords: Record,
    columns: Vec<Arc<ColumnDescription>>,
    content: Content,
    /// How often its files were opened again, because another program had changed them or could have done that.
    renewals: AtomicU64,
    /// Of how many [fresh](Folder::fresh) files nothing is known any more.
    forgotten: AtomicU64,
}

enum Content {
    Plain(Vec<Bound>),
    /// Some rows of another table. For each column, there is its name over there.
    Reference {
        parent: Table,
        names: Vec<String>,
        rows: Vec<u64>,
    },
    /// Tables in a row, each with its first row.
    Concatenated {
        tables: Vec<(u64, Table)>,
        subtables: Vec<String>,
    },
}

/// A storage manager with its columns.
struct Bound {
    manager: Manager,
    context: Context,
    columns: Vec<Arc<ColumnDescription>>,
    hypercolumns: Arc<Record>,
    /// Those of the table.
    keywords: Arc<Record>,
    open: Lazy<Box<dyn StorageManager>>,
}

impl Bound {
    fn open(&self) -> Result<Arc<Box<dyn StorageManager>>> {
        self.open.get(|| {
            let (context, manager, columns) = (self.context.clone(), &self.manager, &self.columns);
            Ok(match manager.kind.as_str() {
                "StandardStMan" => Box::new(Standard::open(context, manager, columns)?),
                "IncrementalStMan" => Box::new(Incremental::open(context, manager, columns)?),
                "TiledShapeStMan" | "TiledColumnStMan" | "TiledCellStMan" | "TiledDataStMan" => {
                    Box::new(Tiled::open(context, manager, columns, &self.hypercolumns)?)
                }
                "DyscoStMan" => Box::new(dysco::Blocks::open(context, columns)?),
                "StManAipsIO" => Box::new(Whole::open(context, columns)?),
                "AntennaPairStMan" => Box::new(AntennaPairs::open(context, columns)?),
                "UvwStMan" => Box::new(Uvw::open(context, columns)?),
                "StokesIStMan" => Box::new(StokesI::open(context, columns)?),
                SISCO => Box::new(Sisco::open(context, columns)?),
                LOFAR => Box::new(Lofar::open(context, columns)?),
                "ForwardColumnEngine" => Box::new(Forward::open(context, columns, None)?),
                "ForwardColumnIndexedRowEngine" => {
                    let mut fields = self.keywords.fields.iter();
                    let rows = fields.find(|(name, _)| name.starts_with("_ForwardColumn_RowName"));
                    let rows = rows.and_then(|(_, value)| value.as_str());
                    let rows = rows.ok_or_else(|| damaged!("no keyword says which rows are meant"))?;
                    Box::new(Forward::open(context, columns, Some(rows.to_owned()))?)
                }
                kind if engines::is_engine(kind) && columns.len() == 1 => Box::new(Engine::open(kind, &columns[0])?),
                kind => {
                    return Err(unsupported!(
                        "it is written with {kind}, which this version does not read"
                    ));
                }
            })
        })
    }
}

/// The number of rows in `table.dat`, for a table whose `table.lock` has none. casacore often leaves an old number there,
/// and then the storage managers have more rows.
fn checked(rows: u64, managers: &[Bound]) -> Result<u64> {
    let mut problem = None;
    for manager in managers {
        match manager.open().map(|open| open.rows()) {
            Ok(Some(found)) if found == rows => return Ok(rows),
            Ok(Some(found)) if found > rows => {
                return Err(damaged!(
                    "table.dat says that there are {rows} rows, but table.f{} has {found}. The right number should be in \
                     table.lock, which is empty or lost",
                    manager.manager.number
                ));
            }
            Ok(_) | Err(Error::Unsupported(_)) => (),
            Err(error) => problem = Some(error),
        }
    }
    problem.map_or(Ok(rows), Err)
}

impl Table {
    /// Open the table in a folder.
    pub fn open(path: impl AsRef<Path>) -> Result<Table> {
        Table::open_in(Arc::new(Directory::new(path.as_ref())))
    }

    pub fn open_in(folder: Arc<dyn Folder>) -> Result<Table> {
        Table::open_at_depth(folder, 0)
    }

    fn open_at_depth(folder: Arc<dyn Folder>, depth: usize) -> Result<Table> {
        if depth > DEEPEST {
            return Err(damaged!(
                "{}: more than {DEEPEST} tables refer to each other",
                folder.path().display()
            ));
        }
        let place = folder.path().join("table.dat");
        let file = TableFile::read(&folder.read("table.dat")?).map_err(|error| error.at(place.display()))?;
        let inner = match file {
            TableFile::Plain(plain) => Table::plain(folder, plain)?,
            TableFile::Reference(reference) => {
                let parent = Table::open_at_depth(folder.other(&reference.parent)?, depth + 1)?;
                Rows::List((&reference.rows).into())
                    .check(parent.rows())
                    .map_err(|error| error.at(place.display()))?;
                let (mut columns, mut names) = (Vec::new(), Vec::new());
                for (name, there) in reference.names {
                    let description = parent.column(&there)?.description().clone();
                    columns.push(Arc::new(ColumnDescription { name, ..description }));
                    names.push(there);
                }
                let (rows, keywords) = (reference.rows.len() as u64, parent.keywords().clone());
                let content = Content::Reference {
                    parent,
                    names,
                    rows: reference.rows,
                };
                Inner {
                    folder,
                    rows,
                    keywords,
                    columns,
                    content,
                    renewals: AtomicU64::new(0),
                    forgotten: AtomicU64::new(0),
                }
            }
            TableFile::Concatenated(names, subtables) => {
                let (mut tables, mut rows) = (Vec::new(), 0);
                for name in names {
                    let table = Table::open_at_depth(folder.other(&name)?, depth + 1)?;
                    tables.push((rows, table.clone()));
                    rows += table.rows();
                }
                let first = &tables
                    .first()
                    .ok_or_else(|| damaged!("{}: there are no tables", place.display()))?
                    .1;
                let (keywords, columns) = (first.keywords().clone(), first.0.columns.clone());
                Inner {
                    folder,
                    rows,
                    keywords,
                    columns,
                    content: Content::Concatenated { tables, subtables },
                    renewals: AtomicU64::new(0),
                    forgotten: AtomicU64::new(0),
                }
            }
        };
        Ok(Table(Arc::new(inner)))
    }

    fn plain(folder: Arc<dyn Folder>, plain: Plain) -> Result<Inner> {
        let lock = match folder.read("table.lock") {
            Err(Error::Missing(_)) => None,
            lock => rows_in_lock(&lock?)?,
        };
        let (hypercolumns, keywords) = (Arc::new(plain.hypercolumns), Arc::new(plain.keywords));
        let bind = |manager: Manager| Bound {
            context: Context {
                folder: folder.clone(),
                number: manager.number,
                is_big: plain.is_big,
            },
            columns: manager
                .columns
                .iter()
                .map(|&column| plain.columns[column].clone())
                .collect(),
            hypercolumns: hypercolumns.clone(),
            keywords: keywords.clone(),
            open: Lazy::default(),
            manager,
        };
        let managers: Vec<_> = plain.managers.into_iter().map(bind).collect();
        // A correlator adds rows without a word to the table, and only its own files say how many there are.
        let mut added = managers.iter().filter(|bound| bound.manager.kind == LOFAR);
        let added = added.try_fold(None, |most, bound| Ok(most.max(bound.open()?.rows())));
        let rows = match (added, lock) {
            (Err(error), _) => Err(error),
            (Ok(Some(added)), lock) => Ok(added.max(lock.unwrap_or(plain.rows))),
            (Ok(None), Some(rows)) => Ok(rows),
            (Ok(None), None) => checked(plain.rows, &managers),
        };
        let rows = rows.map_err(|error: Error| error.at(folder.path().display()))?;
        let content = Content::Plain(managers);
        Ok(Inner {
            keywords: (*keywords).clone(),
            columns: plain.columns,
            rows,
            content,
            folder: folder.clone(),
            renewals: AtomicU64::new(0),
            forgotten: AtomicU64::new(0),
        })
    }

    pub fn path(&self) -> &Path {
        self.0.folder.path()
    }

    pub fn rows(&self) -> u64 {
        self.0.rows
    }

    pub fn keywords(&self) -> &Record {
        &self.0.keywords
    }

    pub fn columns(&self) -> impl Iterator<Item = &ColumnDescription> {
        self.0.columns.iter().map(|column| &**column)
    }

    pub fn column(&self, name: &str) -> Result<Column> {
        let number = self.0.columns.iter().position(|column| column.name == name);
        let number = number.ok_or_else(|| argument!("{}: there is no column {name}", self.path().display()))?;
        Ok(Column {
            table: self.clone(),
            number,
        })
    }

    pub fn has_column(&self, name: &str) -> bool {
        self.0.columns.iter().any(|column| column.name == name)
    }

    /// Somebody will open these subtables soon, or this table if the name is empty, and read all but the tiles. If that
    /// takes a while, ask for everything at once.
    pub fn prepare(&self, tables: &[&str]) {
        self.0.folder.prepare(tables);
    }

    /// The names of all folders in the folder of this table. A few of them can be tables that no keyword names.
    pub fn folders(&self) -> Result<Vec<String>> {
        self.0.folder.folders()
    }

    /// Open a table in the folder of this one.
    pub fn inner(&self, name: &str) -> Result<Table> {
        Table::open_in(self.0.folder.other(&format!("././{name}"))?)
    }

    /// Open the table that a keyword of this one names, such as `ANTENNA`.
    pub fn subtable(&self, name: &str) -> Result<Table> {
        match &self.0.content {
            Content::Plain(_) => match self.keywords().get(name) {
                Some(Value::Table(there)) => Table::open_in(self.0.folder.other(there)?),
                _ => Err(argument!("{}: there is no subtable {name}", self.path().display())),
            },
            Content::Reference { parent, .. } => parent.subtable(name),
            Content::Concatenated { tables, subtables } if !subtables.iter().any(|other| other == name) => {
                tables[0].1.subtable(name)
            }
            Content::Concatenated { tables, .. } => {
                let (mut parts, mut rows) = (Vec::new(), 0);
                for (_, table) in tables {
                    let table = table.subtable(name)?;
                    parts.push((rows, table.clone()));
                    rows += table.rows();
                }
                let (folder, keywords) = (parts[0].1.0.folder.clone(), parts[0].1.keywords().clone());
                let columns = parts[0].1.0.columns.clone();
                let content = Content::Concatenated {
                    tables: parts,
                    subtables: Vec::new(),
                };
                Ok(Table(Arc::new(Inner {
                    folder,
                    rows,
                    keywords,
                    columns,
                    content,
                    renewals: AtomicU64::new(0),
                    forgotten: AtomicU64::new(0),
                })))
            }
        }
    }

    /// Make something of the values, and make it again if another program changes a file of this table meanwhile.
    /// [`steady`](steady::steady) says when it is right. The files are opened again for that, because what storage managers
    /// know about their files may have changed as well. Everything inside comes from methods that end with `_once`.
    pub fn steady<T: Hash>(&self, work: impl FnMut() -> Result<T>) -> Result<T> {
        self.steady_by(work, steady::print)
    }

    fn steady_by<T>(&self, mut work: impl FnMut() -> Result<T>, print: impl Fn(&T) -> u64) -> Result<T> {
        if self.is_far() {
            // Then whatever reads asks for its next parts as well.
            slow::expect_very_slow();
        }
        let mut last = self.has_fresh().then(|| self.renewals());
        let once = || {
            if let Some(last) = last {
                self.renew(last);
            }
            let before = self.renewals();
            let made = work();
            // Another thread may have opened the files again meanwhile, and then the parts may come from two versions. An
            // error can come from what was known about an older version, so it has to come twice.
            if self.renewals() != before || made.is_err() && last.is_none() {
                steady::note();
            }
            last = Some(before);
            made
        };
        steady::steady_by(once, print)
    }

    fn renewals(&self) -> u64 {
        let mut sum = 0;
        self.each_with_files(&mut |table, _| sum += table.renewals.load(SeqCst));
        sum
    }

    /// Whether something is known about files that could have changed without a trace since then.
    fn has_fresh(&self) -> bool {
        let mut any = false;
        self.each_with_files(&mut |table, _| any |= table.folder.fresh() > table.forgotten.load(SeqCst));
        any
    }

    fn is_far(&self) -> bool {
        let mut any = false;
        self.each_with_files(&mut |table, _| any |= table.folder.is_far());
        any
    }

    /// Let everybody open the files again, unless another thread has done this since the count was `last`.
    fn renew(&self, last: u64) {
        if self.renewals() == last {
            self.each_with_files(&mut |table, managers| {
                let fresh = table.folder.fresh();
                managers.iter().for_each(|manager| manager.open.forget());
                table.forgotten.fetch_max(fresh, SeqCst);
                // Whoever has taken something before that sees another number when they are done.
                table.renewals.fetch_add(1, SeqCst);
            });
        }
    }

    /// The tables that really have the values.
    fn each_with_files(&self, work: &mut dyn FnMut(&Inner, &[Bound])) {
        match &self.0.content {
            Content::Plain(managers) => work(&self.0, managers),
            Content::Reference { parent, .. } => parent.each_with_files(work),
            Content::Concatenated { tables, .. } => tables.iter().for_each(|(_, table)| table.each_with_files(work)),
        }
    }

    /// Add a column with these values, and open the table again, because this one does not know the column. The values
    /// of [tiles](crate::Cells::Tiles) are one cell after the other; without any, they are zero. If there is a column with this
    /// name, it is an error, or the new one takes its place.
    ///
    /// The table has its old columns until all values are written, whatever happens meanwhile.
    pub fn with_column(&self, new: &NewColumn, values: &[u8], replaces: bool, threads: usize) -> Result<Table> {
        let explain = |error: Error| error.at(format_args!("{}, column {}", self.path().display(), new.name));
        self.add_column(new, values, replaces, threads).map_err(explain)
    }

    /// Keep everybody else away from the table, and read `table.dat` again, because another program can have changed it
    /// since this one was opened.
    fn lock(&self) -> Result<(Locked, Vec<u8>, Plain)> {
        let folder = &self.0.folder;
        if !matches!(self.0.content, Content::Plain(_)) || folder.is_far() {
            return Err(unsupported!(
                "only a table on a disk of this machine gets new rows and columns, and no choice of its rows"
            ));
        }
        let lock = Locked::new(folder.path())?;
        let bytes = folder.read("table.dat")?;
        let plain = TableFile::read(&bytes)?.into_plain()?;
        Ok((lock, bytes, plain))
    }

    /// Put another `table.dat` in the place of the one that is there. Without this file, nobody could read anything of the
    /// table, so it has to be there after a power failure.
    fn publish(&self, bytes: &[u8]) -> Result<()> {
        let path = self.0.folder.path().join("table.dat");
        let failed = |error: std::io::Error| Error::io(&path, &error);
        let (draft, file) = publish::Draft::new(&path, true, ".tmp").map_err(failed)?;
        file.write_all_at(bytes, 0).map_err(failed)?;
        draft.publish(file, true).map_err(failed)
    }

    /// Add rows at the end, and open the table again, because this one does not know them. Their numbers are zero, and
    /// their strings empty. Columns of `IncrementalStMan` have the value of the row before, as with casacore.
    ///
    /// Arrays get the shape that `shapes` has for their column, or else the shape that they have in the row `like`,
    /// which is the last one if there is none. All of them can be written then.
    pub fn with_rows(&self, count: u64, like: Option<u64>, shapes: &[(String, Vec<usize>)]) -> Result<Table> {
        let added = self.add_rows(count, like, shapes);
        added.map_err(|error| error.at(self.path().display()))
    }

    fn add_rows(&self, count: u64, like: Option<u64>, shapes: &[(String, Vec<usize>)]) -> Result<Table> {
        let folder = &self.0.folder;
        let (lock, bytes, plain) = self.lock()?;
        let table = Table(Arc::new(Table::plain(folder.clone(), plain)?));
        let before = table.rows();
        let after = before.checked_add(count).and_then(|rows| i32::try_from(rows).ok());
        let after = after.ok_or_else(|| unsupported!("a table with more than {} rows", i32::MAX))? as u32;
        if let Some(like) = like.filter(|&like| like >= before) {
            return Err(argument!("there is no row {like}, because it has {before} rows"));
        }
        let like = like.or(before.checked_sub(1));
        for (name, _) in shapes {
            let about = table.column(name)?.description().clone();
            if !about.is_array || about.dtype.dtype().is_none() {
                return Err(argument!(
                    "the column {name} has no arrays of numbers, so nobody can choose a shape"
                ));
            }
        }
        if count == 0 {
            return Ok(table);
        }
        let Content::Plain(managers) = &table.0.content else {
            unreachable!("it was just opened as such")
        };
        // Everything that can go wrong comes before the few bytes that make the rows count.
        let mut edits = Vec::new();
        for bound in managers {
            let names = || {
                bound
                    .columns
                    .iter()
                    .map(|column| column.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let extend = || {
                let manager = bound.open()?;
                let is_stored = manager.rows().is_some();
                let shape = |(place, about): (usize, &Arc<ColumnDescription>)| {
                    let given = shapes
                        .iter()
                        .find(|(name, _)| *name == about.name)
                        .map(|(_, shape)| shape);
                    if given.is_some() && !is_stored {
                        return Err(argument!(
                            "it is computed from other columns, and gets its shape from them"
                        ));
                    }
                    let is_right = |shape: &&Vec<usize>| {
                        about.shape.as_ref().is_none_or(|fixed| fixed == *shape)
                            && about.ndim.is_none_or(|ndim| ndim == shape.len())
                    };
                    if let Some(shape) = given.filter(|shape| !is_right(shape)) {
                        return Err(argument!("its cells cannot have the shape {shape:?}"));
                    }
                    Ok(match (given.or(about.shape.as_ref()), like) {
                        _ if !is_stored || !about.is_array => None,
                        (Some(shape), _) => Some(shape.clone()),
                        (None, Some(like)) => manager.shape(&table, place, like)?,
                        (None, None) => None,
                    })
                };
                let shapes = bound
                    .columns
                    .iter()
                    .enumerate()
                    .map(shape)
                    .collect::<Result<Vec<_>>>()?;
                manager.extend(&table, before..after.into(), &shapes)
            };
            let edit = extend().map_err(|error: Error| error.at(format_args!("column {}", names())))?;
            edits.extend(edit.map(|(at, bytes)| (&bound.context, at, bytes)));
        }
        for (context, at, bytes) in &edits {
            context.write("", &[(*at, bytes)])?;
        }
        // The first one went to its managers.
        let plain = TableFile::read(&bytes)?.into_plain()?;
        self.publish(&plain.with_rows(&bytes, after))?;
        lock.rows_added(after.into())?;
        drop(lock);
        Table::open_in(folder.clone())
    }

    fn add_column(&self, new: &NewColumn, values: &[u8], replaces: bool, threads: usize) -> Result<Table> {
        let folder = &self.0.folder;
        let (lock, bytes, plain) = self.lock()?;
        let old = plain.columns.iter().position(|column| column.name == new.name);
        if old.is_some() && !replaces {
            return Err(argument!("there is such a column already"));
        }
        let rows = Table::plain(folder.clone(), TableFile::read(&bytes)?.into_plain()?)?.rows;
        new.check(rows)?;
        let (number, description) = (plain.next(&bytes)?, new.description());
        let manager = storage(folder.path(), number, rows, plain.is_big, &[(0, new)])?;
        let made = plain.with_column(&bytes, &description, &manager.kind, &manager.notes)?;
        let gone = old.and_then(|old| plain.managers.iter().position(|manager| manager.columns.contains(&old)));
        let unused = gone.map(|gone| plain.managers[gone].number);

        // The values are written before anybody else can know of the column.
        let table = Table(Arc::new(Table::plain(
            folder.clone(),
            TableFile::read(&made)?.into_plain()?,
        )?));
        let column = table.column(&new.name)?;
        match &new.cells {
            Cells::Same { shape, values, .. } if !values.is_empty() => {
                column.write_locked(&Rows::Range(0..rows), &Section::all(shape), values, threads)?;
            }
            Cells::Rounded { shape, .. } if !values.is_empty() => {
                column.write_locked(&Rows::Range(0..rows), &Section::all(shape), values, threads)?;
            }
            Cells::Tiles { shapes, dtype, .. } if !values.is_empty() => {
                let size = dtype.dtype().map_or(0, DType::size);
                let (mut row, mut values) = (0, values);
                for (count, shape) in shapes {
                    let Some(shape) = shape else {
                        row += count;
                        continue;
                    };
                    let bytes = (*count as usize).saturating_mul(volume(shape)?).saturating_mul(size);
                    let these = values.split_off(..bytes);
                    let these = these.ok_or_else(|| argument!("there are too few values for all of its rows"))?;
                    column.write_locked(&Rows::Range(row..row + count), &Section::all(shape), these, threads)?;
                    row += count;
                }
                if !values.is_empty() {
                    return Err(argument!("there are more values than its rows have"));
                }
            }
            _ => (),
        }
        self.publish(&made)?;
        lock.column_added(gone)?;
        if let Some(unused) = unused {
            let start = format!("table.f{unused}");
            for entry in std::fs::read_dir(folder.path()).into_iter().flatten().flatten() {
                let name = entry.file_name();
                let rest = name.to_str().and_then(|name| name.strip_prefix(&start));
                if rest.is_some_and(|rest| ["", "i"].contains(&rest) || rest.starts_with("_TSM")) {
                    // Nobody needs it, so it is no error if it stays.
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
        drop(lock);
        Table::open_in(folder.clone())
    }

    /// The names of the subtables.
    pub fn subtables(&self) -> impl Iterator<Item = &str> {
        let fields = self.keywords().fields.iter();
        fields
            .filter(|field| matches!(field.1, Value::Table(_)))
            .map(|field| field.0.as_str())
    }
}

/// A column of a table.
#[derive(Clone)]
pub struct Column {
    table: Table,
    number: usize,
}

impl Column {
    pub fn table(&self) -> &Table {
        &self.table
    }

    pub fn description(&self) -> &ColumnDescription {
        &self.table.0.columns[self.number]
    }

    /// The type of the numbers. Strings have none.
    pub fn dtype(&self) -> Result<DType> {
        let dtype = self.description().dtype;
        dtype
            .dtype()
            .ok_or_else(|| self.explain(unsupported!("tensors cannot have the type {dtype:?}")))
    }

    fn explain(&self, error: bolide_base::Error) -> bolide_base::Error {
        error.at(format_args!(
            "{}, column {}",
            self.table.path().display(),
            self.description().name
        ))
    }

    /// The storage manager of a column, and the place of the column there.
    fn bound(&self) -> Result<(Arc<Box<dyn StorageManager>>, usize)> {
        let Content::Plain(managers) = &self.table.0.content else {
            unreachable!("other tables have no managers")
        };
        for bound in managers {
            if let Some(place) = bound.manager.columns.iter().position(|&column| column == self.number) {
                return Ok((bound.open()?, place));
            }
        }
        Err(damaged!("it has no storage manager"))
    }

    /// The storage manager that has the values, such as `TiledShapeStMan`.
    pub fn manager(&self) -> Option<&str> {
        let Content::Plain(managers) = &self.table.0.content else {
            return None;
        };
        let bound = managers
            .iter()
            .find(|bound| bound.manager.columns.contains(&self.number));
        bound.map(|bound| bound.manager.kind.as_str())
    }

    /// Whether a storage manager for which this is right has some of the values.
    fn has_manager(&self, is: &dyn Fn(&str) -> bool) -> Result<bool> {
        match &self.table.0.content {
            Content::Plain(_) => Ok(self.manager().is_some_and(is)),
            Content::Reference { parent, names, .. } => parent.column(&names[self.number])?.has_manager(is),
            Content::Concatenated { tables, .. } => {
                let mut columns = tables.iter().map(|(_, table)| table.column(&self.description().name));
                columns.try_fold(false, |found, column| Ok(found || column?.has_manager(is)?))
            }
        }
    }

    /// Whether the values are made from other columns.
    pub(crate) fn is_made_from_others(&self) -> Result<bool> {
        self.has_manager(&engines::is_engine)
    }

    /// Whether the values are in another table, which this one names.
    pub(crate) fn is_forwarded(&self) -> Result<bool> {
        self.has_manager(&|kind| kind.starts_with("ForwardColumn"))
    }

    /// Whether these are the coordinates of baselines in files of the LOFAR correlator, which does not write them.
    pub fn is_left_out(&self) -> Result<bool> {
        Ok(self.description().name == "UVW" && self.has_manager(&|kind| kind == LOFAR)?)
    }

    /// The shape of the cell in a row, with the slowest axis first. A scalar has no axes. Without a shape, nobody wrote
    /// the cell.
    pub fn shape(&self, row: u64) -> Result<Option<Vec<usize>>> {
        self.table.steady(|| self.shape_once(row))
    }

    /// The same for [`Table::steady`].
    pub fn shape_once(&self, row: u64) -> Result<Option<Vec<usize>>> {
        if !self.description().is_array {
            return Ok(Some(Vec::new()));
        }
        self.follow(row, &|column, row| {
            let (manager, place) = column.bound()?;
            let shape = manager.shape(&column.table, place, row)?;
            // Everything after this can count on numbers that make sense.
            shape.iter().try_for_each(|shape| volume(shape).map(|_| ()))?;
            Ok(shape)
        })
    }

    /// How many rows after each other have cells of the same shape, and which one. There is none where nobody has written.
    pub fn shapes(&self) -> Result<Vec<(u64, Option<Vec<usize>>)>> {
        self.table.steady(|| {
            let mut shapes: Vec<(u64, Option<Vec<usize>>)> = Vec::new();
            for row in 0..self.table.rows() {
                let shape = self.shape_once(row)?;
                match shapes.last_mut() {
                    Some((count, last)) if *last == shape => *count += 1,
                    _ => shapes.push((1, shape)),
                }
            }
            Ok(shapes)
        })
    }

    /// Do something with a row in the table that really has it.
    fn follow<T>(&self, row: u64, work: &dyn Fn(&Column, u64) -> Result<T>) -> Result<T> {
        Rows::Range(row..row.saturating_add(1))
            .check(self.table.rows())
            .map_err(|error| self.explain(error))?;
        match &self.table.0.content {
            Content::Plain(_) => work(self, row).map_err(|error| self.explain(error)),
            Content::Reference { parent, names, rows } => {
                parent.column(&names[self.number])?.follow(rows[row as usize], work)
            }
            Content::Concatenated { tables, .. } => {
                let (first, table) = &tables[tables.partition_point(|(first, _)| *first <= row) - 1];
                table.column(&self.description().name)?.follow(row - first, work)
            }
        }
    }

    /// Read a section of the cell in each of these rows into `out`, which has room for exactly that. The rows come
    /// first, and then the axes of the section.
    pub fn read(&self, rows: &Rows, section: &Section, out: &mut [u8], threads: usize) -> Result<()> {
        let once = || {
            self.read_once(rows, section, out, threads)?;
            Ok(steady::filled(out))
        };
        self.table.steady(once).map(drop)
    }

    /// The same for [`Table::steady`].
    pub fn read_once(&self, rows: &Rows, section: &Section, out: &mut [u8], threads: usize) -> Result<()> {
        rows.check(self.table.rows()).map_err(|error| self.explain(error))?;
        let size = self.dtype()?.size();
        let row_bytes = section.len().saturating_mul(size);
        let wanted = row_bytes.saturating_mul(rows.len());
        if out.len() != wanted {
            return Err(argument!("{wanted} bytes do not fit into {}", out.len()));
        }
        if out.is_empty() {
            return Ok(());
        }
        if self.has_manager(&|kind| kind == SISCO)? {
            return self.read_in_order(rows, section, out, threads);
        }
        if out.len() < PART {
            return self.read_part(rows, section, Goal::Read(out));
        }
        // It is faster when threads do not share a tile.
        let together = usize::try_from(self.rows_together()?).unwrap_or(usize::MAX);
        let mut step = (PART / row_bytes).max(1);
        if together <= step {
            step -= step % together;
        }
        let part = |i: usize| rows.part(i * step..rows.len().min((i + 1) * step));
        let plan = |i: usize, goal: Goal| self.read_part(&part(i), section, goal);
        if past_the_cache(out, step * row_bytes, threads, plan).map_err(|error| self.explain(error))? {
            return Ok(());
        }
        let is_past = stores::pays(out);
        let goal = |out| if is_past { Goal::Past(out) } else { Goal::Read(out) };
        if threads < 2 || out.len() < 2 * PART {
            return self.read_part(rows, section, goal(out));
        }
        // Every thread fills its own rows. When there are too few of them, it fills a range of the first axis.
        if rows.len() < threads && section.spans.first().is_some_and(|first| first.count >= threads) {
            let (first, n) = (section.spans[0].count, rows.len());
            let step = (first * n * PART).div_ceil(out.len()).clamp(1, first);
            let bytes = row_bytes / first;
            let mut parts = Vec::new();
            for (row, out) in out.chunks_mut(row_bytes).enumerate() {
                for (i, out) in out.chunks_mut(step * bytes).enumerate() {
                    parts.push((row, i * step..i * step + out.len() / bytes, out));
                }
            }
            return pool::run_each(parts, threads, |(row, part, out)| {
                self.read_part(&rows.part(row..row + 1), &section.part(part), Goal::Read(out))
            });
        }
        bolide_gather::each_part(
            out.chunks_mut(step * row_bytes).enumerate().collect(),
            step * row_bytes,
            threads,
            // What fails here fails again when the part is read.
            |i| drop(self.read_part(&part(i), section, Goal::Ask)),
            |(i, out): (usize, &mut [u8])| self.read_part(&part(i), section, goal(out)),
        )
    }

    /// Read rows that depend on those before them. Threads that begin with a part each would only wait for each other.
    fn read_in_order(&self, rows: &Rows, section: &Section, out: &mut [u8], threads: usize) -> Result<()> {
        if let Content::Plain(_) = &self.table.0.content {
            let mut read = || {
                let (manager, place) = self.bound()?;
                manager.read_in_order(&self.table, place, rows, section, out, threads)
            };
            return read().map_err(|error| self.explain(error));
        }
        let (row_bytes, mut out) = (out.len() / rows.len(), out);
        for (column, rows) in self.behind(rows)? {
            let (part, rest) = out.split_at_mut(rows.len() * row_bytes);
            column.read_once(&rows, section, part, threads)?;
            out = rest;
        }
        Ok(())
    }

    /// Write a section of the cell in each of these rows, from memory that has exactly that. The rows come first, and then
    /// the axes of the section. All cells have to be there already, and to have the shape that the section is about.
    ///
    /// Nobody else reads or writes the table meanwhile, if they use this library, or casacore with its locks. If the
    /// machine stops in the middle, some of the values are new and some are not.
    pub fn write(&self, rows: &Rows, section: &Section, values: &[u8], threads: usize) -> Result<()> {
        rows.check(self.table.rows()).map_err(|error| self.explain(error))?;
        let (row_values, size) = (section.len(), self.dtype()?.size());
        let wanted = row_values.saturating_mul(size).saturating_mul(rows.len());
        if values.len() != wanted {
            return Err(argument!("{wanted} bytes are wanted, and there are {}", values.len()));
        }
        if values.is_empty() {
            return Ok(());
        }
        if let Content::Plain(managers) = &self.table.0.content {
            let write = || {
                if self.table.is_far() {
                    return Err(unsupported!("only tables on a disk of this machine can be changed"));
                }
                let lock = Locked::new(self.table.path())?;
                // Somebody else can have changed the files since they were opened, and does not do so any more.
                self.table.renew(self.table.renewals());
                self.write_locked(rows, section, values, threads)?;
                let number = managers
                    .iter()
                    .position(|bound| bound.manager.columns.contains(&self.number));
                lock.values_changed(number.expect("it was found before"))
            };
            let written = write().map_err(|error| self.explain(error));
            self.table.renew(self.table.renewals());
            return written;
        }
        let mut done = 0;
        for (column, rows) in self.behind(rows)? {
            let next = done + rows.len() * row_values * size;
            column.write(&rows, section, &values[done..next], threads)?;
            done = next;
        }
        Ok(())
    }

    /// The same for somebody who has the lock.
    fn write_locked(&self, rows: &Rows, section: &Section, values: &[u8], threads: usize) -> Result<()> {
        let (manager, place) = self.bound()?;
        manager.write(&self.table, place, rows, section, values, threads)
    }

    /// Everything in these rows, one cell after the other, for columns that are small. All cells need the same shape.
    pub fn values<T: Element>(&self, rows: &Rows) -> Result<Vec<T>> {
        self.array::<T>(rows).map(|array| array.numbers::<T>().to_vec())
    }

    /// The same in one piece of memory that others have used before. For many rows, that takes half as long.
    pub fn array<T: Element>(&self, rows: &Rows) -> Result<Array> {
        let dtype = self.dtype()?;
        if dtype != T::DTYPE {
            let (name, wanted) = (dtype.name(), T::DTYPE.name());
            return Err(self.explain(damaged!("its type is {name}, and should be {wanted}")));
        }
        if rows.is_empty() {
            return Array::new(dtype, &[0]);
        }
        let row = rows.get(0);
        let once = || {
            let shape = self
                .shape_once(row)?
                .ok_or_else(|| self.explain(damaged!("nobody has written the cell in row {row}")))?;
            let section = Section::all(&shape);
            let mut array = Array::new(dtype, &[rows.len(), section.len()])?;
            self.read_once(rows, &section, array.bytes_mut(), 1)?;
            Ok(array)
        };
        self.table.steady_by(once, |array| steady::print(array.bytes()))
    }

    pub(crate) fn rows_together(&self) -> Result<u64> {
        match &self.table.0.content {
            Content::Plain(_) => {
                let (manager, place) = self.bound().map_err(|error| self.explain(error))?;
                Ok(manager.rows_together(&self.table, place).max(1))
            }
            _ => Ok(1),
        }
    }

    /// If reads are slow at the moment, ask the system to get this ready, or the first part of it.
    pub fn ask(&self, rows: &Rows, section: &Section) {
        let Ok(dtype) = self.dtype() else { return };
        if slow::is_slow() && !rows.is_empty() && rows.check(self.table.rows()).is_ok() {
            let row_bytes = section.len().saturating_mul(dtype.size()).max(1);
            let most = (slow::WINDOW as usize / row_bytes).clamp(1, rows.len());
            // What fails here fails again when somebody reads it.
            drop(self.read_part(&rows.part(0..most), section, Goal::Ask));
        }
    }

    fn read_part(&self, rows: &Rows, section: &Section, mut goal: Goal) -> Result<()> {
        if let Content::Plain(_) = &self.table.0.content {
            let read = || {
                let (manager, place) = self.bound()?;
                manager.read(&self.table, place, rows, section, goal)
            };
            return read().map_err(|error| self.explain(error));
        }
        let (mut done, row_bytes) = (0, section.len() * self.dtype()?.size());
        for (column, rows) in self.behind(rows)? {
            let next = done + rows.len() * row_bytes;
            column.read_part(&rows, section, goal.part(done..next))?;
            done = next;
        }
        Ok(())
    }

    /// The columns of other tables that this one has its values from, with the rows there.
    fn behind(&self, rows: &Rows) -> Result<Vec<(Column, Rows<'static>)>> {
        match &self.table.0.content {
            Content::Plain(_) => Ok(vec![]),
            Content::Reference {
                parent,
                names,
                rows: there,
            } => {
                let rows: Vec<u64> = (0..rows.len()).map(|i| there[rows.get(i) as usize]).collect();
                Ok(vec![(parent.column(&names[self.number])?, Rows::List(rows.into()))])
            }
            Content::Concatenated { tables, .. } => {
                let (mut done, mut found) = (0, Vec::new());
                while done < rows.len() {
                    let i = tables.partition_point(|(first, _)| *first <= rows.get(done)) - 1;
                    let (first, table) = &tables[i];
                    let inside = |i: &usize| (*first..first + table.rows()).contains(&rows.get(*i));
                    let there: Vec<u64> = (done..rows.len())
                        .take_while(inside)
                        .map(|i| rows.get(i) - first)
                        .collect();
                    done += there.len();
                    found.push((table.column(&self.description().name)?, Rows::List(there.into())));
                }
                Ok(found)
            }
        }
    }

    /// The strings in the cells of these rows. A scalar gives one.
    pub fn strings(&self, rows: &Rows) -> Result<Vec<Vec<String>>> {
        rows.check(self.table.rows()).map_err(|error| self.explain(error))?;
        if rows.len() > MOST_STRINGS {
            return Err(self.explain(argument!("{} rows of strings are too many at once", rows.len())));
        }
        self.table.steady(|| self.strings_once(rows))
    }

    fn strings_once(&self, rows: &Rows) -> Result<Vec<Vec<String>>> {
        if let Content::Plain(_) = &self.table.0.content {
            let read = || {
                let (manager, place) = self.bound()?;
                manager.strings(&self.table, place, rows)
            };
            return read().map_err(|error| self.explain(error));
        }
        let parts = self
            .behind(rows)?
            .into_iter()
            .map(|(column, rows)| column.strings_once(&rows));
        Ok(parts.collect::<Result<Vec<_>>>()?.concat())
    }
}

#[cfg(test)]
mod tests {
    use bolide_base::file::Bytes;
    use bolide_gather::Origin;

    use super::*;

    /// Somebody has written to its files just before they are opened.
    struct Changing(AtomicU64);

    impl Folder for Changing {
        fn path(&self) -> &Path {
            Path::new("a.table")
        }

        fn open(&self, _name: &str) -> Result<Arc<dyn Origin>> {
            self.0.fetch_add(1, SeqCst);
            Ok(Arc::new(Bytes(Arc::new(vec![1, 2, 3]))))
        }

        fn other(&self, _name: &str) -> Result<Arc<dyn Folder>> {
            unreachable!()
        }

        fn fresh(&self) -> u64 {
            self.0.load(SeqCst)
        }
    }

    #[test]
    fn nothing_of_a_file_that_has_just_changed_is_kept() {
        let folder = Arc::new(Changing(AtomicU64::new(0)));
        let table = Table(Arc::new(Inner {
            folder: folder.clone(),
            rows: 0,
            keywords: Record::default(),
            columns: Vec::new(),
            content: Content::Plain(Vec::new()),
            renewals: AtomicU64::new(0),
            forgotten: AtomicU64::new(0),
        }));
        let request = |opens: usize| {
            let work = || (0..opens).try_for_each(|_| folder.open("table.f0").map(drop));
            table.steady(work).unwrap();
            table.renewals()
        };
        assert_eq!([0, 2, 0, 0, 1, 1, 0, 0].map(request), [0, 0, 1, 1, 1, 2, 3, 3]);
    }
}
