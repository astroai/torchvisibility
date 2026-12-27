//! Damages copies of real files in many ways, and reads what is left of them.
//!
//!     cargo run --example damage -- SEED SECONDS FILE...
//!
//! With 0 seconds, it does only the case of this seed. An error is fine. It prints every place in the code that panics,
//! once with the seed that leads there, and everything that takes long. Run it with a limit for memory (`ulimit -v`), so
//! that it also stops where a file could take all of it. The files are copied to `/dev/shm`.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use std::{env, fs, io, panic};

use casatable::{Rows, Section, Table};
use torchvisibility::{Observation, Quantity, Selection, Span};

/// More than this is not read at once.
const MOST: usize = 1 << 25;
const QUANTITIES: [Quantity; 11] = [
    Quantity::Vis,
    Quantity::Flags,
    Quantity::Weights,
    Quantity::Uvw,
    Quantity::Time,
    Quantity::IntegrationTime,
    Quantity::Antenna1,
    Quantity::Antenna2,
    Quantity::Field,
    Quantity::Scan,
    Quantity::Direction,
];

static PANICS: Mutex<BTreeMap<String, (usize, String)>> = Mutex::new(BTreeMap::new());

fn main() -> io::Result<()> {
    let mut arguments = env::args().skip(1);
    let mut number = || {
        arguments
            .next()
            .and_then(|text| text.parse::<u64>().ok())
            .expect("SEED SECONDS FILE...")
    };
    let (first, seconds) = (number(), number());
    let folder = PathBuf::from(format!("/dev/shm/damage-{}", std::process::id()));
    let copies: Vec<_> = arguments
        .enumerate()
        .map(|(i, path)| {
            let copy = folder
                .join(i.to_string())
                .join(Path::new(&path).file_name().expect("a file has a name"));
            copy_all(Path::new(&path), &copy).map(|()| copy)
        })
        .collect::<io::Result<_>>()?;
    let files: Vec<_> = copies.iter().map(|copy| files_in(copy)).collect::<io::Result<_>>()?;
    panic::set_hook(Box::new(|about| {
        let place = about.location().map(ToString::to_string).unwrap_or_default();
        let mut panics = PANICS.lock().unwrap();
        let known = panics.entry(place).or_insert_with(|| (0, about.to_string()));
        known.0 += 1;
    }));
    let (start, mut seed, mut opened) = (Instant::now(), first, 0);
    loop {
        let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let i = random.below(copies.len());
        let file = &files[i][random.below(files[i].len())];
        let before = fs::read(file)?;
        let mut bytes = before.clone();
        for _ in 0..1 + random.below(3) {
            damage(&mut bytes, &mut random);
        }
        fs::write(file, bytes)?;
        // When the process dies, this is how to find out why.
        fs::write(folder.join("seed"), format!("{seed} {}", file.display()))?;
        if random.below(2) == 0 {
            bolide_base::slow::expect_very_slow();
        }
        let (known, began) = (count(), Instant::now());
        let is_open = catch_unwind(AssertUnwindSafe(|| read(&copies[i], &mut random)));
        opened += usize::from(matches!(is_open, Ok(true)));
        if count() > known {
            println!("seed {seed}: a new panic with {}", file.display());
        }
        if began.elapsed() > Duration::from_secs(2) {
            println!("seed {seed}: {:?} with {}", began.elapsed(), file.display());
        }
        fs::write(file, before)?;
        seed += 1;
        if start.elapsed() >= Duration::from_secs(seconds) {
            break;
        }
    }
    let _ = panic::take_hook();
    for (times, text) in PANICS.lock().unwrap().values() {
        println!("{times} times: {text}");
    }
    println!(
        "{} cases, of which {opened} could be opened, and {} panics",
        seed - first,
        count()
    );
    fs::remove_dir_all(folder)
}

fn count() -> usize {
    PANICS.lock().unwrap().len()
}

fn copy_all(from: &Path, to: &Path) -> io::Result<()> {
    if !from.is_dir() {
        fs::create_dir_all(to.parent().expect("a file is in a folder"))?;
        return fs::copy(from, to).map(|_| ());
    }
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        copy_all(&entry.path(), &to.join(entry.file_name()))?;
    }
    Ok(())
}

fn files_in(path: &Path) -> io::Result<Vec<PathBuf>> {
    if !path.is_dir() {
        return Ok(vec![path.to_owned()]);
    }
    let mut files = Vec::new();
    for entry in fs::read_dir(path)? {
        files.extend(files_in(&entry?.path())?);
    }
    files.sort();
    Ok(files)
}

/// Numbers that look random, and are the same for the same seed.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 16
    }

    fn below(&mut self, end: usize) -> usize {
        if end == 0 {
            0
        } else {
            (self.next() % end as u64) as usize
        }
    }
}

fn damage(bytes: &mut Vec<u8>, random: &mut Random) {
    let length = bytes.len();
    if length < 8 {
        return bytes.push(random.next() as u8);
    }
    // The beginning and the end say what is where.
    let at = match random.below(8) {
        0..5 => random.below(length.min(1024)),
        5 => length - 1 - random.below(length.min(4096)),
        _ => random.below(length),
    };
    match random.below(8) {
        0 => bytes[at] = random.next() as u8,
        1 | 2 => bytes[at] ^= 1 << random.below(8),
        3 => bytes[at] = bytes[at].wrapping_add(1),
        4 | 5 => {
            const NUMBERS: [u32; 10] = [
                0,
                1,
                2,
                7,
                0x7fff_ffff,
                0x8000_0000,
                u32::MAX,
                0xffff,
                0x1000_0000,
                0x7ff8_0000,
            ];
            let number = NUMBERS[random.below(NUMBERS.len())];
            let number = if random.below(2) == 0 {
                number.to_be_bytes()
            } else {
                number.to_le_bytes()
            };
            for (byte, new) in bytes[at..].iter_mut().zip(number) {
                *byte = new;
            }
        }
        6 => bytes.truncate(at),
        _ => {
            let (from, n) = (random.below(length), random.below(64));
            let piece: Vec<_> = bytes[from..].iter().take(n).copied().collect();
            bytes.splice(at..(at + n).min(length), piece);
        }
    }
}

/// Everything that one can do with a file. It says whether the file could be opened.
fn read(path: &Path, random: &mut Random) -> bool {
    if let Ok(table) = Table::open(path) {
        read_table(&table, random);
        let subtables: Vec<_> = table.subtables().map(str::to_owned).collect();
        subtables
            .iter()
            .filter_map(|name| table.subtable(name).ok())
            .for_each(|table| read_table(&table, random));
    }
    let Ok(observation) = Observation::open(path) else {
        return false;
    };
    let _ = observation.fields.get();
    let mut memory = Vec::new();
    for part in &observation.parts {
        let (rows, channels, polarizations) = (part.rows, part.channels(), part.polarizations.len());
        let some = |length: usize, random: &mut Random| {
            let start = random.below(length);
            Span {
                start,
                count: (length - start).min(1 + random.below(length)),
                step: 1,
            }
        };
        for data in 0..part.data.len().max(1) {
            let start = random.next() % rows.max(1);
            let end = rows.min(start + 1 + random.next() % 5000);
            let selection = Selection {
                rows: if random.below(3) == 0 {
                    Rows::List(vec![start, rows - 1, start].into())
                } else {
                    Rows::Range(start..end)
                },
                channels: some(channels, random),
                polarizations: some(polarizations, random),
                data,
            };
            for quantity in QUANTITIES.into_iter().filter(|&quantity| part.has(quantity, data)) {
                let dtype = part.dtype(quantity, data);
                let size = part
                    .shape(quantity, &selection)
                    .into_iter()
                    .try_fold(dtype.size(), usize::checked_mul);
                let Some(size) = size.filter(|&size| size <= MOST) else {
                    continue;
                };
                memory.resize(size, 0);
                let _ = part.read(&selection, vec![(quantity, dtype, &mut memory)], 1);
            }
        }
    }
    true
}

fn read_table(table: &Table, random: &mut Random) {
    let rows = table.rows();
    let start = random.next() % rows.max(1);
    let part = Rows::Range(start..rows.min(start + 1 + random.next() % 3000));
    let mut memory = Vec::new();
    for about in table.columns() {
        let Ok(column) = table.column(&about.name) else {
            continue;
        };
        let Ok(dtype) = column.dtype() else {
            let _ = column.strings(&part);
            continue;
        };
        let Ok(Some(shape)) = column.shape(start) else { continue };
        let size = shape
            .iter()
            .try_fold(dtype.size() * part.len(), |all, &n| all.checked_mul(n));
        let Some(size) = size.filter(|&size| size <= MOST) else {
            continue;
        };
        memory.resize(size, 0);
        let _ = column.read(&part, &Section::all(&shape), &mut memory, 1);
    }
}
