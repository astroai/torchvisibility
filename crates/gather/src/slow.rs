//! Disks and networks that take a while to answer. A program that asks for one piece after the other waits for each of
//! them, 50 milliseconds on some shared storage. Asked for all at once, they arrive together.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use bolide_base::{Result, Source, pool};

/// No more bytes than this are asked for before somebody reads them.
pub const WINDOW: u64 = 1 << 27;
/// Pieces that are closer than this are asked for as one.
const FAR_GAP: u64 = 1 << 18;
/// One question is about so many bytes of a long piece.
const LONG: u64 = 1 << 23;
/// Milliseconds after a slow read in which others may be slow as well.
const WHILE: u64 = 2000;

/// Until when reads count as slow, in milliseconds of `now`. All files share this, because it is only a hint: asking for
/// bytes that are there already costs next to nothing.
static SLOW_UNTIL: AtomicU64 = AtomicU64::new(0);

fn now() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Whether reads had to wait lately.
pub fn is_slow() -> bool {
    match SLOW_UNTIL.load(Ordering::Relaxed) {
        0 => false,
        until => now() < until,
    }
}

/// Read bytes, and remember when that takes longer than it does to copy them from the memory of the system.
pub fn read(source: &dyn Source, out: &mut [u8], at: u64) -> Result<()> {
    let start = Instant::now();
    source.read_at(out, at)?;
    if start.elapsed() > Duration::from_nanos(50_000 + out.len() as u64 / 2) {
        SLOW_UNTIL.store(now() + WHILE, Ordering::Relaxed);
    }
    Ok(())
}

/// Calls `read` with each part, on several threads and in order. While reads are slow, it calls `ask` with the numbers
/// of parts that come soon. Every part is about so many bytes of a file.
pub fn each_part<T: Send>(
    parts: Vec<T>,
    bytes: usize,
    threads: usize,
    ask: impl Fn(usize) + Sync,
    read: impl Fn(T) -> Result<()> + Sync,
) -> Result<()> {
    let ahead = (WINDOW as usize / bytes.max(1)).clamp(1, 512);
    let (n, asked) = (parts.len(), Mutex::new(0));
    pool::run_each(parts.into_iter().enumerate().collect(), threads, |(i, part)| {
        let end = (i + 1 + ahead).min(n);
        while is_slow() {
            // Every part is the question of one thread.
            let mut next = asked.lock().unwrap_or_else(PoisonError::into_inner);
            let mine = next.max(i + 1);
            if mine >= end {
                break;
            }
            *next = mine + 1;
            drop(next);
            ask(mine);
        }
        read(part)
    })
}

/// Asks for pieces of a file that are read in this order.
pub(crate) struct Ahead<'a, T> {
    source: &'a dyn Source,
    pieces: &'a [T],
    range: fn(&T) -> Range<u64>,
    /// The first byte that nobody has asked for: the number of its piece, and its place in the file.
    next: (usize, u64),
    /// Bytes that were asked for, and not read.
    open: u64,
}

impl<'a, T> Ahead<'a, T> {
    pub fn new(source: &'a dyn Source, pieces: &'a [T], range: fn(&T) -> Range<u64>) -> Self {
        Ahead {
            source,
            pieces,
            range,
            next: (0, 0),
            open: 0,
        }
    }

    /// Ask for what comes from here on: a piece, and a byte of the file in it. Then `count` bytes are read.
    pub fn ask(&mut self, here: (usize, u64), count: u64) {
        if self.open < WINDOW / 2 && is_slow() {
            if self.next < here {
                (self.next, self.open) = (here, 0);
            }
            self.fill();
        }
        self.open = self.open.saturating_sub(count);
    }

    pub fn fill(&mut self) {
        let mut together = 0..0;
        while self.open < WINDOW
            && let Some(piece) = self.pieces.get(self.next.0).map(self.range)
        {
            let start = self.next.1.max(piece.start);
            let end = piece.end.min(start.saturating_add(LONG));
            if together.is_empty() || start > together.end + FAR_GAP {
                self.prepare(together);
                together = start..end;
            } else {
                together.end = together.end.max(end);
            }
            self.open += end.saturating_sub(start);
            self.next = if end < piece.end {
                (self.next.0, end)
            } else {
                (self.next.0 + 1, 0)
            };
        }
        self.prepare(together);
    }

    fn prepare(&self, range: Range<u64>) {
        if !range.is_empty() {
            self.source.prepare(range);
        }
    }
}
