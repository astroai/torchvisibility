//! Disks and networks that take a while to answer. A program that asks for one piece after the other waits for each of
//! them, 50 milliseconds on some shared storage. Asked for all at once, they arrive together.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use bolide_base::{Result, Source, pool};

/// No more bytes than this are asked for before somebody reads them.
pub const WINDOW: u64 = 1 << 27;
/// Pieces that are closer than this are asked for as one.
const FAR_GAP: u64 = 1 << 18;
/// One question is about so many bytes of a long piece.
const LONG: u64 = 1 << 23;
/// Threads that wait for files at the same time.
const MOST_WAITING: usize = 24;
/// Milliseconds after a slow read in which others may be slow as well.
const WHILE: u64 = 2000;

/// A read that waits this long is a slow one.
const WAIT: Duration = Duration::from_micros(100);
/// No disk in the same machine takes so long. The bytes come through a network.
const FAR_WAIT: Duration = Duration::from_millis(2);

/// What the last reads say about the next ones. All files share this, because it is only a hint: asking for bytes that
/// are there already costs next to nothing.
struct Hint {
    /// When a read had to wait for the last time, in milliseconds of `now`.
    last: AtomicU64,
    until: AtomicU64,
}

static SLOW: Hint = Hint::new();
static FAR: Hint = Hint::new();

impl Hint {
    const fn new() -> Hint {
        Hint {
            last: AtomicU64::new(0),
            until: AtomicU64::new(0),
        }
    }

    /// A read had to wait. One alone says little, because the system can stop a program for a moment.
    fn notice(&self) {
        let now = now();
        if now.saturating_sub(self.last.swap(now, Ordering::Relaxed)) < WHILE {
            self.until.store(now + WHILE, Ordering::Relaxed);
        }
    }

    fn holds(&self) -> bool {
        match self.until.load(Ordering::Relaxed) {
            0 => false,
            until => now() < until,
        }
    }
}

/// Milliseconds, counted so that 0 is a while ago.
fn now() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64 + WHILE
}

/// Whether reads had to wait lately.
pub fn is_slow() -> bool {
    SLOW.holds()
}

/// Whether reads had to wait so long lately that it is worth to have threads that only open files.
pub fn is_far() -> bool {
    FAR.holds()
}

/// Read as if the files were behind a network.
pub fn expect_far() {
    for hint in [&SLOW, &FAR] {
        hint.until.store(now() + WHILE, Ordering::Relaxed);
    }
}

/// Read bytes, and remember when that takes longer than it does to copy them from the memory of the system.
pub fn read(source: &dyn Source, out: &mut [u8], at: u64) -> Result<()> {
    timed(out.len() as u64, || source.read_at(out, at))
}

fn timed(bytes: u64, read: impl FnOnce() -> Result<()>) -> Result<()> {
    let start = Instant::now();
    read()?;
    // Memory copies 2 GB in a second, and the slowest disk with a long piece gives a tenth of that.
    let (took, copy) = (start.elapsed(), Duration::from_nanos(bytes / 2));
    if took > WAIT + copy {
        SLOW.notice();
    }
    if took > FAR_WAIT + 10 * copy {
        FAR.notice();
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

/// The same for a whole file, or a small part of one, in memory of its own.
pub fn read_range(source: &dyn Source, range: Range<u64>) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    timed(range.end.saturating_sub(range.start), || {
        bytes = source.read_range(range)?;
        Ok(())
    })?;
    Ok(bytes)
}

/// Calls `ask` with every number below `n`, if files are far away at the moment. Opening a file is a question that nobody
/// can ask ahead of time, so many threads wait for the answers, however few processors there are.
pub fn ask_each(n: usize, ask: impl Fn(usize) + Sync) {
    if !is_far() {
        return;
    }
    let next = AtomicUsize::new(0);
    let work = || {
        while let i = next.fetch_add(1, Ordering::Relaxed)
            && i < n
        {
            ask(i);
        }
    };
    std::thread::scope(|scope| {
        for _ in 0..n.min(MOST_WAITING) {
            // Without more threads, there are fewer answers ahead of time.
            if std::thread::Builder::new().spawn_scoped(scope, work).is_err() {
                break;
            }
        }
    });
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
        if self.next < here {
            (self.next, self.open) = (here, 0);
        }
        if self.open < WINDOW / 2 && is_slow() {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A file that notes for what it is asked, and that nobody reads.
    #[derive(Default)]
    struct Questions(Mutex<Vec<Range<u64>>>);

    impl Source for Questions {
        fn size(&self) -> u64 {
            1 << 40
        }
        fn read_at(&self, _: &mut [u8], _: u64) -> Result<()> {
            Ok(())
        }
        fn prepare(&self, range: Range<u64>) {
            self.0.lock().unwrap().push(range);
        }
    }

    impl Questions {
        fn take(&self) -> Vec<Range<u64>> {
            std::mem::take(&mut self.0.lock().unwrap())
        }
    }

    #[test]
    fn near_pieces_are_one_question_and_no_more_than_the_window_is_open() {
        let file = Questions::default();
        let pieces = [
            0..100,
            1000..2000,
            1 << 30..(1 << 30) + 50,
            2 << 30..3 << 30,
            4 << 30..5 << 30,
        ];
        let mut ahead = Ahead::new(&file, &pieces, Clone::clone);
        expect_far();
        ahead.ask((0, 0), 100);
        let asked = file.take();
        assert_eq!(asked[..2], [0..2000, 1 << 30..(1 << 30) + 50]);
        let last = asked[2].clone();
        assert!(asked.len() == 3 && last.start == 2 << 30 && last.end - last.start <= WINDOW + LONG);
        // Nothing is asked for twice, and nothing new while there is enough.
        ahead.ask((1, 1000), 1000);
        assert!(file.take().is_empty());
        ahead.ask((3, 2 << 30), WINDOW);
        ahead.ask((3, (2 << 30) + WINDOW), 1);
        assert_eq!(file.take()[0].start, last.end);
        // Whoever is ahead of the questions does not ask for what is behind.
        ahead.ask((4, 4 << 30), WINDOW);
        assert_eq!(file.take()[0].start, 4 << 30);
    }

    #[test]
    fn every_part_is_read_and_asked_for_at_most_once() {
        for threads in [1, 4] {
            let (asked, done) = (Mutex::new(vec![0; 100]), Mutex::new(vec![0; 100]));
            expect_far();
            let ask = |i: usize| asked.lock().unwrap()[i] += 1;
            each_part((0..100).collect(), 1 << 22, threads, ask, |i: usize| {
                done.lock().unwrap()[i] += 1;
                Ok(())
            })
            .unwrap();
            assert!(done.lock().unwrap().iter().all(|&n| n == 1));
            let asked = asked.lock().unwrap();
            assert!(asked.iter().all(|&n| n < 2) && asked[threads..].iter().sum::<usize>() > 90);
        }
    }
}
