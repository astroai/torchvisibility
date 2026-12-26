//! Which chunks a read needs, and where their values go.

use std::collections::HashMap;
use std::ops::Range;

use bolide_base::slow::{WINDOW, is_slow, may_be_very_slow, wait_for_all};
use bolide_base::{DType, Element, Result, Source, pool};
use gather::{Block, Encoding, Gather, each_part, meanwhile};

use crate::codec::{Codec, Desk, PART, Stored, fetch};
use crate::error::{argument, damaged, unsupported};
use crate::{Array, Kind};

/// With more tasks than this for each thread, it is worth to find out first how slow the files are.
const MANY: usize = 4;

/// `count` places along an axis, from `start` on, and `step` apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub count: usize,
    pub step: usize,
}

impl Span {
    /// Everything in an array of this shape.
    pub fn whole(shape: &[usize]) -> Vec<Span> {
        shape.iter().map(|&count| Span::first(count)).collect()
    }

    /// The first places of an axis.
    pub fn first(count: usize) -> Span {
        Span {
            start: 0,
            count,
            step: 1,
        }
    }

    /// The places of this span that lie in a chunk: which of them these are, and where they are in the chunk.
    fn inside(&self, chunk: usize, length: usize) -> (Range<usize>, Span) {
        let (begin, end) = (chunk * length, (chunk + 1) * length);
        let before = |place: usize| place.saturating_sub(self.start).div_ceil(self.step).min(self.count);
        let range = before(begin)..before(end);
        let inner = Span {
            start: (self.start + range.start * self.step).saturating_sub(begin),
            count: range.len(),
            step: self.step,
        };
        (range, inner)
    }

    /// The chunks that hold any of these places.
    fn chunks(&self, length: usize) -> impl Iterator<Item = usize> + use<> {
        let chunks: Vec<_> = match self.count {
            0 => Vec::new(),
            // With wide steps, there can be chunks without a place.
            n if self.step > length => (0..n).map(|i| (self.start + i * self.step) / length).collect(),
            n => (self.start / length..=(self.start + (n - 1) * self.step) / length).collect(),
        };
        chunks.into_iter()
    }
}

/// Some rows of the result that follow each other and come from one chunk.
struct Piece<'a> {
    /// The place of the first of them among all rows.
    first: usize,
    out: &'a mut [u8],
}

/// What one thread does: rows that lie in the same chunks, and a range of the first axis behind them.
struct Task<'a> {
    /// The chunks, along the axes of the rows.
    place: Vec<usize>,
    /// The part of the section that this is about.
    range: Range<usize>,
    pieces: Vec<Piece<'a>>,
}

/// The same bytes of every row: where they are in the chunk, where they go in the result, and how many they are.
struct Run {
    from: usize,
    to: usize,
    size: usize,
}

impl Array {
    /// All numbers of a small array.
    pub fn values<T: Element>(&self) -> Result<Vec<T>> {
        let dtype = self.dtype()?;
        if dtype != T::DTYPE {
            let (name, wanted) = (dtype.name(), T::DTYPE.name());
            return Err(unsupported!(
                "{}: its type is {name}, and should be {wanted}",
                self.path().display()
            ));
        }
        let mut values = bolide_base::Array::new(dtype, &self.shape)?;
        self.read(&Span::whole(&self.shape), values.bytes_mut(), 1)?;
        Ok(values.numbers::<T>().to_vec())
    }

    /// Read a part of the array: a span of every axis.
    pub fn read(&self, spans: &[Span], out: &mut [u8], threads: usize) -> Result<()> {
        self.check(0, spans)?;
        let Some((first, rest)) = spans.split_first() else {
            return self.read_rows(0, &[0], &[], out, threads);
        };
        let rows: Vec<_> = (0..first.count)
            .map(|i| (first.start + i * first.step) as u64)
            .collect();
        self.read_rows(1, &rows, rest, out, threads)
    }

    fn check(&self, axes: usize, section: &[Span]) -> Result<()> {
        if axes + section.len() != self.shape.len() {
            let text = format!(
                "the array has {} axes, and not {}",
                self.shape.len(),
                axes + section.len()
            );
            return Err(argument!("{}: {text}", self.path().display()));
        }
        for (span, &length) in section.iter().zip(&self.shape[axes..]) {
            let last = span.count.saturating_sub(1).checked_mul(span.step);
            let last = last.and_then(|n| n.checked_add(span.start));
            if span.step == 0 || span.count > 0 && last.is_none_or(|last| last >= length) {
                return Err(argument!(
                    "{}: {span:?} is not inside of an axis of {length}",
                    self.path().display()
                ));
            }
        }
        Ok(())
    }

    /// Read rows, each of which is one place on the first `axes` axes, and a span of every other axis. The rows are
    /// counted as if those first axes were one: with 10 times and 45 baselines, row 50 is time 1 and baseline 5.
    pub fn read_rows(&self, axes: usize, rows: &[u64], section: &[Span], out: &mut [u8], threads: usize) -> Result<()> {
        self.check(axes, section)?;
        let read = Read {
            array: self,
            axes,
            rows,
            section,
            size: self.size()?,
        };
        read.all(out, threads).map_err(|error| error.at(self.path().display()))
    }
}

impl Array {
    /// If reads are slow at the moment, ask the system for the first chunk, which is all of a small array.
    pub fn ask(&self) {
        if let (true, Ok(Some(file))) = (is_slow(), self.chunk(&vec![0; self.shape.len()], usize::MAX)) {
            file.prepare(0..file.size().min(WINDOW));
        }
    }

    /// If reads are slow at the moment, ask the system to get the chunks ready that [`Array::read_rows`] needs for the
    /// same. It does not ask for more than makes sense.
    pub fn ask_rows(&self, axes: usize, rows: &[u64], section: &[Span]) {
        let (true, Ok(()), Ok(size)) = (is_slow(), self.check(axes, section), self.size()) else {
            return;
        };
        let read = Read {
            array: self,
            axes,
            rows,
            section,
            size,
        };
        let mut places: Vec<_> = rows.iter().map(|&row| read.place(row).0).collect();
        places.dedup();
        let files = places
            .iter()
            .flat_map(|&place| read.files(&read.unfold(place), section));
        read.ask(&files.take(read.window()).collect::<Vec<_>>());
    }
}

/// One call of [`Array::read_rows`].
struct Read<'a> {
    array: &'a Array,
    axes: usize,
    rows: &'a [u64],
    section: &'a [Span],
    /// Bytes of a value.
    size: usize,
}

impl Read<'_> {
    fn all(&self, out: &mut [u8], threads: usize) -> Result<()> {
        let count = self.array.shape[..self.axes].iter().product::<usize>() as u64;
        if let Some(row) = self.rows.iter().find(|&&row| row >= count) {
            return Err(argument!("there is no row {row}, because there are {count}"));
        }
        let row_bytes = self.size * self.section.iter().map(|span| span.count).product::<usize>();
        if out.len() != self.rows.len() * row_bytes {
            return Err(argument!(
                "{} bytes do not fit into {}",
                self.rows.len() * row_bytes,
                out.len()
            ));
        }
        if out.is_empty() {
            return Ok(());
        }
        let tasks = self.tasks(out, row_bytes, threads);
        // Few large chunks are done one after the other, with all threads on the blocks of each.
        if tasks.len() < threads && self.array.codec == Codec::Blosc {
            return tasks.into_iter().try_for_each(|task| self.run(task, threads));
        }
        // Every task reads as many files as the others, apart from those at the end.
        let each = self.files(&tasks[0].place, &self.section_of(&tasks[0].range)).len();
        let (mut tasks, mut is_first) = (tasks.into_iter(), true);
        while tasks.len() > 0 {
            // The threads that decode chunks are too few to wait until all files are open, if those are far away. Then
            // many others go ahead of them. Whether files are far away is known after a few.
            let is_far = may_be_very_slow();
            let count = match is_first {
                _ if is_far => self.window().div_ceil(each),
                true if tasks.len() > MANY * threads => threads,
                _ => tasks.len(),
            };
            is_first = false;
            let some: Vec<_> = tasks.by_ref().take(count).collect();
            let places: Vec<_> = some
                .iter()
                .map(|task| (task.place.clone(), task.range.clone()))
                .collect();
            let files = |(place, range): &(Vec<usize>, Range<usize>)| self.files(place, &self.section_of(range));
            if is_far {
                let ask = || self.ask(&places.iter().flat_map(files).collect::<Vec<_>>());
                meanwhile(ask, || pool::run_each(some, threads, |task| self.run(task, 1)))?;
            } else {
                let ask = |i: usize| self.ask(&files(&places[i]));
                each_part(some, each * self.chunk_bytes(), threads, ask, |task| self.run(task, 1))?;
            }
        }
        Ok(())
    }

    fn chunk_bytes(&self) -> usize {
        self.array.chunks.iter().product::<usize>() * self.size
    }

    /// Nobody asks for more chunks than this before the first of them is read.
    fn window(&self) -> usize {
        (WINDOW as usize / self.chunk_bytes().max(1)).clamp(1, 4096)
    }

    /// The section with only this range of its first axis.
    fn section_of(&self, range: &Range<usize>) -> Vec<Span> {
        let mut section = self.section.to_vec();
        if let Some(span) = section.first_mut() {
            span.start += range.start * span.step;
            span.count = range.len();
        }
        section
    }

    /// The chunks that a section needs at this place of the rows. Each is a file.
    fn files(&self, place: &[usize], section: &[Span]) -> Vec<Vec<usize>> {
        let trailing = chunks_of(section, &self.array.chunks[self.axes..]).into_iter();
        trailing.map(|trailing| [place, &trailing].concat()).collect()
    }

    /// Ask the system for these chunks. If that fails, so will reading.
    fn ask(&self, files: &[Vec<usize>]) {
        let asked = wait_for_all(files.len(), |i| {
            if let Some(file) = self.array.chunk(&files[i], usize::MAX)? {
                file.prepare(0..file.size().min(WINDOW));
            }
            Ok(())
        });
        drop(asked);
    }

    /// The chunk that has a row, and which row of that chunk it is. Both are counted as if the axes of the rows were one.
    fn place(&self, row: u64) -> (usize, usize) {
        let (shape, chunks) = (&self.array.shape, &self.array.chunks);
        let (mut rest, mut chunk, mut chunk_step, mut inside, mut step) = (row as usize, 0, 1, 0, 1);
        for axis in (0..self.axes).rev() {
            let i = rest % shape[axis];
            rest /= shape[axis];
            chunk += i / chunks[axis] * chunk_step;
            chunk_step *= shape[axis].div_ceil(chunks[axis]);
            inside += i % chunks[axis] * step;
            step *= chunks[axis];
        }
        (chunk, inside)
    }

    /// The place of a chunk on each axis of the rows.
    fn unfold(&self, mut chunk: usize) -> Vec<usize> {
        let mut place = vec![0; self.axes];
        for axis in (0..self.axes).rev() {
            let count = self.array.shape[axis].div_ceil(self.array.chunks[axis]);
            place[axis] = chunk % count;
            chunk /= count;
        }
        place
    }

    /// Share the result out among the chunks. Each task gets what it writes to, and nobody else has that.
    fn tasks<'b>(&self, out: &'b mut [u8], row_bytes: usize, threads: usize) -> Vec<Task<'b>> {
        let whole = 0..self.section.first().map_or(1, |span| span.count);
        let mut tasks: Vec<Task> = Vec::new();
        let (mut known, mut rest, mut first) = (HashMap::new(), out, 0);
        while first < self.rows.len() {
            let (chunk, _) = self.place(self.rows[first]);
            let n = self.rows[first..]
                .iter()
                .take_while(|&&row| self.place(row).0 == chunk)
                .count();
            let (piece, after) = rest.split_at_mut(n * row_bytes);
            rest = after;
            let task = *known.entry(chunk).or_insert_with(|| {
                tasks.push(Task {
                    place: self.unfold(chunk),
                    range: whole.clone(),
                    pieces: Vec::new(),
                });
                tasks.len() - 1
            });
            tasks[task].pieces.push(Piece { first, out: piece });
            first += n;
        }
        let Some(span) = self.section.first() else { return tasks };
        let length = self.array.chunks[self.axes];
        let ranges: Vec<_> = span.chunks(length).map(|chunk| span.inside(chunk, length).0).collect();
        if tasks.len() >= threads || ranges.len() < 2 {
            return tasks;
        }
        // There are too few of them, so each is divided along the next axis.
        let bytes = row_bytes / span.count;
        let mut parts: Vec<Task> = Vec::new();
        for task in tasks {
            let before = parts.len();
            parts.extend(ranges.iter().map(|range| Task {
                place: task.place.clone(),
                range: range.clone(),
                pieces: Vec::new(),
            }));
            for piece in task.pieces {
                for (i, mut row) in piece.out.chunks_mut(row_bytes).enumerate() {
                    for part in &mut parts[before..] {
                        let (out, after) = row.split_at_mut(part.range.len() * bytes);
                        row = after;
                        part.pieces.push(Piece {
                            first: piece.first + i,
                            out,
                        });
                    }
                }
            }
        }
        parts
    }

    fn run(&self, task: Task, threads: usize) -> Result<()> {
        Desk::with(|desk| self.run_at(desk, task, threads))
    }

    fn run_at(&self, desk: &mut Desk, task: Task, threads: usize) -> Result<()> {
        let array = self.array;
        let Task {
            place,
            range,
            mut pieces,
        } = task;
        let section = self.section_of(&range);
        let chunk_bytes = array.chunks.iter().product::<usize>() * self.size;
        let row_bytes = array.chunks[self.axes..].iter().product::<usize>() * self.size;
        // The rows of the chunk, for every row of the pieces.
        let out_bytes = section.iter().map(|span| span.count).product::<usize>() * self.size;
        let inside: Vec<Vec<usize>> = pieces
            .iter()
            .map(|piece| {
                let rows = &self.rows[piece.first..][..piece.out.len() / out_bytes];
                rows.iter().map(|&row| self.place(row).1).collect()
            })
            .collect();
        let mut wanted: Vec<usize> = inside.concat();
        wanted.sort_unstable();
        for trailing in chunks_of(&section, &array.chunks[self.axes..]) {
            let runs = self.runs(&section, &trailing);
            let place = [&*place, &*trailing].concat();
            // A chunk that does not get shorter is still not much longer than its values.
            let most = chunk_bytes.saturating_add(chunk_bytes / 8 + (1 << 16));
            let Some(file) = array.chunk(&place, most)? else {
                let row = array.fill.repeat(row_bytes / self.size);
                for piece in &mut pieces {
                    piece.out.chunks_mut(out_bytes).for_each(|out| copy(&row, out, &runs));
                }
                continue;
            };
            let first = runs.first().map_or(0, |run| run.from);
            let last = runs.last().map_or(0, |run| run.from + run.size);
            let is_wanted = |block: Range<usize>| {
                let row = wanted.partition_point(|row| row * row_bytes + last <= block.start);
                wanted.get(row).is_some_and(|row| row * row_bytes + first < block.end)
            };
            let parts = match array.codec.stored(&file, chunk_bytes, &is_wanted)? {
                Stored::Packed(parts) => parts,
                Stored::Plain(base) => {
                    self.gather(&file, base, &section, &trailing, (&mut pieces, &inside), threads)?;
                    continue;
                }
            };
            // Zstandard makes the most out of chunks that are all the same, with 4 bytes for 128 kilobytes.
            let size = file.size() as usize;
            if chunk_bytes >> 16 > size {
                return Err(damaged!("a chunk of {chunk_bytes} bytes has only {size} in its file"));
            }
            let bytes = desk.packed.sized(size)?;
            fetch(&file, &parts, bytes, threads)?;
            let (decoder, bytes) = (&mut desk.decoder, &*bytes);
            let right = |size| match size {
                size if size == chunk_bytes => Ok(()),
                size => Err(damaged!("a chunk has {size} bytes, and should have {chunk_bytes}")),
            };
            // The result can take the chunk as it is, if it wants all of it in this order.
            if let ([piece], [rows], [run]) = (&mut *pieces, &*inside, &*runs)
                && run.size == row_bytes
                && out_bytes == row_bytes
                && rows.len() * row_bytes == chunk_bytes
                && rows.iter().enumerate().all(|(i, &row)| i == row)
            {
                let done = array.codec.decode(decoder, bytes, piece.out, threads, &|_| true);
                done.and_then(right)?;
                continue;
            }
            let chunk = desk.chunk.sized(chunk_bytes)?;
            let done = array.codec.decode(decoder, bytes, chunk, threads, &is_wanted);
            done.and_then(right)?;
            for (piece, rows) in pieces.iter_mut().zip(&inside) {
                for (out, row) in piece.out.chunks_mut(out_bytes).zip(rows) {
                    copy(&chunk[row * row_bytes..][..row_bytes], out, &runs);
                }
            }
        }
        let unit = array.kind.unit();
        if array.is_swapped && unit > 1 {
            pieces.iter_mut().for_each(|piece| swap(piece.out, unit));
        }
        // Tensors of booleans hold nothing but 0 and 1.
        if array.kind == Kind::Number(DType::Bool) {
            let values = pieces.iter_mut().flat_map(|piece| piece.out.iter_mut());
            values.for_each(|value| *value = u8::from(*value != 0));
        }
        Ok(())
    }

    /// Read rows of a chunk whose file has the values as they are, from the byte `base` on.
    fn gather(
        &self,
        file: &dyn Source,
        base: u64,
        section: &[Span],
        place: &[usize],
        (pieces, inside): (&mut [Piece], &[Vec<usize>]),
        threads: usize,
    ) -> Result<()> {
        // One row, first of all. Then `near` and `far` are the values of a row of the chunk, and of the result.
        let mut row = Block::run(base, 0, 0, 1);
        let (mut near, mut far) = (1, 1);
        for (axis, &length) in self.array.chunks[self.axes..].iter().enumerate().rev() {
            let (range, inner) = section[axis].inside(place[axis], length);
            row.from += (inner.start * near) as u64;
            row.to += range.start * far;
            row.repeat(inner.count, (inner.step * near) as u64, far);
            near *= length;
            far *= section[axis].count;
        }
        let (row_bytes, encoding) = (
            far * self.size,
            Encoding::Plain {
                size: self.size,
                swapped: None,
            },
        );
        let step = if threads < 2 {
            usize::MAX / row_bytes
        } else {
            (PART / row_bytes).max(1)
        };
        let parts = pieces
            .iter_mut()
            .zip(inside)
            .flat_map(|(piece, rows)| rows.chunks(step).zip(piece.out.chunks_mut(step * row_bytes)))
            .collect::<Vec<_>>();
        let read = |rows: &[usize], out: Option<&mut [u8]>| {
            let (mut gather, mut done) = (Gather::new(file, encoding, out), 0);
            for run in rows.chunk_by(|a, b| a + 1 == *b) {
                let mut block = row.clone();
                block.from += (run[0] * near) as u64;
                block.to += done * far;
                block.repeat(run.len(), near as u64, far);
                gather.add(block)?;
                done += run.len();
            }
            gather.finish()
        };
        let rows: Vec<_> = parts.iter().map(|(rows, _)| *rows).collect();
        each_part(
            parts,
            PART,
            threads,
            |i| drop(read(rows[i], None)),
            |(rows, out)| read(rows, Some(out)),
        )
    }

    /// The bytes of a row that a chunk has, by its place along the axes behind the rows. They come in the order of the
    /// chunk.
    fn runs(&self, section: &[Span], place: &[usize]) -> Vec<Run> {
        let chunks = &self.array.chunks[self.axes..];
        let mut runs = vec![Run {
            from: 0,
            to: 0,
            size: self.size,
        }];
        // Bytes from one place of an axis to the next, in the chunk and in the result.
        let (mut near, mut far) = (self.size, self.size);
        for axis in (0..section.len()).rev() {
            let (range, inner) = section[axis].inside(place[axis], chunks[axis]);
            let is_run = |run: &Run| run.size == near && near == far;
            if let [run] = &mut *runs
                && is_run(run)
                && inner.step == 1
            {
                *run = Run {
                    from: run.from + inner.start * near,
                    to: run.to + range.start * far,
                    size: inner.count * near,
                };
            } else {
                let places = (0..inner.count).map(|i| ((inner.start + i * inner.step) * near, (range.start + i) * far));
                let copies = places.flat_map(|(from, to)| {
                    runs.iter().map(move |run| Run {
                        from: run.from + from,
                        to: run.to + to,
                        size: run.size,
                    })
                });
                runs = copies.collect();
            }
            near *= chunks[axis];
            far *= section[axis].count;
        }
        runs
    }
}

/// The places of all chunks that a section needs.
fn chunks_of(section: &[Span], chunks: &[usize]) -> Vec<Vec<usize>> {
    let mut places = vec![Vec::new()];
    for (span, &length) in section.iter().zip(chunks) {
        let longer = |place: &Vec<usize>| {
            let place = place.clone();
            span.chunks(length).map(move |chunk| [&*place, &[chunk]].concat())
        };
        places = places.iter().flat_map(longer).collect();
    }
    places
}

fn copy(from: &[u8], out: &mut [u8], runs: &[Run]) {
    match runs {
        // All runs have the same size, and mostly it is the one of a few values.
        [first, _, ..] if first.size == 4 => copy_sized::<4>(from, out, runs),
        [first, _, ..] if first.size == 8 => copy_sized::<8>(from, out, runs),
        [first, _, ..] if first.size == 16 => copy_sized::<16>(from, out, runs),
        _ => {
            for run in runs {
                out[run.to..][..run.size].copy_from_slice(&from[run.from..][..run.size]);
            }
        }
    }
}

fn copy_sized<const N: usize>(from: &[u8], out: &mut [u8], runs: &[Run]) {
    for run in runs {
        out[run.to..][..N].copy_from_slice(&from[run.from..][..N]);
    }
}

fn swap(bytes: &mut [u8], unit: usize) {
    match unit {
        2 => bytes
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .for_each(|value| value.reverse()),
        4 => bytes
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .for_each(|value| value.reverse()),
        8 => bytes
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .for_each(|value| value.reverse()),
        _ => {}
    }
}
