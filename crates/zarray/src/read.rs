//! Which chunks a read needs, and where their values go.

use std::cell::RefCell;
use std::collections::HashMap;
use std::iter;
use std::ops::Range;
use std::sync::Arc;

use bolide_base::slow::{WINDOW, is_slow, may_be_very_slow, wait_for_all};
use bolide_base::steady::{print, steady_by};
use bolide_base::{DType, Element, Result, Version, memory, pool};
use gather::{Block, Encoding, Gather, Goal, Origin, each_part, meanwhile, past_the_cache};
use torchhdf5_codecs::Buffer;

use crate::ahead::{self, Ahead};
use crate::chunk::{Chunk, FAR, Opened};
use crate::codec::{Blocks, Codec, Desk, Layout, PART, Room, fetch};
use crate::error::{argument, damaged, unsupported};
use crate::far::Asked;
use crate::kept::{Found, Kept};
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
    /// Which rows of the chunk they are.
    rows: Vec<Range<usize>>,
    out: &'a mut [u8],
}

/// Rows that follow each other in a chunk as they do in the result.
struct Strip {
    chunk: usize,
    rows: Range<usize>,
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
pub struct Run {
    pub from: usize,
    pub to: usize,
    pub size: usize,
}

/// What a request wants from a chunk.
struct Wanted<'a> {
    /// Some rows, in order, and each of them once.
    rows: &'a [Range<usize>],
    row_bytes: usize,
    /// Of each row, nothing in front of these bytes or behind them.
    part: Range<usize>,
}

impl Wanted<'_> {
    /// What it needs from the first row that ends behind this byte.
    fn next(&self, byte: usize) -> Option<Range<usize>> {
        let first = byte
            .checked_sub(self.part.end)
            .map_or(0, |byte| byte / self.row_bytes + 1);
        let rows = self.rows.get(self.rows.partition_point(|rows| rows.end <= first))?;
        let row = rows.start.max(first) * self.row_bytes;
        Some(row + self.part.start..row + self.part.end)
    }

    /// The numbers of the blocks that it needs, if each of them has so many bytes.
    fn blocks(&self, size: usize) -> Vec<usize> {
        let (mut blocks, mut next) = (Vec::new(), 0);
        while let Some(bytes) = self.next(next * size) {
            blocks.extend(next.max(bytes.start / size)..bytes.end.div_ceil(size));
            next = bytes.end.div_ceil(size);
        }
        blocks
    }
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
            opened: Opened::default(),
        };
        let mut read = read;
        read.all(out, threads).map_err(|error| error.at(self.path().display()))
    }
}

impl Array {
    /// Ask for the first chunk, which is all of a small array: the server, or the system if reads are slow at the moment.
    /// What comes from a server is only there for as long as somebody has the answer.
    pub fn ask(&self) -> Vec<Asked> {
        let place = vec![0; self.shape.len()];
        if let Some(far) = &self.far {
            let asked = self.ask_for(far, &[place], &Opened::default());
            return asked.unwrap_or_default().into_iter().flatten().collect();
        }
        let first = || self.chunk(&place, &Opened::default());
        if let (true, Ok(Some(chunk))) = (is_slow(), first()) {
            chunk.prepare(0..chunk.size().min(WINDOW));
        }
        Vec::new()
    }

    /// Ask in the same way for the chunks that [`Array::read_rows`] needs for the same, but for no more than makes sense.
    pub fn ask_rows(&self, axes: usize, rows: &[u64], section: &[Span]) -> Vec<Asked> {
        let makes_sense = self.far.is_some() || is_slow();
        let (true, Ok(()), Ok(size)) = (makes_sense, self.check(axes, section), self.size()) else {
            return Vec::new();
        };
        let read = Read {
            array: self,
            axes,
            rows,
            section,
            size,
            opened: Opened::default(),
        };
        let mut places: Vec<_> = read.strips().iter().map(|strip| strip.chunk).collect();
        places.dedup();
        let files = places
            .iter()
            .flat_map(|&place| read.chunks(&read.unfold(place), section));
        if let Some(far) = &self.far {
            let files = files.filter(|place| !read.is_here(place));
            let files: Vec<_> = files.take(ahead::window(read.chunk_bytes())).collect();
            let asked = self.ask_for(far, &files, &read.opened);
            return asked.unwrap_or_default().into_iter().flatten().collect();
        }
        read.ask(&files.take(read.window()).collect::<Vec<_>>());
        Vec::new()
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
    opened: Opened,
}

impl Read<'_> {
    fn all(&mut self, out: &mut [u8], threads: usize) -> Result<()> {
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
        if let Some(far) = &self.array.far {
            let places = tasks
                .iter()
                .flat_map(|task| self.chunks(&task.place, &self.section_of(&task.range)));
            let places: Vec<_> = places.filter(|place| !self.is_here(place)).collect();
            self.array.find_shards(far, &places, &self.opened)?;
            self.opened.ahead = Some(Ahead::new(places, ahead::window(self.chunk_bytes())));
        }
        // Few large chunks are done one after the other, with all threads on the blocks of each.
        if tasks.len() < threads && self.array.codecs.codec == Codec::Blosc {
            return tasks.into_iter().try_for_each(|task| self.run(task, threads));
        }
        if self.array.far.is_some() {
            return pool::run_each(tasks, threads, |task| self.run(task, 1));
        }
        // Every task reads as many files as the others, apart from those at the end.
        let each = self.chunks(&tasks[0].place, &self.section_of(&tasks[0].range)).len();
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
            let files = |(place, range): &(Vec<usize>, Range<usize>)| self.chunks(place, &self.section_of(range));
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

    /// Whether a chunk from a server is here already, or at least a part of it.
    fn is_here(&self, place: &[usize]) -> bool {
        let number = self.array.number(place);
        self.array.kept.has((number, 0)) || self.array.kept.packed(number).is_some()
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

    /// The places of the chunks that a section needs at this place of the rows.
    fn chunks(&self, place: &[usize], section: &[Span]) -> Vec<Vec<usize>> {
        let trailing = chunks_of(section, &self.array.chunks[self.axes..]).into_iter();
        trailing.map(|trailing| [place, &trailing].concat()).collect()
    }

    /// Ask the system for these chunks. If that fails, so will reading.
    fn ask(&self, places: &[Vec<usize>]) {
        let asked = wait_for_all(places.len(), |i| {
            if let Some(chunk) = self.array.chunk(&places[i], &self.opened)? {
                chunk.prepare(0..chunk.size().min(WINDOW));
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

    /// All rows, in the order of the result.
    fn strips(&self) -> Vec<Strip> {
        let last = self.axes.checked_sub(1);
        let (length, chunk) = last.map_or((1, 1), |axis| (self.array.shape[axis], self.array.chunks[axis]));
        let mut strips: Vec<Strip> = Vec::new();
        let mut rest = self.rows;
        while let [row, ..] = *rest {
            let along = row as usize % length;
            let most = (chunk - along % chunk).min(length - along);
            let n = rest
                .iter()
                .take(most)
                .zip(row..)
                .take_while(|(row, next)| *row == next)
                .count();
            rest = &rest[n..];
            let (chunk, inside) = self.place(row);
            match strips.last_mut() {
                Some(strip) if strip.chunk == chunk && strip.rows.end == inside => strip.rows.end += n,
                _ => strips.push(Strip {
                    chunk,
                    rows: inside..inside + n,
                }),
            }
        }
        strips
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
        let (mut known, mut rest) = (HashMap::new(), out);
        for strips in self.strips().chunk_by(|a, b| a.chunk == b.chunk) {
            let n: usize = strips.iter().map(|strip| strip.rows.len()).sum();
            let (out, after) = rest.split_at_mut(n * row_bytes);
            rest = after;
            let task = *known.entry(strips[0].chunk).or_insert_with(|| {
                tasks.push(Task {
                    place: self.unfold(strips[0].chunk),
                    range: whole.clone(),
                    pieces: Vec::new(),
                });
                tasks.len() - 1
            });
            tasks[task].pieces.push(Piece {
                rows: strips.iter().map(|strip| strip.rows.clone()).collect(),
                out,
            });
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
                let rows = piece.rows.into_iter().flatten();
                for (row, mut out) in rows.zip(piece.out.chunks_mut(row_bytes)) {
                    for part in &mut parts[before..] {
                        let (one, after) = out.split_at_mut(part.range.len() * bytes);
                        out = after;
                        part.pieces.push(Piece {
                            rows: iter::once(row..row + 1).collect(),
                            out: one,
                        });
                    }
                }
            }
        }
        parts
    }

    fn run(&self, task: Task, threads: usize) -> Result<()> {
        let array = self.array;
        let Task {
            place,
            range,
            mut pieces,
        } = task;
        let section = self.section_of(&range);
        let row_bytes = array.chunks[self.axes..].iter().product::<usize>() * self.size;
        let out_bytes = section.iter().map(|span| span.count).product::<usize>() * self.size;
        let mut rows: Vec<_> = pieces.iter().flat_map(|piece| piece.rows.iter().cloned()).collect();
        rows.sort_unstable_by_key(|rows| rows.start);
        rows.dedup_by(|next, last| {
            let is_near = next.start <= last.end;
            last.end = if is_near { last.end.max(next.end) } else { last.end };
            is_near
        });
        for trailing in chunks_of(&section, &array.chunks[self.axes..]) {
            let runs = self.runs(&section, &trailing);
            let place = [&*place, &*trailing].concat();
            let first = runs.first().map_or(0, |run| run.from);
            let last = runs.last().map_or(0, |run| run.from + run.size);
            let mut part = Part {
                kept: &array.kept,
                number: array.number(&place),
                chunk_bytes: self.chunk_bytes(),
                out_bytes,
                wanted: Wanted {
                    rows: &rows,
                    row_bytes,
                    part: first..last,
                },
                runs,
                pieces: &mut pieces,
            };
            self.read_part(&place, &trailing, &section, &mut part, threads)?;
        }
        let unit = array.kind.unit();
        if array.codecs.is_swapped && unit > 1 {
            pieces.iter_mut().for_each(|piece| swap(piece.out, unit));
        }
        // Tensors of booleans hold nothing but 0 and 1.
        if array.kind == Kind::Number(DType::Bool) {
            let values = pieces.iter_mut().flat_map(|piece| piece.out.iter_mut());
            values.for_each(|value| *value = u8::from(*value != 0));
        }
        Ok(())
    }

    /// Read what is wanted of a chunk, and read it again if another program changes its file meanwhile.
    fn read_part(
        &self,
        place: &[usize],
        trailing: &[usize],
        section: &[Span],
        part: &mut Part,
        threads: usize,
    ) -> Result<()> {
        let array = self.array;
        // What somebody has unpacked before may still be here.
        let mut found = part.find(|| match array.far {
            Some(_) => Some(FAR),
            None => Version::at(&array.path_of(place)).ok(),
        });
        if found.is_all() {
            part.copy(&[], &found);
            return Ok(());
        }
        let chunk_bytes = part.chunk_bytes;
        let (mut tries, part) = (0, RefCell::new(part));
        let once = || {
            let part = &mut **part.borrow_mut();
            if tries > 0 {
                array.forget(place, &self.opened);
            }
            tries += 1;
            let Some(chunk) = array.chunk(place, &self.opened)? else {
                part.fill(&array.fill);
                return Ok(());
            };
            // Zstandard makes the most out of chunks that are all the same, with 4 bytes for 128 kilobytes.
            if (chunk_bytes >> 16) as u64 > chunk.size() {
                let size = chunk.size();
                return Err(damaged!("a chunk of {chunk_bytes} bytes has only {size} in its file"));
            }
            // Somebody may have replaced the file since then.
            let found = std::mem::take(&mut found);
            let is_same = found.version() == Some(chunk.version());
            let found = if is_same { found } else { Found::default() };
            let is_whole = array.codecs.wants_whole(&chunk);
            let result = self.unpack(&chunk, is_whole, (trailing, section), part, found, threads);
            chunk.check()?;
            result?;
            if let Some(bytes) = chunk.piece().filter(|_| part.is_small(chunk_bytes)) {
                let is_one_block = array.codecs.codec != Codec::Blosc;
                array.kept.keep_packed(part.number, bytes, is_one_block);
            }
            Ok(())
        };
        steady_by(once, |()| part.borrow().print())
    }

    /// Read what is wanted of a chunk and not `found`. If it is wanted as a whole, that is read first.
    fn unpack(
        &self,
        chunk: &Chunk,
        is_whole: bool,
        (trailing, section): (&[usize], &[Span]),
        part: &mut Part,
        found: Found,
        threads: usize,
    ) -> Result<()> {
        let codecs = &self.array.codecs;
        Room::with(
            |Room {
                 packed,
                 chunk: unpacked,
             }| {
                let mut packed = Some(packed);
                // What has come from a server is in memory already.
                let mut load = || match (chunk.bytes(), packed.take()) {
                    (None, Some(packed)) => {
                        fetch(chunk, packed.sized(chunk.size() as usize)?, threads)?;
                        codecs.checked(packed.bytes())
                    }
                    (bytes, _) => codecs.checked(bytes.unwrap_or_default()),
                };
                let bytes = is_whole.then(&mut load).transpose()?;
                match codecs.layout(chunk, bytes, part.chunk_bytes)? {
                    Layout::Blocks(blocks) => part.read_blocks(chunk, bytes, &blocks, found, unpacked, threads),
                    Layout::Plain(base) if !is_whole => {
                        let base = chunk.place(&(base..base)).start;
                        self.gather(chunk.origin(), base, section, trailing, part.pieces, threads)
                    }
                    _ => {
                        let bytes = bytes.map_or_else(load, Ok)?;
                        let unpack = |out: &mut [u8]| {
                            let shape = (&*self.array.chunks, self.size);
                            Desk::with(|desk| codecs.decode(desk, bytes, shape, out))
                        };
                        part.read_whole(chunk, unpack, unpacked)
                    }
                }
            },
        )
    }

    /// Read rows of a chunk whose file has the values as they are, from the byte `base` on.
    fn gather(
        &self,
        file: Arc<dyn Origin>,
        base: u64,
        section: &[Span],
        place: &[usize],
        pieces: &mut [Piece],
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
        let step = (PART / row_bytes).max(1);
        let read = |rows: &[Range<usize>], goal: Goal| {
            let (mut gather, mut done) = (Gather::new(&file, encoding, goal), 0);
            for rows in rows {
                let mut block = row.clone();
                block.from += (rows.start * near) as u64;
                block.to += done * far;
                block.repeat(rows.len(), near as u64, far);
                gather.add(block)?;
                done += rows.len();
            }
            gather.finish()
        };
        if let [piece] = &mut *pieces {
            let parts = divide(&piece.rows, step);
            if past_the_cache(piece.out, step * row_bytes, threads, |i, goal| read(&parts[i], goal))? {
                return Ok(());
            }
        }
        let step = if threads < 2 { usize::MAX / row_bytes } else { step };
        let (rows, outs): (Vec<_>, Vec<_>) = pieces
            .iter_mut()
            .flat_map(|piece| {
                divide(&piece.rows, step)
                    .into_iter()
                    .zip(piece.out.chunks_mut(step * row_bytes))
            })
            .unzip();
        each_part(
            rows.iter().zip(outs).collect(),
            PART,
            threads,
            |i| drop(read(&rows[i], Goal::Ask)),
            |(rows, out)| read(rows, Goal::Read(out)),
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

/// What somebody wants from one chunk, and where it goes.
struct Part<'a, 'b> {
    kept: &'a Kept,
    /// The number of the chunk.
    number: usize,
    chunk_bytes: usize,
    /// Bytes of a row in the result.
    out_bytes: usize,
    wanted: Wanted<'a>,
    runs: Vec<Run>,
    pieces: &'a mut [Piece<'b>],
}

impl Part<'_, '_> {
    /// What is here already.
    fn find(&self, version: impl FnOnce() -> Option<Version>) -> Found {
        self.kept.find(self.number, |size| self.wanted.blocks(size), version)
    }

    /// Give every row its values, from blocks that were found, or else from the chunk.
    fn copy(&mut self, chunk: &[u8], found: &Found) {
        let (row_bytes, takes_all) = (self.wanted.row_bytes, self.takes_all());
        for piece in &mut *self.pieces {
            let mut rest = &mut *piece.out;
            for rows in &piece.rows {
                let (out, after) = rest.split_at_mut(rows.len() * self.out_bytes);
                rest = after;
                if takes_all {
                    let all = Run {
                        from: 0,
                        to: 0,
                        size: out.len(),
                    };
                    found.copy(chunk, rows.start * row_bytes..rows.end * row_bytes, out, &[all]);
                    continue;
                }
                for (row, out) in rows.clone().zip(out.chunks_mut(self.out_bytes)) {
                    found.copy(chunk, row * row_bytes..(row + 1) * row_bytes, out, &self.runs);
                }
            }
        }
    }

    /// Nobody wrote this chunk, so all of its values are this one.
    fn fill(&mut self, value: &[u8]) {
        let row = value.repeat(self.wanted.row_bytes / value.len());
        for piece in &mut *self.pieces {
            piece
                .out
                .chunks_mut(self.out_bytes)
                .for_each(|out| copy(&row, out, &self.runs));
        }
    }

    /// A number for what is in the result now.
    fn print(&self) -> u64 {
        print(&self.pieces.iter().map(|piece| &*piece.out).collect::<Vec<_>>())
    }

    /// Whether the rows of the result are the rows of the chunk as they are.
    fn takes_all(&self) -> bool {
        let row_bytes = self.wanted.row_bytes;
        self.out_bytes == row_bytes && matches!(&*self.runs, [run] if run.size == row_bytes)
    }

    /// The memory for the result, if that takes the chunk as it is.
    fn whole(&mut self) -> Option<&mut [u8]> {
        let takes_all = self.takes_all();
        let [piece] = &mut *self.pieces else { return None };
        let is_whole =
            takes_all && piece.out.len() == self.chunk_bytes && matches!(&*piece.rows, [rows] if rows.start == 0);
        is_whole.then_some(&mut *piece.out)
    }

    /// Whether what is unpacked now can stay for the next one who wants something from it. That is not so if most of it
    /// is wanted now, or if the file is so young that another change could go unnoticed.
    fn can_stay(&self, bytes: usize, chunk: &Chunk) -> bool {
        self.is_small(bytes) && chunk.is_settled()
    }

    /// Whether less than half of so many bytes is wanted.
    fn is_small(&self, bytes: usize) -> bool {
        let rows: usize = self.wanted.rows.iter().map(|rows| rows.len()).sum();
        let wanted = rows * self.runs.iter().map(|run| run.size).sum::<usize>();
        2 * wanted < bytes
    }

    /// Unpack the blocks that are wanted and not `found`.
    fn read_blocks(
        &mut self,
        packed: &Chunk,
        bytes: Option<&[u8]>,
        blocks: &Blocks,
        mut found: Found,
        chunk: &mut Buffer,
        threads: usize,
    ) -> Result<()> {
        let size = blocks.size;
        if let Some(out) = self.whole() {
            return blocks.unpack(packed, bytes, out.chunks_mut(size).enumerate().collect(), threads);
        }
        found.expect(size);
        let mut missing = self.wanted.blocks(size);
        missing.retain(|&block| found.block(block).is_none());
        let can_stay = self.can_stay(missing.len() * size, packed);
        // Some get memory of their own, so that they can stay there.
        let (staying, others): (Vec<_>, Vec<_>) = missing
            .into_iter()
            .partition(|&block| can_stay && self.kept.wants((self.number, block)));
        let mut staying = staying
            .into_iter()
            .map(|block| {
                let bytes = size.min(self.chunk_bytes - block * size);
                Ok((block, memory::Buffer::new(bytes)?))
            })
            .collect::<Result<Vec<_>>>()?;
        let chunk = chunk.sized(if others.is_empty() { 0 } else { self.chunk_bytes })?;
        let mut others = others.into_iter().peekable();
        let to_chunk = chunk.chunks_mut(size).enumerate();
        let to_chunk = to_chunk.filter(|(i, _)| others.next_if_eq(i).is_some());
        let to_stay = staying.iter_mut().map(|(block, out)| (*block, &mut **out));
        blocks.unpack(packed, bytes, to_stay.chain(to_chunk).collect(), threads)?;
        for (block, bytes) in staying {
            let block = self.kept.keep(packed, (self.number, block), size, bytes);
            found.add(block);
        }
        self.copy(chunk, &found);
        Ok(())
    }

    /// Unpack a chunk that is one block, or that nobody knows how to divide.
    fn read_whole(
        &mut self,
        packed: &Chunk,
        unpack: impl Fn(&mut [u8]) -> Result<usize>,
        chunk: &mut Buffer,
    ) -> Result<()> {
        let size = self.chunk_bytes;
        let unpack = |out: &mut [u8]| match unpack(out)? {
            found if found == size => Ok(()),
            found => Err(damaged!("a chunk has {found} bytes, and should have {size}")),
        };
        if let Some(out) = self.whole() {
            return unpack(out);
        }
        if self.can_stay(size, packed) && self.kept.wants((self.number, 0)) {
            let mut bytes = memory::Buffer::new(size)?;
            unpack(&mut bytes)?;
            self.copy(&bytes, &Found::default());
            self.kept.keep(packed, (self.number, 0), size, bytes);
            return Ok(());
        }
        let chunk = chunk.sized(size)?;
        unpack(chunk)?;
        self.copy(chunk, &Found::default());
        Ok(())
    }
}

/// The same rows in parts with `step` rows each, and maybe fewer in the last one.
fn divide(rows: &[Range<usize>], step: usize) -> Vec<Vec<Range<usize>>> {
    let (mut parts, mut room) = (Vec::new(), 0);
    for rows in rows {
        let mut rows = rows.clone();
        while !rows.is_empty() {
            if room == 0 {
                parts.push(Vec::new());
                room = step;
            }
            let end = rows.end.min(rows.start.saturating_add(room));
            room -= end - rows.start;
            parts.last_mut().into_iter().for_each(|part| part.push(rows.start..end));
            rows.start = end;
        }
    }
    parts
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

pub fn copy(from: &[u8], out: &mut [u8], runs: &[Run]) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_that_somebody_wants() {
        let mut seed = 1_u64;
        let mut below = |n: usize| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as usize % n
        };
        for _ in 0..2000 {
            let (row_bytes, size) = (1 + below(40), 1 + below(60));
            let mut rows: Vec<_> = (0..1 + below(6)).map(|_| below(30)).collect();
            rows.sort_unstable();
            rows.dedup();
            let start = below(row_bytes);
            let strips = rows.chunk_by(|a, b| a + 1 == *b);
            let wanted = Wanted {
                rows: &strips.map(|rows| rows[0]..rows[0] + rows.len()).collect::<Vec<_>>(),
                row_bytes,
                part: start..start + 1 + below(row_bytes - start),
            };
            let is_wanted =
                |byte: usize| rows.contains(&(byte / row_bytes)) && wanted.part.contains(&(byte % row_bytes));
            let block = |i: usize| i * size..((i + 1) * size).min(30 * row_bytes);
            let has: Vec<_> = (0..(30 * row_bytes).div_ceil(size))
                .filter(|&i| {
                    let next = wanted.next(block(i).start);
                    next.is_some_and(|next| next.start < block(i).end)
                })
                .collect();
            assert!(has.iter().all(|&i| block(i).any(is_wanted)));
            assert_eq!(wanted.blocks(size), has);
        }
    }
}
