//! Which rows of a column, and which part of every cell.

use std::borrow::Cow;
use std::ops::Range;

use bolide_base::Result;
use bolide_gather::Block;

use crate::error::{argument, damaged};

/// Rows in any order.
#[derive(Clone, Debug)]
pub enum Rows<'a> {
    Range(Range<u64>),
    List(Cow<'a, [u64]>),
}

impl Rows<'_> {
    pub fn len(&self) -> usize {
        match self {
            Rows::Range(range) => (range.end.saturating_sub(range.start)) as usize,
            Rows::List(rows) => rows.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get(&self, i: usize) -> u64 {
        match self {
            Rows::Range(range) => range.start + i as u64,
            Rows::List(rows) => rows[i],
        }
    }

    pub fn part(&self, part: Range<usize>) -> Rows<'_> {
        match self {
            Rows::Range(range) => Rows::Range(range.start + part.start as u64..range.start + part.end as u64),
            Rows::List(rows) => Rows::List(Cow::Borrowed(&rows[part])),
        }
    }

    /// These rows among other rows, as numbers of the table that has them all.
    pub fn among<'a>(&self, others: &'a Rows) -> Rows<'a> {
        match self {
            Rows::Range(range) if range.is_empty() => Rows::Range(0..0),
            Rows::Range(range) => others.part(range.start as usize..range.end as usize),
            Rows::List(rows) => Rows::List(rows.iter().map(|&row| others.get(row as usize)).collect()),
        }
    }

    /// Rows that follow each other, as the first one and their number.
    pub fn runs(&self) -> impl Iterator<Item = (u64, usize)> + '_ {
        let mut at = 0;
        std::iter::from_fn(move || {
            let n = match self {
                _ if at == self.len() => return None,
                Rows::Range(_) => self.len(),
                Rows::List(rows) => {
                    let rest = &rows[at..];
                    1 + rest
                        .windows(2)
                        .take_while(|pair| pair[0].checked_add(1) == Some(pair[1]))
                        .count()
                }
            };
            at += n;
            Some((self.get(at - n), n))
        })
    }

    /// Whether a table with so many rows has all of them.
    pub fn check(&self, rows: u64) -> Result<()> {
        let last = match self {
            Rows::Range(range) if range.is_empty() => None,
            Rows::Range(range) => Some(range.end - 1),
            Rows::List(list) => list.iter().max().copied(),
        };
        match last {
            Some(last) if last >= rows => Err(argument!("there is no row {last}, because the table has {rows} rows")),
            _ => Ok(()),
        }
    }
}

/// `count` places along an axis, from `start` on, and `step` apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub count: usize,
    pub step: usize,
}

impl Span {
    /// The first `count` places.
    pub fn first(count: usize) -> Span {
        Span {
            start: 0,
            count,
            step: 1,
        }
    }

    pub fn places(self) -> impl Iterator<Item = usize> {
        (0..self.count).map(move |i| self.start + i * self.step)
    }

    /// These places among others, as places of the axis that has them all.
    pub fn among(self, others: Span) -> Span {
        Span {
            start: others.start + self.start * others.step,
            count: self.count,
            step: self.step * others.step,
        }
    }
}

/// A part of every cell. The slowest axis comes first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Section {
    pub(crate) shape: Vec<usize>,
    pub(crate) spans: Vec<Span>,
}

impl Section {
    /// Everything in cells of this shape.
    pub fn all(shape: &[usize]) -> Section {
        let spans = shape.iter().map(|&count| Span::first(count)).collect();
        Section {
            shape: shape.to_vec(),
            spans,
        }
    }

    pub fn new(shape: &[usize], spans: Vec<Span>) -> Result<Section> {
        if spans.len() != shape.len() {
            return Err(argument!(
                "a section needs {} axes, and has {}",
                shape.len(),
                spans.len()
            ));
        }
        for (axis, (span, &length)) in spans.iter().zip(shape).enumerate() {
            let last = span
                .count
                .checked_sub(1)
                .map(|n| n.checked_mul(span.step).and_then(|n| n.checked_add(span.start)));
            if last.is_some_and(|last| last.is_none_or(|last| last >= length)) || span.step == 0 {
                return Err(argument!(
                    "{span:?} is not inside of axis {axis}, which has the length {length}"
                ));
            }
        }
        Ok(Section {
            shape: shape.to_vec(),
            spans,
        })
    }

    pub fn spans(&self) -> &[Span] {
        &self.spans
    }

    /// The shape of what is read from every row.
    pub fn counts(&self) -> Vec<usize> {
        self.spans.iter().map(|span| span.count).collect()
    }

    /// The number of values that are read from every row.
    pub fn len(&self) -> usize {
        self.spans.iter().fold(1, |all, span| all.saturating_mul(span.count))
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The values of this section in cells that are written as a whole, one after the other. The first one starts `from`
    /// values after the byte `base` of the file.
    pub(crate) fn block(&self, base: u64, from: u64, to: usize, rows: usize) -> Block {
        let mut block = Block::run(base, from, to, 1);
        let (mut apart, mut size) = (1, 1);
        for (span, &length) in self.spans.iter().zip(&self.shape).rev() {
            block.from += (span.start * apart) as u64;
            block.repeat(span.count, (span.step * apart) as u64, size);
            apart *= length;
            size *= span.count;
        }
        block.repeat(rows, apart as u64, size);
        block
    }

    /// The section without the places before and after a range of its first axis.
    pub(crate) fn part(&self, part: Range<usize>) -> Section {
        let mut section = self.clone();
        let first = &mut section.spans[0];
        *first = Span {
            start: first.start + part.start * first.step,
            count: part.len(),
            step: first.step,
        };
        section
    }
}

/// Values in a cell of this shape. A damaged file can ask for more than a number can hold.
pub(crate) fn volume(shape: &[usize]) -> Result<usize> {
    // Also if an axis is empty, the others have to be possible, because a tensor has steps along them.
    let volume = shape
        .iter()
        .try_fold(1usize, |all, &n| all.checked_mul(n.max(1)))
        .filter(|&n| n <= isize::MAX as usize >> 8)
        .map(|n| if shape.contains(&0) { 0 } else { n });
    volume.ok_or_else(|| damaged!("no cell can have the shape {shape:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_section_stays_inside_of_its_cells() {
        let span = |start, count, step| Span { start, count, step };
        let section = |first, second| Section::new(&[4, 3], vec![first, second]);
        assert_eq!(section(span(1, 2, 2), span(0, 3, 1)).unwrap().len(), 6);
        assert!(section(span(9, 0, 1), span(0, 3, 1)).unwrap().is_empty());
        for wrong in [
            span(0, 5, 1),
            span(4, 1, 1),
            span(1, 3, 2),
            span(0, 2, 0),
            span(1, 3, usize::MAX),
        ] {
            assert!(section(span(0, 4, 1), wrong).is_err(), "{wrong:?}");
        }
        assert!(Section::new(&[4, 3], vec![span(0, 4, 1)]).is_err());
    }

    #[test]
    fn cells_of_a_possible_size() {
        assert_eq!(volume(&[]).unwrap(), 1);
        assert_eq!(volume(&[4, 0, 3]).unwrap(), 0);
        for wrong in [[1 << 31, 1 << 31, 0], [0, 1 << 31, 1 << 31], [1 << 31, 1 << 31, 4]] {
            assert!(volume(&wrong).is_err(), "{wrong:?}");
        }
    }
}
