use crate::kernels::packed::{BURST, CHUNK, LINE, PEEK, QUAD};
use crate::matrix::{Matrix, Storage};
use crate::threads::in_parallel;
use std::ops::Range;

pub const LANE: usize = CHUNK / LINE;
pub const PAIR: usize = 2 * LINE;

const LONGEST: usize = PEEK.ilog2() as usize;
const SYMBOLS: usize = 32;

#[derive(Clone, Copy)]
pub struct Codes<'a> {
    bytes: &'a [u8],
    pub wide: Option<u32>,
}

impl<'a> Codes<'a> {
    pub fn of(m: &'a Matrix) -> Result<Self, String> {
        let bytes = &m.codes[..];
        if m.storage != Storage::Bf16 {
            return Ok(Self { bytes, wide: None });
        }
        let size = |b: &[u8]| (u16::from_le_bytes([b[0], b[1]]) & 0x7fff) as u32;
        let sizes = || bytes.chunks_exact(2).map(size).filter(|&v| v > 0);
        let most = sizes().max().unwrap_or(0) >> 7;
        let below = most.saturating_sub(SYMBOLS as u32 - 1);
        if sizes().any(|v| v >> 7 <= below) {
            return Err("the weights are too far apart to be packed".into());
        }
        Ok(Self {
            bytes,
            wide: Some(below),
        })
    }

    fn len(&self) -> usize {
        self.bytes.len() / (1 + self.wide.is_some() as usize)
    }

    fn at(&self, i: usize) -> (usize, u32, u32) {
        let Some(below) = self.wide else {
            let c = self.bytes[i] as u32;
            return ((c >> 3 & 15) as usize, c >> 7 << 3 | c & 7, 0);
        };
        let v = u16::from_le_bytes([self.bytes[2 * i], self.bytes[2 * i + 1]]) as u32;
        let exponent = (v >> 7 & 255).saturating_sub(below);
        (exponent as usize, v >> 15 << 3 | v >> 4 & 7, v & 15)
    }

    fn symbol(&self, i: usize) -> usize {
        self.at(i).0
    }

    pub fn steps_of_burst(&self) -> usize {
        BURST / (1 + self.wide.is_some() as usize)
    }

    pub fn count(&self) -> [u64; SYMBOLS] {
        let count = |range: Range<usize>| {
            let mut counts = [0u64; SYMBOLS];
            range.for_each(|i| counts[self.symbol(i)] += 1);
            counts
        };
        let mut counts = [0u64; SYMBOLS];
        for part in in_parallel(self.len(), count) {
            counts.iter_mut().zip(part).for_each(|(a, b)| *a += b);
        }
        counts
    }

    pub fn fixed(&self, step: usize) -> Vec<u32> {
        let word = |lane: usize, is_low: bool| {
            let first = step * CHUNK + lane * LANE;
            (0..LANE).fold(0, |word, i| {
                let (_, high, low) = self.at(first + i);
                word | if is_low {
                    low << (4 * i)
                } else {
                    (high & 7) << (4 * i) | high >> 3 << sign_at(i)
                }
            })
        };
        let high = (0..LINE).map(|lane| word(lane, false));
        let low = (0..LINE).map(|lane| word(lane, true));
        match self.wide {
            Some(_) => high.chain(low).collect(),
            None => high.collect(),
        }
    }
}

pub fn code_lengths(counts: &[u64; SYMBOLS]) -> [u32; SYMBOLS] {
    let mut singles: Vec<(u64, Vec<usize>)> = (0..SYMBOLS)
        .filter(|&s| counts[s] > 0)
        .map(|s| (counts[s], vec![s]))
        .collect();
    singles.sort();
    let mut found = [0; SYMBOLS];
    if let [(_, only)] = &singles[..] {
        found[only[0]] = 1;
        return found;
    }
    let mut list: Vec<(u64, Vec<usize>)> = Vec::new();
    for _ in 0..LONGEST {
        let pairs = list
            .chunks_exact(2)
            .map(|p| (p[0].0 + p[1].0, [&p[0].1[..], &p[1].1[..]].concat()));
        let mut next: Vec<_> = singles.iter().cloned().chain(pairs).collect();
        next.sort();
        list = next;
    }
    list[..2 * singles.len() - 2]
        .iter()
        .flat_map(|p| &p.1)
        .for_each(|&s| found[s] += 1);
    found
}

pub fn code_words(lengths: &[u32; SYMBOLS]) -> [u32; SYMBOLS] {
    let mut order: Vec<usize> = (0..SYMBOLS).filter(|&s| lengths[s] > 0).collect();
    order.sort_by_key(|&s| (lengths[s], s));
    let (mut found, mut next, mut before) = ([0; SYMBOLS], 0u32, 0);
    for s in order {
        next <<= lengths[s] - before;
        before = lengths[s];
        found[s] = next.reverse_bits() >> (32 - before);
        next += 1;
    }
    found
}

pub fn peek_table(lengths: &[u32; SYMBOLS], codes: &[u32; SYMBOLS]) -> Vec<u8> {
    let entry = |peek: usize| {
        let fits = |&s: &usize| lengths[s] > 0 && peek as u32 & ((1 << lengths[s]) - 1) == codes[s];
        (0..SYMBOLS)
            .find(fits)
            .map_or(0, |s| (s as u32 * 8 + lengths[s]) as u8)
    };
    (0..PEEK).map(entry).collect()
}

pub fn sign_at(i: usize) -> u32 {
    (4 * i as u32 + 11) % 32
}

pub fn pack_stream(
    all: Codes,
    places: Range<usize>,
    lengths: &[u32; SYMBOLS],
    codes: &[u32; SYMBOLS],
    words: &mut Vec<u32>,
) {
    let quads = places.len() / (LINE * QUAD);
    let mut used = vec![0u8; LINE * quads];
    let mut lanes: Vec<Vec<u32>> = Vec::with_capacity(LINE);
    for lane in 0..LINE {
        let (mut out, mut held, mut bits) = (Vec::with_capacity(quads / 2), 0u64, 0);
        for quad in 0..quads {
            let at = places.start + quad / 2 * CHUNK + lane * LANE + quad % 2 * QUAD;
            for i in at..at + QUAD {
                let symbol = all.symbol(i);
                let length = lengths[symbol];
                held |= (codes[symbol] as u64) << bits;
                bits += length;
                used[lane * quads + quad] += length as u8;
                if bits >= 32 {
                    out.push(held as u32);
                    held >>= 32;
                    bits -= 32;
                }
            }
        }
        out.push(held as u32);
        lanes.push(out);
    }
    let word = |lane: usize, i: usize| lanes[lane].get(i).copied().unwrap_or(0);
    for i in 0..2 {
        words.extend((0..LINE).map(|lane| word(lane, i)));
    }
    let (mut taken, mut place) = ([2usize; LINE], [0u32; LINE]);
    for quad in 0..quads {
        for lane in 0..LINE {
            if place[lane] >= 32 {
                place[lane] -= 32;
                words.push(word(lane, taken[lane]));
                taken[lane] += 1;
            }
            place[lane] += used[lane * quads + quad] as u32;
        }
    }
    words.resize(words.len().next_multiple_of(PAIR), 0);
}
