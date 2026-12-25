use super::codes::{Codes, LANE, PAIR, code_lengths, code_words, pack_stream, peek_table, sign_at};
use crate::kernels::experts::{EXPERT_VALUES, INNER, LATENT, PACKED_GROUP};
use crate::kernels::packed::{BURST, CHUNK, LINE, PEEK, QUAD, RAISED, SMS};
use crate::kernels::tiles::TILE;
use crate::matrix::Matrix;
use crate::threads::in_parallel;
use std::ops::Range;

const PLACE: u32 = 0xff_ffff;
const UNSCALED: u32 = 7;

pub struct Shape {
    pub rows: usize,
    pub cols: usize,
    pub span: usize,
    pub form: Form,
}

pub struct Host {
    pub shape: Shape,
    pub wide: Option<u32>,
    pub common: usize,
    pub fixed: Vec<u32>,
    pub words: Vec<u32>,
    pub starts: Vec<u32>,
    pub shifts: Vec<u64>,
    pub tops: Vec<u8>,
    pub table: Vec<u8>,
}

struct Order {
    streams: usize,
    apart: usize,
}

#[derive(Clone, Copy)]
pub struct Form {
    pub span: usize,
    pub blocks: usize,
    pub threads: u32,
    pub parts: usize,
}

impl Form {
    pub fn of(rows: usize, span: usize) -> Self {
        let streams = rows / span;
        let use_of = |threads: usize| {
            let warps = SMS * threads / 32;
            streams as f32 / (streams.div_ceil(warps) * warps) as f32
        };
        let is_even = streams <= SMS * 24 || use_of(768) > 0.9 * use_of(1024);
        let threads = if is_even { 768 } else { 1024 };
        let blocks = streams.div_ceil(threads as usize / 32).min(SMS);
        Self {
            span,
            blocks,
            threads,
            parts: 0,
        }
    }

    pub fn tiles(rows: usize, cols: usize) -> Self {
        const FEWEST: usize = 800;
        let warps = |threads: u32| SMS * threads as usize / LINE;
        let of = |threads: u32| {
            let streams = |parts: usize| rows / TILE * parts;
            let fits = |&parts: &usize| {
                let is_even = (cols / TILE).is_multiple_of(parts * BURST);
                is_even && streams(parts) <= warps(threads) && threads as usize / LINE % parts == 0
            };
            let parts = (1..=8).rev().find(fits).unwrap_or(1);
            let blocks = streams(parts).div_ceil(threads as usize / LINE);
            (
                streams(parts),
                Self {
                    span: TILE,
                    blocks,
                    threads,
                    parts,
                },
            )
        };
        let (small, large) = (of(768), of(1024));
        if small.0 < FEWEST { large.1 } else { small.1 }
    }

    pub fn small(rows: usize, cols: usize) -> Self {
        const WARPS: usize = 8;
        let is_even = |parts: &usize| (cols / TILE).is_multiple_of(parts * BURST);
        let parts = [WARPS, WARPS / 2].into_iter().find(is_even).unwrap_or(1);
        Self {
            span: TILE,
            blocks: (rows / TILE * parts).div_ceil(WARPS),
            threads: (WARPS * LINE) as u32,
            parts,
        }
    }

    fn warps(&self) -> usize {
        self.blocks * self.threads as usize / 32
    }
}

impl Order {
    fn of(streams: usize, form: Form) -> Self {
        Self {
            streams,
            apart: form.warps(),
        }
    }

    fn place(&self, stream: usize, part: usize, parts: usize) -> usize {
        let before = stream / self.apart * self.apart;
        before * parts + part * self.apart.min(self.streams - before) + stream - before
    }

    fn part(&self, place: usize, parts: usize) -> (usize, usize) {
        let before = place / (self.apart * parts) * self.apart;
        let (rest, width) = (
            place - before * parts,
            self.apart.min(self.streams - before),
        );
        (before + rest % width, rest / width)
    }
}

impl Shape {
    fn steps(&self) -> usize {
        self.span * self.cols / CHUNK
    }

    fn streams(&self) -> usize {
        self.rows / self.span
    }
}

fn arrange<'a, T: Copy + Send + Sync + 'a>(
    places: usize,
    each: usize,
    from: impl Fn(usize) -> &'a [T] + Sync,
) -> Vec<T> {
    let copy = |range: Range<usize>| {
        let mut out = Vec::with_capacity(range.len() * each);
        range.for_each(|place| out.extend_from_slice(from(place)));
        out
    };
    in_parallel(places, copy).concat()
}

impl Host {
    pub fn pack(m: &Matrix, form: Form) -> Result<Self, String> {
        let span = form.span;
        let shape = Shape {
            rows: m.rows,
            cols: m.cols,
            span,
            form,
        };
        let (streams, steps) = (shape.streams(), shape.steps());
        let all = Codes::of(m)?;
        let bursts = steps / all.steps_of_burst();
        let is_scaled = m.scales.len() == streams * steps * 8;
        if span * m.cols % CHUNK != 0
            || m.rows % span != 0
            || steps % BURST != 0
            || is_scaled == all.wide.is_some()
        {
            return Err(format!(
                "{} x {} does not split into streams of {span} rows",
                m.rows, m.cols
            ));
        }
        if form.parts > 0 && streams > form.warps() {
            return Err(format!("{streams} streams on {} warps", form.warps()));
        }
        if m.scales.iter().any(|&s| s as u32 + RAISED > 254) {
            return Err("a scale is too large to be packed".into());
        }
        let lines = if form.parts > 0 { TILE } else { 1 };
        let mut tops: Vec<u32> = m
            .scales
            .chunks_exact(steps * 8)
            .flat_map(|part| {
                (0..lines).map(move |line| {
                    let own = part.iter().skip(line).step_by(lines);
                    let (most, least) = own.fold((0, u8::MAX), |(a, b), &s| (s.max(a), s.min(b)));
                    if most - least > 3 { 0 } else { most as u32 }
                })
            })
            .collect();
        let shifts = |place: usize, burst: &[u8]| {
            let tops = &tops[place / bursts * lines..][..lines];
            let below = |(i, &s): (usize, &u8)| match tops[i % lines] as u64 {
                0 => 0,
                top => (top - s as u64) << (2 * i),
            };
            burst.iter().enumerate().map(below).sum()
        };
        let shifts: Vec<u64> = m
            .scales
            .chunks_exact(8 * BURST)
            .enumerate()
            .map(|(i, burst)| shifts(i, burst))
            .collect();
        if let Some(below) = all.wide {
            tops = vec![below + UNSCALED; streams * lines];
        }
        let fixed = in_parallel(streams * steps, |range| {
            range.flat_map(|step| all.fixed(step)).collect::<Vec<_>>()
        })
        .concat();
        let lengths = code_lengths(&all.count());
        let codes = code_words(&lengths);
        let parts = in_parallel(streams, |range| {
            let (mut words, mut ends) = (Vec::new(), Vec::new());
            for stream in range {
                let first = stream * steps * CHUNK;
                pack_stream(
                    all,
                    first..first + steps * CHUNK,
                    &lengths,
                    &codes,
                    &mut words,
                );
                ends.push(words.len() / PAIR);
            }
            (words, ends)
        });
        let (mut ends, mut words) = (vec![0], Vec::new());
        for (part, own) in parts {
            let before = words.len() / PAIR;
            ends.extend(own.iter().map(|end| before + end));
            words.extend(part);
        }
        let order = Order::of(streams, form);
        let common = ends.windows(2).map(|w| w[1] - w[0]).min().unwrap_or(0);
        let mut arranged = arrange(streams * common, PAIR, |place| {
            let (stream, part) = order.part(place, common);
            &words[(ends[stream] + part) * PAIR..][..PAIR]
        });
        let mut starts = Vec::with_capacity(streams + 1);
        for stream in 0..streams {
            let top = if lines > 1 { 0 } else { tops[stream] };
            starts.push((ends[stream] - stream * common) as u32 | top << 24);
            arranged.extend(&words[(ends[stream] + common) * PAIR..ends[stream + 1] * PAIR]);
        }
        starts.push((ends[streams] - streams * common) as u32);
        if starts[streams] > PLACE {
            return Err("the tails of the packed streams are too long".into());
        }
        let burst = |place: usize| {
            let (stream, part) = order.part(place, bursts);
            stream * bursts + part
        };
        Ok(Self {
            common,
            fixed: arrange(streams * bursts, BURST * LINE, |p| {
                &fixed[burst(p) * BURST * LINE..][..BURST * LINE]
            }),
            shifts: match all.wide {
                Some(_) => vec![0],
                None => arrange(streams * bursts, 1, |p| &shifts[burst(p)..][..1]),
            },
            wide: all.wide,
            tops: if lines > 1 {
                tops.iter().map(|&top| top as u8).collect()
            } else {
                vec![0]
            },
            words: arranged,
            starts,
            table: peek_table(&lengths, &codes),
            shape,
        })
    }

    fn unpack_stream(&self, stream: usize) -> (Vec<u8>, Vec<u8>) {
        let (streams, steps) = (self.shape.streams(), self.shape.steps());
        let lines = 1 + self.wide.is_some() as usize;
        let order = Order::of(streams, self.shape.form);
        let bursts = steps * lines / BURST;
        let (tail, top) = (
            (self.starts[stream] & PLACE) as usize,
            self.starts[stream] >> 24,
        );
        let word = |i: usize| {
            let pair = i / PAIR;
            let at = if pair < self.common {
                order.place(stream, pair, self.common)
            } else {
                streams * self.common + tail + pair - self.common
            };
            self.words[at * PAIR + i % PAIR]
        };
        let mut codes = Vec::with_capacity(lines * steps * CHUNK);
        let mut found = vec![0u16; steps * CHUNK];
        let (mut next, mut place) = (PAIR, [0u32; LINE]);
        let mut held: Vec<[u32; 2]> = (0..LINE)
            .map(|lane| [word(lane), word(LINE + lane)])
            .collect();
        for quad in 0..steps * LANE / QUAD {
            let step = quad / 2;
            let line = step * lines;
            let line = order.place(stream, line / BURST, bursts) * BURST + line % BURST;
            for lane in 0..LINE {
                if place[lane] >= 32 {
                    place[lane] -= 32;
                    held[lane] = [held[lane][1], word(next)];
                    next += 1;
                }
                let both = held[lane][0] as u64 | (held[lane][1] as u64) << 32;
                for k in 0..QUAD {
                    let i = quad % 2 * QUAD + k;
                    let entry = self.table[(both >> place[lane]) as usize % PEEK];
                    place[lane] += (entry & 7) as u32;
                    let own = self.fixed[line * LINE + lane];
                    let (sign, high) = (own >> sign_at(i) & 1, own >> (4 * i) & 7);
                    let symbol = (entry >> 3) as u32;
                    let code = match self.wide {
                        None => sign << 7 | symbol << 3 | high,
                        Some(below) => {
                            let low = self.fixed[(line + 1) * LINE + lane] >> (4 * i) & 15;
                            let exponent = if symbol > 0 { symbol + below } else { 0 };
                            sign << 15 | exponent << 7 | high << 4 | low
                        }
                    };
                    found[step * CHUNK + lane * LANE + i] = code as u16;
                }
            }
        }
        for code in found {
            codes.extend(&code.to_le_bytes()[..lines]);
        }
        let scale = |i: usize| {
            let top = match self.shape.form.parts {
                0 => top,
                _ => self.tops[stream * TILE + i % TILE] as u32,
            };
            let shifts = self.shifts[order.place(stream, i / (8 * BURST), bursts)];
            top.saturating_sub((shifts >> (2 * (i % (8 * BURST))) & 3) as u32) as u8
        };
        let count = if lines == 1 { steps * 8 } else { 0 };
        (codes, (0..count).map(scale).collect())
    }

    pub fn check(&self, m: &Matrix) -> Result<(), String> {
        let groups = self.shape.steps() * 8;
        let bytes = groups * 32 * (1 + self.wide.is_some() as usize);
        let differs = |&stream: &usize| {
            let (codes, scales) = self.unpack_stream(stream);
            let mut both = scales.iter().zip(m.scales.iter().skip(stream * groups));
            let same = both.all(|(&own, &right)| own == 0 || own == right);
            !same || codes != m.codes[stream * bytes..][..bytes]
        };
        let wrong: usize = in_parallel(self.shape.streams(), |range| range.filter(differs).count())
            .iter()
            .sum();
        if wrong > 0 {
            return Err(format!(
                "{wrong} packed streams do not give the same weights back"
            ));
        }
        Ok(())
    }
}

pub fn narrow_scales(packed: &[u8]) -> Result<Vec<u64>, String> {
    const GROUPS: usize = LATENT / 32;
    const ROW: usize = GROUPS * PACKED_GROUP;
    const EXPERT: usize = EXPERT_VALUES / 32 * PACKED_GROUP;
    let narrow = |line: usize| {
        let row = &packed[line / INNER * EXPERT + line % INNER * ROW..][..ROW];
        let scale = |i: usize| row[i * PACKED_GROUP] as u64;
        let top = (0..GROUPS).map(scale).max().unwrap_or(0);
        let all = (0..GROUPS).fold(top << 56, |all, i| all | (top - scale(i)).min(3) << (2 * i));
        (0..GROUPS)
            .all(|i| (all >> 56) - (all >> (2 * i) & 3) == scale(i))
            .then_some(all)
    };
    let lines = packed.len() / EXPERT * INNER;
    let parts = in_parallel(lines, |range| {
        range.map(narrow).collect::<Option<Vec<u64>>>()
    });
    let parts: Option<Vec<Vec<u64>>> = parts.into_iter().collect();
    Ok(parts
        .ok_or("the scales of an expert row are too far apart")?
        .concat())
}

#[cfg(test)]
mod tests {
    use super::super::tiled::tiled;
    use super::*;
    use crate::matrix::Storage;

    fn random(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 33) as u32
    }

    #[test]
    fn packed_weights_come_back_bit_for_bit() {
        let (rows, cols, mut state) = (4800, 1536, 7);
        let code = |_| {
            let far = random(&mut state).trailing_ones().min(15);
            (random(&mut state) & 0x87) as u8 | ((15 - far) << 3) as u8
        };
        let codes: Vec<u8> = (0..rows * cols).map(code).collect();
        let mut scales: Vec<u8> = (0..rows * cols / 32)
            .map(|_| 100 + (random(&mut state) % 4) as u8)
            .collect();
        scales[5000] = 7;
        let whole = Matrix {
            storage: Storage::MxFp8,
            rows,
            cols,
            codes,
            scales,
        };
        let lines = [2, 4, 8].map(|span| Form::of(rows, span));
        for form in lines.into_iter().chain([Form::tiles(rows, cols)]) {
            let mut m = match form.parts {
                0 => whole.clone(),
                parts => tiled(&whole, parts),
            };
            let packed = Host::pack(&m, form).unwrap();
            packed.check(&m).unwrap();
            m.codes[123_456] ^= 1;
            assert!(packed.check(&m).is_err());
            m.codes[123_456] ^= 1;
        }
    }

    #[test]
    fn wide_weights_come_back_or_are_refused() {
        let (rows, cols, mut state) = (768, 768, 9);
        let mut value = |_| {
            let far = random(&mut state).trailing_ones().min(28);
            let bits = random(&mut state);
            let size = (100 + far) << 7 | bits & 127;
            if bits % 50 == 0 {
                0
            } else {
                (bits >> 7 & 1) << 15 | size
            }
        };
        let values: Vec<u32> = (0..rows * cols).map(&mut value).collect();
        let whole = Matrix {
            storage: Storage::Bf16,
            rows,
            cols,
            codes: values
                .iter()
                .flat_map(|v| (*v as u16).to_le_bytes())
                .collect(),
            scales: Vec::new(),
        };
        let form = Form::small(rows, cols);
        let mut m = tiled(&whole, form.parts);
        let packed = Host::pack(&m, form).unwrap();
        packed.check(&m).unwrap();
        m.codes[1000] ^= 1;
        assert!(packed.check(&m).is_err());
        m.codes[1000..1002].copy_from_slice(&(20u16 << 7).to_le_bytes());
        assert!(Host::pack(&m, form).is_err());
    }

    #[test]
    fn tiles_for_fewer_rows_are_refused() {
        let (rows, cols) = (128, 768);
        let whole = Matrix {
            storage: Storage::MxFp8,
            rows,
            cols,
            codes: (0..rows * cols).map(|i| (i % 100) as u8).collect(),
            scales: vec![100; rows * cols / 32],
        };
        let pack = |form: Form| Host::pack(&tiled(&whole, form.parts), form);
        assert!(pack(Form::small(rows - 32, cols)).is_err());
        for form in [Form::small(rows, cols), Form::tiles(rows, cols)] {
            let blocks = form.blocks - 1;
            assert!(pack(form).is_ok());
            assert!(pack(Form { blocks, ..form }).is_err());
        }
    }

    #[test]
    fn narrow_scales_come_back_or_are_refused() {
        let mut state = 3;
        let mut packed: Vec<u8> = (0..EXPERT_VALUES / 32 * PACKED_GROUP)
            .map(|_| 100 + (random(&mut state) % 4) as u8)
            .collect();
        let narrow = narrow_scales(&packed).unwrap();
        assert_eq!(narrow.len(), INNER);
        packed[LATENT / 32 * PACKED_GROUP] = 90;
        assert!(narrow_scales(&packed).is_err());
    }
}
