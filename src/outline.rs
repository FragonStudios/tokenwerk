use crate::device::{Device, Res, grid, ptr, turns};
use crate::kernels::outline::{
    AT_ONCE, BURST, BURSTS, COLS, FEW, FINE, GROUP, LINE, LINES, MIDDLE, PARTS, THREADS, TILE, gpu,
    shared_bytes,
};
use crate::kernels::packed::SMS;
use crate::kernels::{BLOCK, ROUND, STORE};
use crate::matrix::{Matrix, from_e4m3};
use crate::packed::{Chosen, Input, Packed};
use crate::threads::in_parallel;
use cuda_core::{DeviceBuffer, LaunchConfig};
use std::ops::Range;

const NEAR_STEP: f32 = 16.0 * 0.335;
const SLACK: f64 = 1e-4;

struct Host {
    codes: Vec<u32>,
    steps: Vec<u32>,
    rests: Vec<f32>,
}

pub struct Outline {
    gpu: gpu::LoadedModule,
    rows: usize,
    base: u32,
    codes: DeviceBuffer<u32>,
    steps: DeviceBuffer<u32>,
    rests: DeviceBuffer<f32>,
    near: DeviceBuffer<f32>,
    tops: DeviceBuffer<u32>,
    leaders: DeviceBuffer<u32>,
    sizes: DeviceBuffer<f32>,
    first: DeviceBuffer<u32>,
    chosen: DeviceBuffer<u32>,
    counts: DeviceBuffer<u32>,
    best: DeviceBuffer<u32>,
}

fn step_of(code: u32, base: u32) -> f32 {
    f32::from_bits((code << FINE) + base)
}

fn rounded(v: f32, step: f32) -> u32 {
    ((v / step + MIDDLE - 1.0) * 16.0).round().clamp(0.0, 15.0) as u32
}

fn outlined(group: &[f32], base: u32) -> (u32, f32) {
    let square: f32 = group.iter().map(|v| v * v).sum();
    let ideal = (square / group.len() as f32).sqrt() * NEAR_STEP;
    let near = ideal.to_bits().saturating_sub(base) >> FINE;
    let error = |code: u32| -> f32 {
        let step = step_of(code, base);
        let off = |v: &f32| v - (1.0 + rounded(*v, step) as f32 / 16.0 - MIDDLE) * step;
        group.iter().map(|v| off(v) * off(v)).sum()
    };
    let codes = near.saturating_sub(6)..=(near + 4).min(255);
    codes
        .map(|code| (code, error(code)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((255, error(255)))
}

impl Host {
    fn of(m: &Matrix, base: u32) -> Self {
        let work = |range: Range<usize>| {
            let mut own = Host {
                codes: vec![0; range.len() * BURSTS * LINE * BURST],
                steps: vec![0; range.len() * BURSTS * 8],
                rests: Vec::with_capacity(range.len() * TILE),
            };
            let places = range
                .enumerate()
                .flat_map(|(at, stream)| (0..TILE).map(move |row| (at * BURSTS, stream, row)));
            for (first, stream, row) in places {
                let values = values(m, stream * TILE + row);
                let (mut off, mut size) = (0.0f64, 0.0f64);
                for (g, group) in values.chunks_exact(GROUP).enumerate() {
                    let (code, error) = outlined(group, base);
                    off += error as f64;
                    size += group.iter().map(|v| (v * v) as f64).sum::<f64>();
                    own.steps[(first + g / 2) * 8 + row % 8] |= code << (g % 2 * 8 + row / 8 * 16);
                    for (i, v) in group.iter().enumerate() {
                        let (tile, col) = ((g * GROUP + i) / TILE, i % TILE);
                        let lane = row % 8 * 4 + col % 8 / 2;
                        let place = col / 8 * 4 + row / 8 * 2 + col % 2;
                        let word = ((first + tile / BURST) * LINE + lane) * BURST + tile % BURST;
                        own.codes[word] |= rounded(*v, step_of(code, base)) << (4 * place);
                    }
                }
                let rest = off.sqrt() * (1.0 + SLACK) + size.sqrt() * SLACK;
                own.rests.push(rest as f32);
            }
            own
        };
        let mut all = in_parallel(m.rows / TILE, work).into_iter();
        let mut host = all.next().expect("a matrix without rows");
        for part in all {
            host.codes.extend(part.codes);
            host.steps.extend(part.steps);
            host.rests.extend(part.rests);
        }
        host
    }
}

fn values(m: &Matrix, row: usize) -> Vec<f32> {
    let scales = &m.scales[row * COLS / GROUP..];
    m.codes[row * COLS..(row + 1) * COLS]
        .iter()
        .enumerate()
        .map(|(i, &c)| from_e4m3(c) * f32::from_bits((scales[i / GROUP] as u32) << 23))
        .collect()
}

fn base_of(m: &Matrix) -> u32 {
    let largest = |range: Range<usize>| {
        range
            .flat_map(|row| {
                let values = values(m, row);
                let mean = |g: &[f32]| g.iter().map(|v| v * v).sum::<f32>() / g.len() as f32;
                values.chunks_exact(GROUP).map(mean).collect::<Vec<_>>()
            })
            .fold(0.0, f32::max)
    };
    let most = in_parallel(m.rows, largest).into_iter().fold(0.0, f32::max);
    let exponent = (most.sqrt() * NEAR_STEP).to_bits() >> 23;
    exponent.saturating_sub(14) << 23
}

impl Outline {
    pub fn of(device: &Device, m: &Matrix) -> Res<Self> {
        if m.cols != COLS || !m.rows.is_multiple_of(TILE) {
            return Err("this word list cannot be outlined".into());
        }
        let base = base_of(m);
        let host = Host::of(m, base);
        let s = &device.stream;
        let outline = Self {
            gpu: gpu::load(&device.context)?,
            rows: m.rows,
            base,
            codes: DeviceBuffer::from_host(s, &host.codes)?,
            steps: DeviceBuffer::from_host(s, &host.steps)?,
            rests: DeviceBuffer::from_host(s, &host.rests)?,
            near: device.zeroed(ROUND * m.rows)?,
            tops: device.zeroed(ROUND * 2 * SMS * LINES)?,
            leaders: device.zeroed(ROUND)?,
            sizes: device.zeroed(ROUND)?,
            first: device.zeroed(ROUND)?,
            chosen: device.zeroed(m.rows)?,
            counts: device.zeroed(2)?,
            best: device.zeroed(ROUND * 2 * PARTS)?,
        };
        device.count_weights(outline.bytes());
        Ok(outline)
    }

    fn bytes(&self) -> usize {
        4 * (self.codes.len() + self.steps.len() + self.rests.len())
    }

    pub fn best_words(
        &self,
        device: &Device,
        words: (&Packed, *const u8),
        x: &Input,
        exact: *mut f32,
    ) -> Res<Vec<u32>> {
        let mut found = Vec::with_capacity(x.tokens);
        for (first, tokens) in turns(x.tokens, ROUND) {
            let part = Input {
                values: unsafe { x.values.add(first * x.stride) },
                stride: x.stride,
                tokens,
            };
            found.extend(self.best_few(device, words, &part, exact)?);
        }
        Ok(found)
    }

    fn best_few(
        &self,
        device: &Device,
        (words, scales): (&Packed, *const u8),
        x: &Input,
        exact: *mut f32,
    ) -> Res<Vec<u32>> {
        let (s, g, tokens) = (device.now(), &self.gpu, x.tokens as u32);
        let (rows, stride, few) = (self.rows as u32, x.stride as u32, x.tokens);
        let (near, tops, best) = (ptr(&self.near), ptr(&self.tops), ptr(&self.best));
        let (leaders, sizes) = (ptr(&self.leaders), ptr(&self.sizes));
        let (first, chosen) = (ptr(&self.first), ptr(&self.chosen));
        let (many, left) = (ptr(&self.counts), unsafe { ptr(&self.counts).add(1) });
        macro_rules! sketch {
            ($tokens:literal) => {{
                let blocks = LaunchConfig {
                    shared_mem_bytes: shared_bytes($tokens) as u32,
                    ..grid(SMS, THREADS)
                };
                let name = gpu::sketch_ptx_name::<$tokens>();
                device.widen(g.as_cuda_module(), name, device.most_shared)?;
                let (codes, steps) = (ptr(&self.codes), ptr(&self.steps));
                g.sketch::<$tokens>(
                    s, blocks, codes, steps, self.base, x.values, stride, near, tops, rows, tokens,
                )?
            }};
        }
        device.timed("sketch", self.bytes(), || unsafe {
            match few {
                1 => sketch!(1),
                2 => sketch!(2),
                3..=4 => sketch!(4),
                _ => sketch!(8),
            }
            Ok(())
        })?;
        device.timed("lead", 0, || unsafe {
            let count = (SMS * LINES) as u32;
            Ok(g.lead(
                s,
                grid(few, 32),
                tops,
                count,
                x.values,
                stride,
                leaders,
                sizes,
                first,
                many,
                left,
            )?)
        })?;
        let read = |name, streams, count| {
            let chosen = Some(Chosen { streams, count });
            device.timed(name, 0, || {
                words.multiply(device, &device.packed, scales, x, exact, STORE, chosen)
            })
        };
        read("logits first", first, many)?;
        device.timed("sift", 8 * self.rows, || unsafe {
            let rests = ptr(&self.rests);
            Ok(g.sift(
                s,
                grid(SMS, BLOCK),
                near,
                rests,
                exact,
                leaders,
                sizes,
                chosen,
                left,
                rows,
                tokens,
            )?)
        })?;
        read("logits left", chosen, left)?;
        device.timed("settle words", 0, || unsafe {
            Ok(g.settle_words(s, grid(few, FEW), exact, chosen, left, best, rows)?)
        })?;
        let found = self.best.to_host_vec(s)?;
        let words = found.chunks_exact(2 * PARTS).take(few);
        words.map(|parts| best_of(parts, self.rows)).collect()
    }
}

fn best_of(parts: &[u32], rows: usize) -> Res<u32> {
    let top = |a: &&[u32], b: &&[u32]| {
        let (x, y) = (f32::from_bits(a[0]), f32::from_bits(b[0]));
        y.total_cmp(&x).then(a[1].cmp(&b[1]))
    };
    let best = parts.chunks_exact(2).min_by(top).map(|b| (b[0], b[1]));
    let is_word =
        |&(score, id): &(u32, u32)| f32::from_bits(score).is_finite() && (id as usize) < rows;
    let found = best.filter(is_word).ok_or("no finite logit")?;
    Ok(found.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_of_the_best_words_wins_and_no_score_is_an_error() {
        let parts = |all: [(f32, u32); 3]| all.map(|(v, id)| [v.to_bits(), id]).concat();
        let nothing = (f32::MIN, u32::MAX);
        let two = parts([(1.5, 9), (2.0, 7), (2.0, 4)]);
        assert_eq!(best_of(&two, 10).unwrap(), 4);
        assert_eq!(
            best_of(&parts([nothing, (-3.0, 8), nothing]), 10).unwrap(),
            8
        );
        assert!(best_of(&parts([nothing; 3]), 10).is_err());
        assert!(best_of(&parts([(f32::INFINITY, 1), nothing, nothing]), 10).is_err());
    }
}
