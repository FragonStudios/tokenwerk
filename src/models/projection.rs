mod ops;

use crate::device::{Batch, Device, MOST_ROWS, Res, Single, Weights, grid, plane, ptr, turns};
use crate::format::Brain;
use crate::kernels::{BLOCK, MAX_COLS, NORM, PICK, PLAIN, STORE, TILE_ROWS, WARP_TOKENS, WARPS};
use crate::matrix::Storage;
use cuda_core::DeviceBuffer;
use std::ptr::{null, null_mut};

pub struct Projection {
    pub embedding: DeviceBuffer<f32>,
    pub state: DeviceBuffer<f32>,
    pub weight: Weights,
}

pub struct Scratch {
    gpu: ops::gpu::LoadedModule,
    count: usize,
    width: usize,
    high: DeviceBuffer<u16>,
    low: DeviceBuffer<u16>,
    partials: DeviceBuffer<u32>,
    answers: DeviceBuffer<u32>,
}

fn capacity(count: usize, width: usize) -> Res<usize> {
    if !(1..=TILE_ROWS as usize).contains(&count)
        || width == 0
        || width > u32::MAX as usize / 4
        || !width.is_multiple_of(TILE_ROWS as usize)
    {
        return Err("unsupported projection dimensions".into());
    }
    let padded = if count <= WARP_TOKENS as usize {
        WARP_TOKENS
    } else {
        TILE_ROWS
    };
    Ok(2 * width * padded as usize)
}

fn single_width(cols: usize) -> bool {
    cols.is_multiple_of(512) && (cols <= MAX_COLS || cols.is_multiple_of(1024))
}

impl Scratch {
    pub fn new(d: &Device, count: usize, width: usize) -> Res<Self> {
        let size = capacity(count, width)?;
        let vocab = d.logits.len() / MOST_ROWS;
        let tiles = vocab.div_ceil(PICK as usize);
        Ok(Self {
            gpu: ops::gpu::load(&d.context)?,
            count,
            width,
            high: d.zeroed(size)?,
            low: d.zeroed(size)?,
            partials: d.zeroed(3 * count.min(MOST_ROWS) * tiles)?,
            answers: d.zeroed(2 * count)?,
        })
    }

    fn check(&self, rows: usize, gains: &DeviceBuffer<f32>) -> Res<()> {
        if rows == 0 || rows > self.count || gains.len() != self.width {
            return Err("invalid projection row count or gain width".into());
        }
        Ok(())
    }

    pub fn normalize(
        &self,
        d: &Device,
        rows: usize,
        gains: &DeviceBuffer<f32>,
        input: *const f32,
        out: *mut f32,
    ) -> Res<()> {
        self.check(rows, gains)?;
        if input.is_null() || out.is_null() {
            return Err("missing normalization buffer".into());
        }
        unsafe {
            self.gpu.normalized_rows(
                d.now(),
                grid(rows, BLOCK),
                input,
                null(),
                ptr(gains),
                null(),
                out,
                null_mut(),
                null_mut(),
                self.width as u32,
                d.eps,
            )?;
        }
        Ok(())
    }

    fn product(
        &self,
        d: &Device,
        name: &'static str,
        weights: &Weights,
        start: usize,
        rows: usize,
        output: *mut f32,
    ) -> Res<()> {
        let offset = start * weights.cols;
        d.gemm(
            rows,
            Batch {
                name,
                weights,
                input: (
                    ptr(&self.high).wrapping_add(offset),
                    ptr(&self.low).wrapping_add(offset),
                ),
                stride: weights.cols,
                output,
                gated: (null_mut(), null_mut()),
                finish: STORE,
            },
        )
    }

    fn select(&self, d: &Device, start: usize, rows: usize, vocab: usize) -> Res<()> {
        let tiles = vocab.div_ceil(PICK as usize);
        let logits = ptr(&d.logits).cast::<u32>();
        let partials = ptr(&self.partials);
        let answers = ptr(&self.answers).wrapping_add(2 * start);
        d.timed("pick", rows * vocab * size_of::<f32>(), || unsafe {
            self.gpu.best_probability::<false>(
                d.now(),
                plane(tiles, rows, 32),
                logits,
                vocab as u32,
                partials,
            )?;
            self.gpu.best_probability::<true>(
                d.now(),
                plane(1, rows, 32),
                partials,
                tiles as u32,
                answers,
            )?;
            Ok(())
        })
    }
}

impl Projection {
    pub fn apply(
        &self,
        d: &Device,
        count: usize,
        embeddings: *const f32,
        states: *const f32,
        out: *mut f32,
        scratch: &Scratch,
    ) -> Res<()> {
        scratch.check(count, &self.embedding)?;
        let width = scratch.width;
        if self.state.len() != width
            || self.weight.rows != width
            || self.weight.cols != 2 * width
            || self.weight.storage != Storage::Bf16
            || embeddings.is_null()
            || states.is_null()
            || out.is_null()
        {
            return Err("invalid BF16 projection".into());
        }
        let single = count == 1 && single_width(self.weight.cols);
        let high = ptr(&scratch.high);
        let full = if single {
            high.cast::<f32>()
        } else {
            null_mut()
        };
        unsafe {
            scratch.gpu.normalized_rows(
                d.now(),
                grid(count * 2, BLOCK),
                embeddings,
                states,
                ptr(&self.embedding),
                ptr(&self.state),
                full,
                high,
                ptr(&scratch.low),
                width as u32,
                d.eps,
            )?;
        }
        if single {
            d.gemv(Single {
                name: "enter",
                weights: &self.weight,
                input: full,
                norm: None,
                mode: PLAIN,
                output: out,
                finish: STORE,
            })
        } else {
            scratch.product(d, "enter", &self.weight, 0, count, out)
        }
    }
}

pub fn predict(
    d: &Device,
    head: &Weights,
    norm: &DeviceBuffer<f32>,
    states: *const f32,
    count: usize,
    scratch: &Scratch,
) -> Res<Vec<(u32, f32)>> {
    scratch.check(count, norm)?;
    let (vocab, width) = (head.rows, head.cols);
    let tiled = vocab.is_multiple_of(TILE_ROWS as usize);
    if !matches!(head.storage, Storage::Bf16 | Storage::Ternary)
        || (head.storage == Storage::Ternary && !width.is_multiple_of(1024))
        || width != scratch.width
        || states.is_null()
        || vocab == 0
        || vocab != d.logits.len() / MOST_ROWS
        || !vocab.is_multiple_of(WARPS as usize)
        || (!tiled && !single_width(width))
    {
        return Err("invalid prediction head".into());
    }
    let vectors = width.is_multiple_of(1024);
    let batch = !vectors && tiled && (count > 1 || !single_width(width));
    if batch {
        unsafe {
            d.dense.normalize::<Brain>(
                d.now(),
                grid(count, BLOCK),
                states,
                ptr(norm),
                ptr(&scratch.high),
                ptr(&scratch.low),
                width as u32,
                d.eps,
            )?;
        }
    }
    for (start, rows) in turns(count, MOST_ROWS) {
        if vectors {
            d.vectors(
                rows,
                Single {
                    name: "logits",
                    weights: head,
                    input: states.wrapping_add(start * width),
                    norm: Some(norm),
                    mode: NORM,
                    output: ptr(&d.logits),
                    finish: STORE,
                },
            )?;
        } else if batch {
            scratch.product(d, "logits", head, start, rows, ptr(&d.logits))?;
        } else {
            for row in 0..rows {
                d.gemv(Single {
                    name: "logits",
                    weights: head,
                    input: states.wrapping_add((start + row) * width),
                    norm: Some(norm),
                    mode: NORM,
                    output: ptr(&d.logits).wrapping_add(row * vocab),
                    finish: STORE,
                })?;
            }
        }
        scratch.select(d, start, rows, vocab)?;
    }
    let answers = scratch.answers.to_host_vec(d.now())?;
    answers[..2 * count]
        .chunks_exact(2)
        .map(|pair| {
            let token = pair[0];
            let chance = f32::from_bits(pair[1]);
            if token as usize >= vocab || !(0.0 < chance && chance <= 1.0) {
                return Err("no finite prediction".into());
            }
            Ok((token, chance))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::Matrix;

    #[test]
    fn scratch_covers_full_tiles_even_in_the_last_head_group() {
        for count in 1..=128 {
            let width = 5120;
            let size = capacity(count, width).unwrap();
            let padded = if count <= 32 { 32 } else { 128 };
            assert_eq!(size, 2 * padded * width);
            for (start, rows) in turns(count, MOST_ROWS) {
                assert!(rows <= WARP_TOKENS as usize);
                assert!((start + WARP_TOKENS as usize) * width <= size);
            }
        }
        for (rows, width) in [(0, 1024), (129, 1024), (1, 0), (8, 511), (8, usize::MAX)] {
            assert!(capacity(rows, width).is_err());
        }
        assert!(single_width(5120));
        assert!(!single_width(128));
        assert!(!single_width(4608));
    }

    fn sparse(
        d: &Device,
        rows: usize,
        cols: usize,
        entries: impl Iterator<Item = (usize, usize, f32)>,
    ) -> Res<Weights> {
        let mut codes = vec![0; 2 * rows * cols];
        for (row, col, value) in entries {
            let start = 2 * (row * cols + col);
            codes[start..start + 2].copy_from_slice(&value.to_le_bytes()[2..]);
        }
        d.upload(&Matrix {
            storage: Storage::Bf16,
            rows,
            cols,
            codes,
            scales: Vec::new(),
        })
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn projection_normalizes_each_row_and_input_independently() -> Res<()> {
        let (rows, w) = (128, 512);
        let d = Device::open(1e-6, 128)?;
        let scratch = Scratch::new(&d, rows, w)?;
        let projection = Projection {
            embedding: d.vector(&vec![0.5; w])?,
            state: d.vector(&vec![2.; w])?,
            weight: sparse(
                &d,
                w,
                2 * w,
                (0..w).flat_map(|i| [(i, i, 1.), (i, w + i, -0.25)]),
            )?,
        };
        let a: Vec<_> = (0..rows * w).map(|i| (i % 97) as f32 / 31. - 1.5).collect();
        let b: Vec<_> = (0..rows * w).map(|i| (i % 167) as f32 - 110.).collect();
        let (embedding, state) = (d.vector(&a)?, d.vector(&b)?);
        let out = d.zeroed(rows * w)?;
        let rms = |v: &[f32]| (d.eps + v.iter().map(|x| x * x).sum::<f32>() / w as f32).sqrt();
        scratch.normalize(&d, rows, &projection.state, ptr(&state), ptr(&out))?;
        let normalized = out.to_host_vec(d.now())?;
        for count in [1, 2, 33, rows] {
            projection.apply(&d, count, ptr(&embedding), ptr(&state), ptr(&out), &scratch)?;
            let actual = out.to_host_vec(d.now())?;
            for row in 0..count {
                let first = row * w;
                let x = rms(&a[first..first + w]);
                let y = rms(&b[first..first + w]);
                for i in first..first + w {
                    assert!((normalized[i] - 2. * b[i] / y).abs() < 1e-5);
                    let expected = 0.5 * a[i] / x - 0.5 * b[i] / y;
                    assert!((actual[i] - expected).abs() < 1e-4, "row {row} at {i}");
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn projection_predicts_across_groups_and_preserves_single_logits() -> Res<()> {
        let (rows, w) = (16, 512);
        for vocab in [1152, 1032] {
            let d = Device::open(1e-6, vocab)?;
            let scratch = Scratch::new(&d, rows, w)?;
            let winner = |i: usize| if i < 8 { i } else { vocab - rows + i };
            let entries = (0..rows).flat_map(|i| [(winner(i), i, 0.25), (16 + i, i, 0.125)]);
            let head = sparse(&d, vocab, w, entries)?;
            let norm = d.vector(&vec![1.; w])?;
            let mut input = vec![0.; w * rows];
            for row in 1..rows {
                input[row * w + row] = 1.;
            }
            let x = d.vector(&input)?;
            let result = predict(&d, &head, &norm, ptr(&x), rows, &scratch)?;
            let score = 0.25 / (1.0 / w as f32 + d.eps).sqrt();
            let chance = 1.0 / (1.0 + (-score / 2.).exp() + (vocab - 2) as f32 * (-score).exp());
            assert_eq!(result.len(), rows);
            for (i, &(id, p)) in result.iter().enumerate() {
                assert_eq!(id as usize, winner(i));
                let expected = if i == 0 { 1. / vocab as f32 } else { chance };
                assert!((p - expected).abs() < 1e-4, "row {i}: {p} vs {expected}");
            }
            let last = ptr(&x).wrapping_add((rows - 1) * w);
            let id = d.greedy(&head, last, Some(&norm))?;
            let logits = d.logits.to_host_vec(d.now())?;
            let one = predict(&d, &head, &norm, last, 1, &scratch)?;
            assert_eq!(one[0].0, id);
            assert!((one[0].1 - chance).abs() < 1e-5);
            assert_eq!(d.logits.to_host_vec(d.now())?[..vocab], logits[..vocab]);
            assert!(predict(&d, &head, &norm, ptr(&x), rows + 1, &scratch).is_err());
            let invalid = d.vector(&vec![f32::NAN; w])?;
            assert!(predict(&d, &head, &norm, ptr(&invalid), 1, &scratch).is_err());
        }
        Ok(())
    }
}
