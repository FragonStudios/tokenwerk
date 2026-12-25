use crate::device::{Device, Res, Weights, plane, ptr, turns};
use crate::kernels::columns::gpu::{LoadedModule, multiply_ptx_name};
use crate::kernels::columns::{
    COLS, DENSE_BLOCK, DENSE_ROWS, DENSE_WARPS, PAIR_STEPS, PARTS_BLOCK, PARTS_ROWS,
    PARTS_SHARED_BYTES, SCALE_ROWS, dense_shared_bytes, share_of,
};
use crate::kernels::experts::PACKED_GROUP;
use crate::kernels::{BLOCK, ROUND};
use crate::matrix::Storage;
use cuda_core::{DeviceBuffer, LaunchConfig};

pub struct Columns {
    rows: usize,
    cols: usize,
    pub codes: DeviceBuffer<u8>,
    pub scales: DeviceBuffer<u8>,
    tops: DeviceBuffer<u16>,
    steps: DeviceBuffer<u32>,
}

pub struct Rowwise {
    pub is_packed: bool,
    pub rows: usize,
    pub cols: usize,
    pub parts: usize,
    pub apart: usize,
    pub codes: *const u8,
    pub scales: *const u8,
}

#[derive(Clone, Copy)]
pub struct Product {
    pub name: &'static str,
    pub tokens: usize,
    pub input: *const f32,
    pub stride: usize,
    pub output: *mut f32,
    pub finish: u32,
    pub active: usize,
}

pub struct PartsProduct {
    pub name: &'static str,
    pub tokens: usize,
    pub items: *const u32,
    pub count: usize,
    pub input: *const f32,
    pub output: *mut f32,
    pub active: usize,
}

impl Columns {
    pub fn of(device: &Device, gpu: &LoadedModule, w: &Weights) -> Res<Option<Self>> {
        if !matches!(w.storage, Storage::MxFp8) || w.cols != COLS {
            return Ok(None);
        }
        let from = Rowwise {
            is_packed: false,
            rows: w.rows,
            cols: w.cols,
            parts: 1,
            apart: 0,
            codes: ptr(&w.plain.codes),
            scales: ptr(&w.plain.scales),
        };
        Self::turned(device, gpu, from).map(Some)
    }

    pub fn turned(device: &Device, gpu: &LoadedModule, from: Rowwise) -> Res<Self> {
        let (rows, cols, s) = (from.rows, from.cols, &device.stream);
        let values = rows * cols;
        let (per_byte, every) = if from.is_packed {
            (2, PACKED_GROUP)
        } else {
            (1, 1)
        };
        let (bytes, groups) = (values / per_byte, values / SCALE_ROWS as usize);
        let codes = device.zeroed::<u8>(from.parts * bytes)?;
        let scales = device.zeroed::<u8>(from.parts * groups)?;
        let (code_blocks, scale_blocks) = (
            plane(bytes.div_ceil(BLOCK as usize), from.parts, BLOCK),
            plane(groups.div_ceil(BLOCK as usize), from.parts, BLOCK),
        );
        let (r, c) = (rows as u32, cols as u32);
        let scale_apart = (from.apart / SCALE_ROWS as usize) as u32;
        unsafe {
            let to = ptr(&codes);
            if from.is_packed {
                let apart = scale_apart * PACKED_GROUP as u32;
                gpu.turn_packed(s, code_blocks, from.codes, apart, to, r, c)?;
            } else {
                gpu.turn(s, code_blocks, from.codes, to, r, c)?;
            }
            gpu.turn_scales(
                s,
                scale_blocks,
                from.scales,
                every as u32,
                scale_apart,
                ptr(&scales),
                r,
                c,
            )?;
        }
        let tops = device.zeroed::<u16>(from.parts * rows / 2)?;
        let steps = device.zeroed::<u32>(from.parts * groups / (2 * PAIR_STEPS))?;
        let blocks = steps.len() / from.parts / BLOCK as usize;
        unsafe {
            let (scales, tops, steps) = (ptr(&scales), ptr(&tops), ptr(&steps));
            gpu.narrow(
                s,
                plane(blocks, from.parts, BLOCK),
                scales,
                tops,
                steps,
                r,
                c,
            )?;
        }
        s.synchronize()?;
        device.count_weights(codes.len() + scales.len() + 2 * tops.len() + 4 * steps.len());
        Ok(Self {
            rows,
            cols,
            codes,
            scales,
            tops,
            steps,
        })
    }

    pub fn multiply(&self, device: &Device, gpu: &LoadedModule, p: Product) -> Res<()> {
        for (first, tokens) in turns(p.tokens, ROUND) {
            let part = Product {
                tokens,
                input: unsafe { p.input.add(first * p.stride) },
                output: unsafe { p.output.add(first * self.rows) },
                ..p
            };
            self.multiply_few(device, gpu, part)?;
        }
        Ok(())
    }

    fn multiply_few(&self, device: &Device, gpu: &LoadedModule, p: Product) -> Res<()> {
        let (s, rows) = (device.now(), self.rows as u32);
        let (codes, scales) = (ptr(&self.codes), ptr(&self.scales));
        let (tops, steps) = (ptr(&self.tops), ptr(&self.steps));
        let (x, stride, y, tokens) = (p.input, p.stride as u32, p.output, p.tokens as u32);
        macro_rules! launch {
            ($tokens:literal) => {{
                let blocks = LaunchConfig {
                    shared_mem_bytes: dense_shared_bytes($tokens) as u32,
                    ..plane(self.rows / DENSE_ROWS, 1, DENSE_BLOCK)
                };
                let name = multiply_ptx_name::<$tokens>();
                device.widen(gpu.as_cuda_module(), name, device.most_shared)?;
                gpu.multiply::<$tokens>(
                    s, blocks, codes, scales, tops, steps, x, stride, y, rows, tokens, p.finish,
                )?
            }};
        }
        let bytes = p.active * self.rows + 2 * self.tops.len() + 4 * self.steps.len();
        device.timed(p.name, bytes, || unsafe {
            match p.tokens {
                1 => launch!(1),
                2 => launch!(2),
                3..=4 => launch!(4),
                _ => launch!(8),
            }
            Ok(())
        })
    }

    pub fn multiply_parts(&self, device: &Device, gpu: &LoadedModule, p: PartsProduct) -> Res<()> {
        let (s, rows) = (device.now(), self.rows as u32);
        let (codes, scales) = (ptr(&self.codes), ptr(&self.scales));
        let (tops, steps) = (ptr(&self.tops), ptr(&self.steps));
        let (items, x, y) = (p.items, p.input, p.output);
        let blocks = LaunchConfig {
            shared_mem_bytes: PARTS_SHARED_BYTES as u32,
            ..plane(self.rows / PARTS_ROWS, p.count, PARTS_BLOCK)
        };
        let steps_bytes = self.rows * self.cols / SCALE_ROWS as usize / 4;
        let bytes = p.active * self.rows / 2 + p.count * steps_bytes;
        device.timed(p.name, bytes, || unsafe {
            if p.tokens == 1 {
                gpu.multiply_parts::<1>(s, blocks, codes, scales, tops, steps, items, x, y, rows)?;
            } else {
                gpu.multiply_parts::<4>(s, blocks, codes, scales, tops, steps, items, x, y, rows)?;
            }
            Ok(())
        })
    }
}
