mod codes;
mod host;
mod tiled;

pub use self::host::{Form, narrow_scales};
use self::host::{Host, Shape};
use self::tiled::tiled;
use crate::device::{Device, Res, grid, ptr, turns};
use crate::kernels::ROUND;
use crate::kernels::packed::{PEEK, gpu};
use crate::kernels::tiles::{self, TILE};
use crate::matrix::Matrix;
use cuda_core::{DeviceBuffer, LaunchConfig};
use std::ptr::null;

pub struct Packed {
    shape: Shape,
    is_wide: bool,
    common: usize,
    fixed: DeviceBuffer<u32>,
    words: DeviceBuffer<u32>,
    starts: DeviceBuffer<u32>,
    tops: DeviceBuffer<u8>,
    shifts: DeviceBuffer<u64>,
    table: DeviceBuffer<u8>,
}

pub struct Input {
    pub values: *const f32,
    pub stride: usize,
    pub tokens: usize,
}

#[derive(Clone, Copy)]
pub struct Chosen {
    pub streams: *const u32,
    pub count: *const u32,
}

const BESIDE: u32 = 50_000;

fn width_of(tokens: usize) -> usize {
    tokens.next_power_of_two()
}

fn shared_bytes(tokens: usize, cols: usize) -> u32 {
    (PEEK + 4 * tokens * cols) as u32
}

impl Packed {
    pub fn of(device: &Device, m: &Matrix, form: Form) -> Res<Self> {
        let turned = (form.parts > 0).then(|| tiled(m, form.parts));
        let m = turned.as_ref().unwrap_or(m);
        let host = Host::pack(m, form)?;
        host.check(m)?;
        let s = &device.stream;
        let packed = Self {
            common: host.common,
            fixed: DeviceBuffer::from_host(s, &host.fixed)?,
            words: DeviceBuffer::from_host(s, &host.words)?,
            starts: DeviceBuffer::from_host(s, &host.starts)?,
            tops: DeviceBuffer::from_host(s, &host.tops)?,
            shifts: DeviceBuffer::from_host(s, &host.shifts)?,
            table: DeviceBuffer::from_host(s, &host.table)?,
            shape: host.shape,
            is_wide: host.wide.is_some(),
        };
        device.count_weights(packed.bytes());
        Ok(packed)
    }

    pub fn bytes(&self) -> usize {
        4 * (self.fixed.len() + self.words.len() + self.starts.len() + 2 * self.shifts.len())
    }

    pub fn multiply(
        &self,
        device: &Device,
        g: &gpu::LoadedModule,
        scales: *const u8,
        x: &Input,
        y: *mut f32,
        finish: u32,
        chosen: Option<Chosen>,
    ) -> Res<()> {
        let in_tiles = self.shape.form.parts > 0;
        let rows = self.shape.rows / self.shape.form.parts.max(1);
        let most = if in_tiles || chosen.is_some() {
            ROUND
        } else {
            ROUND / 2
        };
        for (first, tokens) in turns(x.tokens, most) {
            let part = Input {
                values: unsafe { x.values.add(first * x.stride) },
                stride: x.stride,
                tokens,
            };
            let y = unsafe { y.add(first * rows) };
            if in_tiles {
                self.multiply_tiles(device, scales, &part, y, finish)?;
            } else {
                self.multiply_rows(device, g, scales, &part, y, finish, chosen)?;
            }
        }
        Ok(())
    }

    fn multiply_tiles(
        &self,
        device: &Device,
        scales: *const u8,
        x: &Input,
        y: *mut f32,
        finish: u32,
    ) -> Res<()> {
        let form = self.shape.form;
        let (rows, cols) = (self.shape.rows / form.parts, self.shape.cols * form.parts);
        let sums = 16 * form.threads;
        let tiles = self.shape.cols / TILE;
        let room = if form.threads < 512 {
            BESIDE / 2
        } else {
            BESIDE
        };
        let fits = |sweeps: &usize| shared_bytes(width_of(x.tokens), cols / sweeps) <= room;
        let sweeps = (1..=tiles)
            .filter(|n| tiles % n == 0)
            .find(fits)
            .unwrap_or(1);
        let g = &device.tiles;
        macro_rules! launch {
            ($tokens:literal, $split:literal, $wide:literal) => {{
                let config = LaunchConfig {
                    shared_mem_bytes: shared_bytes($tokens, cols / sweeps).max(PEEK as u32 + sums),
                    ..grid(form.blocks, form.threads)
                };
                let name = tiles::gpu::multiply_tiles_ptx_name::<$tokens, $split, $wide>();
                device.widen(g.as_cuda_module(), name, device.most_shared)?;
                g.multiply_tiles::<$tokens, $split, $wide>(
                    device.now(),
                    config,
                    ptr(&self.fixed),
                    ptr(&self.words),
                    ptr(&self.starts),
                    ptr(&self.tops),
                    ptr(&self.shifts),
                    scales,
                    ptr(&self.table) as *const u32,
                    x.values,
                    x.stride as u32,
                    y,
                    rows as u32,
                    cols as u32,
                    x.tokens as u32,
                    finish,
                    self.common as u32,
                    form.parts as u32,
                    sweeps as u32,
                )?
            }};
        }
        unsafe {
            match (x.tokens, form.parts > 1, self.is_wide) {
                (1, false, false) => launch!(1, false, false),
                (2, false, false) => launch!(2, false, false),
                (3..=4, false, false) => launch!(4, false, false),
                (_, false, false) => launch!(8, false, false),
                (1, true, false) => launch!(1, true, false),
                (2, true, false) => launch!(2, true, false),
                (3..=4, true, false) => launch!(4, true, false),
                (_, true, false) => launch!(8, true, false),
                (1, _, true) => launch!(1, true, true),
                (2, _, true) => launch!(2, true, true),
                (3..=4, _, true) => launch!(4, true, true),
                (_, _, true) => launch!(8, true, true),
            }
        }
        Ok(())
    }

    fn multiply_rows(
        &self,
        device: &Device,
        g: &gpu::LoadedModule,
        scales: *const u8,
        x: &Input,
        y: *mut f32,
        finish: u32,
        chosen: Option<Chosen>,
    ) -> Res<()> {
        let Shape {
            rows,
            cols,
            span,
            form,
        } = self.shape;
        let (rows, columns, span) = (rows as u32, cols as u32, span as u32);
        let (stride, tokens, common) = (x.stride as u32, x.tokens as u32, self.common as u32);
        let all = Chosen {
            streams: null(),
            count: null(),
        };
        let of = chosen.unwrap_or(all);
        macro_rules! launch {
            ($tokens:literal, $chosen:literal) => {{
                let config = LaunchConfig {
                    shared_mem_bytes: shared_bytes($tokens, cols),
                    ..grid(form.blocks, form.threads)
                };
                let name = gpu::multiply_ptx_name::<$tokens, $chosen>();
                device.widen(g.as_cuda_module(), name, device.most_shared)?;
                g.multiply::<$tokens, $chosen>(
                    device.now(),
                    config,
                    ptr(&self.fixed),
                    ptr(&self.words),
                    ptr(&self.starts),
                    ptr(&self.shifts),
                    scales,
                    ptr(&self.table) as *const u32,
                    x.values,
                    stride,
                    y,
                    rows,
                    columns,
                    tokens,
                    finish,
                    span,
                    common,
                    of.streams,
                    of.count,
                )?
            }};
        }
        unsafe {
            match (x.tokens, chosen.is_some()) {
                (1, false) => launch!(1, false),
                (2, false) => launch!(2, false),
                (_, false) => launch!(4, false),
                (1, true) => launch!(1, true),
                (2..=4, true) => launch!(4, true),
                (_, true) => launch!(8, true),
            }
        }
        Ok(())
    }
}
