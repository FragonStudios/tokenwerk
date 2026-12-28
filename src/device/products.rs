use super::weights::Pair;
use super::{Device, Res, Weights, evenly, for_format, grid, ptr};
use crate::kernels::sheets::{SHEET_ROWS, STEP};
use crate::kernels::{
    ADD, BEND, BLOCK, GAP, GATE, LEAN, LEAN_ADD, MAX_COLS, NORM, PLAIN, STORE, TILE_ROWS,
    WARP_TOKENS, WARPS, dense, fast, rounded, sheets, whole,
};
use crate::matrix::Storage;
use crate::packed::{Input, Packed};
use crate::profile::Work;
use cuda_core::{DeviceBuffer, LaunchConfig, sys};
use cuda_device::barrier::Barrier;
use cuda_device::tma::TmaDescriptor;
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ptr::{null, null_mut};

#[cfg(test)]
mod tests;

pub struct Single<'a> {
    pub name: &'static str,
    pub weights: &'a Weights,
    pub input: *const f32,
    pub norm: Option<&'a DeviceBuffer<f32>>,
    pub mode: u32,
    pub output: *mut f32,
    pub finish: u32,
}

pub struct Few<'a> {
    pub name: &'static str,
    pub weights: &'a Weights,
    pub input: *const f32,
    pub stride: usize,
    pub output: *mut f32,
    pub finish: u32,
}

pub struct Batch<'a> {
    pub name: &'static str,
    pub weights: &'a Weights,
    pub input: (*const u16, *const u16),
    pub stride: usize,
    pub output: *mut f32,
    pub gated: (*mut u16, *mut u16),
    pub finish: u32,
}

#[derive(Clone, Copy)]
pub struct Digits {
    pub codes: *mut u8,
    pub tops: *mut f32,
    pub whole: *mut u16,
    pub count: usize,
    pub rest: usize,
}

impl Digits {
    pub const NONE: Self = Self {
        codes: null_mut(),
        tops: null_mut(),
        whole: null_mut(),
        count: 0,
        rest: 0,
    };

    pub fn behind(codes: *mut u8, values: usize, count: usize, rest: usize) -> Self {
        let tops = match count {
            1 => unsafe { codes.add(values + rest) as *mut f32 },
            _ => null_mut(),
        };
        let whole = null_mut();
        Self {
            codes,
            tops,
            whole,
            count,
            rest,
        }
    }

    pub fn from_row(self, row: usize, width: usize) -> Self {
        let apart = if self.count == 1 { width / 32 } else { 4 };
        self.moved(row * width * self.count, row * apart, row * width)
    }

    pub fn from_column(self, column: usize) -> Self {
        let apart = if self.count == 1 { column / 32 } else { 0 };
        self.moved(column, apart, column)
    }

    fn moved(self, codes: usize, tops: usize, whole: usize) -> Self {
        unsafe {
            Self {
                codes: self.codes.add(codes),
                tops: self.tops.byte_add(tops),
                whole: self.whole.add(whole),
                ..self
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct DigitBatch<'a> {
    pub name: &'static str,
    pub weights: &'a Weights,
    pub input: Digits,
    pub stride: usize,
    pub output: *mut f32,
    pub bent: Digits,
    pub finish: u32,
}

const SWEEP: u32 = 1024;

#[derive(Clone, Copy)]
struct Tile {
    codes: *const u8,
    scales: *const u8,
    x: *const u8,
    x_scales: *const u8,
    bytes: usize,
    x_bytes: usize,
    stride: usize,
}

pub struct Frame {
    columns: u32,
    warps: u32,
    shared_mem_bytes: u32,
}

impl Frame {
    fn halves(columns: u32, stages: u32, line: u32, run: u32, storage: Storage) -> Self {
        let line_bytes = TILE_ROWS * (line + GAP);
        let codes = match storage.packing() {
            1 => 2 * TILE_ROWS * (run + GAP),
            _ => 2 * TILE_ROWS * run + line_bytes,
        };
        let inputs = 2 * columns * WARP_TOKENS * (line + GAP) * stages;
        Self {
            columns,
            warps: 2 * columns,
            shared_mem_bytes: inputs + codes,
        }
    }

    pub fn digits(half_bytes: bool, digits: u32, columns: u32, stages: u32) -> Self {
        let run = if half_bytes { fast::RUN / 2 } else { fast::RUN };
        let inputs = digits * columns * WARP_TOKENS * (fast::LINE + GAP) * stages;
        let codes = 2 * TILE_ROWS * (run + GAP) + 8 * TILE_ROWS;
        Self {
            columns,
            warps: 2 * columns,
            shared_mem_bytes: inputs + codes,
        }
    }

    fn rounded() -> Self {
        let held = rounded::TILE_COLUMNS * WARP_TOKENS + TILE_ROWS;
        Self {
            columns: rounded::TILE_COLUMNS,
            warps: 2 * rounded::TILE_COLUMNS,
            shared_mem_bytes: 3 * held * rounded::LINE,
        }
    }

    pub fn experts_up() -> Self {
        Self {
            columns: 2,
            warps: whole::GROUPS * whole::SIDES,
            shared_mem_bytes: whole::shared_bytes(),
        }
    }

    pub fn streamed(half_bytes: bool, fours: usize, columns: u32, digits: u32) -> Self {
        let line = rounded::LINE;
        let run = if half_bytes { line / 2 } else { line };
        let inputs = digits * columns * WARP_TOKENS;
        let scales = 4 * rounded::AHEAD;
        let barriers = 4 * size_of::<Barrier>() as u32;
        Self {
            columns,
            warps: TILE_ROWS / 16 / fours as u32 * columns + 1,
            shared_mem_bytes: 2 * (inputs * (line + scales) + TILE_ROWS * (run + scales))
                + barriers,
        }
    }

    pub fn launch(&self, grid_dim: (u32, u32, u32)) -> LaunchConfig {
        LaunchConfig {
            grid_dim,
            block_dim: (self.warps * 32, 1, 1),
            shared_mem_bytes: self.shared_mem_bytes,
        }
    }

    fn tiles(&self, rows: usize, tokens: usize) -> Res<LaunchConfig> {
        self.sweeps(rows, tokens, SWEEP)
    }

    pub fn sweeps(&self, rows: usize, tokens: usize, sweep: u32) -> Res<LaunchConfig> {
        let held = self.columns * WARP_TOKENS;
        let (groups, sweep) = ((tokens as u32).div_ceil(held), sweep.div_ceil(held));
        let tiles = evenly(rows, TILE_ROWS as usize, "rows of a tile")? as u32;
        Ok(self.launch((groups.min(sweep), tiles, groups.div_ceil(sweep))))
    }

    pub fn items(&self, rows: usize, count: usize) -> Res<LaunchConfig> {
        let tiles = evenly(rows, TILE_ROWS as usize, "rows of a tile")? as u32;
        Ok(self.launch((tiles, count as u32, 1)))
    }
}

#[derive(Clone, Copy)]
pub struct Plane {
    pub from: *const u8,
    pub width: usize,
    pub stride: usize,
    pub rows: usize,
}

impl Plane {
    pub fn whole(from: *const u8, width: usize, rows: usize) -> Self {
        Self {
            from,
            width,
            stride: width,
            rows,
        }
    }

    pub fn described(self, line: u32, tall: u32) -> Res<TmaDescriptor> {
        let mut map = MaybeUninit::<sys::CUtensorMap>::zeroed();
        let (sizes, strides) = ([self.width as u64, self.rows as u64], [self.stride as u64]);
        let (tile, steps) = ([line, tall], [1u32, 1]);
        let turned = match line {
            128 => sys::CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_128B,
            64 => sys::CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_64B,
            _ => sys::CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_NONE,
        };
        let result = unsafe {
            sys::cuTensorMapEncodeTiled(
                map.as_mut_ptr(),
                sys::CUtensorMapDataType_enum_CU_TENSOR_MAP_DATA_TYPE_UINT8,
                2,
                self.from as *mut c_void,
                sizes.as_ptr(),
                strides.as_ptr(),
                tile.as_ptr(),
                steps.as_ptr(),
                sys::CUtensorMapInterleave_enum_CU_TENSOR_MAP_INTERLEAVE_NONE,
                turned,
                sys::CUtensorMapL2promotion_enum_CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                sys::CUtensorMapFloatOOBfill_enum_CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
            )
        };
        if result != sys::cudaError_enum_CUDA_SUCCESS {
            return Err(format!("no tensor map: {result:?}").into());
        }
        Ok(unsafe { map.as_ptr().cast::<TmaDescriptor>().read() })
    }
}

fn unknown_finish(p: &DigitBatch) -> Res<()> {
    Err(format!("{} cannot finish like {}", p.name, p.finish).into())
}

impl Device {
    fn unpacked(&self, p: &Few, packed: &Packed, tokens: usize) -> Res<()> {
        let (scales, values, stride) = (ptr(&p.weights.plain.scales), p.input, p.stride);
        let x = Input {
            values,
            stride,
            tokens,
        };
        self.timed(p.name, packed.bytes(), || {
            packed.multiply(self, &self.packed, scales, &x, p.output, p.finish, None)
        })
    }

    pub fn gemv(&self, p: Single) -> Res<()> {
        if let (Some(packed), PLAIN) = (&p.weights.packed, p.mode) {
            let Single {
                name,
                weights,
                input,
                output,
                finish,
                ..
            } = p;
            let few = Few {
                name,
                weights,
                input,
                stride: 0,
                output,
                finish,
            };
            return self.unpacked(&few, packed, 1);
        }
        let rows = p.weights.rows;
        self.gemv_lines(p, null(), rows)
    }

    pub fn gemv_lines(&self, p: Single, lines: *const u32, rows: usize) -> Res<()> {
        let p = self.rotate_vector(p, 1)?;
        let norm = p.norm.map_or(null(), |norm| ptr(norm) as *const f32);
        let w = p.weights;
        let packing = w.storage.packing() as usize;
        if (w.cols > MAX_COLS && (w.cols % 1024 != 0 || w.cols > u32::MAX as usize / 2))
            || (packing >= 4 && (w.cols == 0 || !w.cols.is_multiple_of(128 * packing)))
        {
            return Err(format!("{}: unsupported width {}", p.name, w.cols).into());
        }
        if p.mode == NORM && p.norm.is_none_or(|n| n.len() < w.cols) {
            return Err(format!("{}: missing or short normalization weights", p.name).into());
        }
        let codes = ptr(&w.plain.codes) as *const u64;
        let scales = ptr(&w.plain.scales) as *const u8;
        let blocks = grid(evenly(rows, WARPS as usize, p.name)?, BLOCK);
        let (s, g, eps) = (self.now(), &self.dense, self.eps);
        let (cols, finish) = (w.cols as u32, p.finish);
        macro_rules! launch {
            ($tiled:literal) => {
                for_format!(dense w.storage, F => g.gemv::<F, $tiled, 1>(
                    s, blocks, codes, scales, p.input, norm, p.output, cols, p.mode, finish, eps,
                    lines, 1,
                )?)
            };
        }
        self.timed(p.name, w.plain.bytes() / w.rows * rows, || unsafe {
            Ok(if w.cols > MAX_COLS {
                launch!(true)
            } else {
                launch!(false)
            })
        })
    }

    pub fn vectors(&self, tokens: usize, p: Single) -> Res<()> {
        if tokens == 1 {
            return self.gemv(p);
        }
        let p = self.rotate_vector(p, tokens)?;
        let w = p.weights;
        if tokens == 0
            || tokens > 65535
            || !matches!(w.storage, Storage::Bf16 | Storage::MxFp4 | Storage::Ternary)
            || w.cols == 0
            || !w.cols.is_multiple_of(1024)
            || w.cols > u32::MAX as usize / 2
            || (p.mode == NORM && p.norm.is_none_or(|n| n.len() < w.cols))
        {
            return Err(format!("{}: invalid vector batch", p.name).into());
        }
        let columns = evenly(w.rows, WARPS as usize, p.name)?;
        let norm = p.norm.map_or(null(), |norm| ptr(norm) as *const f32);
        macro_rules! run {
            ($format:ty, $group:literal) => {
                self.dense.gemv::<$format, true, $group>(
                    self.now(),
                    super::plane(columns, tokens.div_ceil($group), BLOCK),
                    ptr(&w.plain.codes).cast(),
                    ptr(&w.plain.scales),
                    p.input,
                    norm,
                    p.output,
                    w.cols as u32,
                    p.mode,
                    p.finish,
                    self.eps,
                    null(),
                    tokens as u32,
                )?
            };
        }
        macro_rules! groups {
            ($format:ty) => {
                match tokens {
                    2 => run!($format, 2),
                    3..=4 => run!($format, 4),
                    _ => run!($format, 8),
                }
            };
        }
        self.timed(p.name, w.plain.bytes(), || unsafe {
            Ok(match w.storage {
                Storage::Ternary if tokens == 2 => run!(crate::format::Ternary, 2),
                Storage::Ternary => run!(crate::format::Ternary, 4),
                Storage::MxFp4 => groups!(crate::format::MxFp4),
                _ => groups!(crate::format::Bf16),
            })
        })
    }

    pub fn gemv_few(&self, tokens: usize, p: Few) -> Res<()> {
        let packed = p.weights.packed.as_ref();
        let packed = packed.ok_or_else(|| format!("{} has no packed weights", p.name))?;
        self.unpacked(&p, packed, tokens)
    }

    pub fn gemm(&self, tokens: usize, p: Batch) -> Res<()> {
        let p = self.rotate_batch(p, tokens)?;
        let (s, g, w) = (self.now(), &self.dense, p.weights);
        let codes = ptr(&w.plain.codes) as *const u8;
        let scales = ptr(&w.plain.scales) as *const u8;
        let (high, low) = (p.input.0 as *const u8, p.input.1 as *const u8);
        let (rows, cols) = (w.rows as u32, w.cols as u32);
        let (stride, count) = (p.stride as u32, tokens as u32);
        macro_rules! product {
            ($format:ty,$split:literal,$columns:literal, $stages:literal, $line:literal, $run:literal, $finish:expr) => {{
                let frame = Frame::halves($columns, $stages, $line, $run, w.storage);
                let name = dense::gpu::gemm_ptx_name::<
                    $format,
                    $columns,
                    $stages,
                    $line,
                    $run,
                    { $finish },
                    $split,
                >();
                self.widen(g.as_cuda_module(), name, self.most_shared)?;
                g.gemm::<$format, $columns, $stages, $line, $run, { $finish }, $split>(
                    s,
                    frame.tiles(w.rows, tokens)?,
                    codes,
                    scales,
                    high,
                    low,
                    p.output,
                    p.gated.0,
                    p.gated.1,
                    rows,
                    cols,
                    stride,
                    count,
                )?
            }};
        }
        macro_rules! launch {
            ($($args:tt)*) => {{
                if low.is_null() {
                    product!(crate::format::Bf16,false,$($args)*)
                } else {
                    for_format!(dense w.storage,F=>product!(F,true,$($args)*))
                }
            }};
        }
        if low.is_null() && w.storage != Storage::Bf16 {
            return Err("single input needs BF16".into());
        }
        let packing = w.storage.packing() as usize;
        if packing >= 4 && (w.cols == 0 || !w.cols.is_multiple_of(64 * packing)) {
            return Err(format!("{}: unsupported {:?} width {}", p.name, w.storage, w.cols).into());
        }
        let work = Work {
            bytes: w.plain.bytes(),
            products: 2 * w.rows * w.cols * tokens,
        };
        self.measured(p.name, work, || unsafe {
            Ok(match (p.finish, tokens <= WARP_TOKENS as usize) {
                (STORE, true) => launch!(1, 3, 64, 128, STORE),
                (GATE, true) => launch!(1, 3, 64, 128, GATE),
                (_, true) => launch!(1, 3, 64, 128, ADD),
                (STORE, _) => launch!(4, 2, 64, 128, STORE),
                (GATE, _) => launch!(4, 2, 64, 128, GATE),
                _ => launch!(2, 3, 32, 64, ADD),
            })
        })
    }

    pub fn split(&self, rows: usize, x: *const f32, n: usize, to: Digits) -> Res<()> {
        let (s, blocks, count) = (self.now(), grid(rows, BLOCK), to.count as u32);
        if to.count == 1 {
            let (g, scales) = (&self.rounded, to.tops as *mut u8);
            return self.timed("split", 5 * rows * n, || unsafe {
                Ok(g.round(s, blocks, x, n as u32, to.codes, scales, to.rest as u32)?)
            });
        }
        self.timed("split", 6 * rows * n, || unsafe {
            Ok(self
                .fast
                .split(s, blocks, x, n as u32, to.codes, to.tops, count)?)
        })
    }

    fn gemm_whole(&self, tokens: usize, p: DigitBatch) -> Res<()> {
        let w = p.weights;
        let input = Digits { rest: 0, ..p.input };
        let p = DigitBatch { input, ..p };
        let bytes = 2 * w.cols;
        let tile = Tile {
            codes: ptr(&w.plain.codes) as *const u8,
            scales: null(),
            x: p.input.whole as *const u8,
            x_scales: null(),
            bytes,
            x_bytes: bytes,
            stride: 2 * p.stride,
        };
        let work = Work {
            bytes: w.plain.bytes(),
            products: w.rows * w.cols * tokens,
        };
        self.measured(p.name, work, || match p.finish {
            STORE => self.stream::<{ rounded::WHOLE }, 4, 6, 1, { STORE }>(p, tokens, tile),
            ADD => self.stream::<{ rounded::WHOLE }, 4, 6, 1, { ADD }>(p, tokens, tile),
            LEAN => self.stream::<{ rounded::WHOLE }, 4, 6, 1, { LEAN }>(p, tokens, tile),
            _ => unknown_finish(&p),
        })
    }

    fn gemm_rounded(&self, tokens: usize, p: DigitBatch, pair: &Pair, cols: usize) -> Res<()> {
        let w = p.weights;
        if p.input.codes.is_null() {
            return Err(format!("the input of {} was not rounded", p.name).into());
        }
        let tile = Tile {
            codes: ptr(&pair.codes) as *const u8,
            scales: ptr(&pair.scales) as *const u8,
            x: p.input.codes,
            x_scales: p.input.tops as *const u8,
            bytes: cols,
            x_bytes: w.cols,
            stride: p.stride,
        };
        let work = Work {
            bytes: pair.bytes(),
            products: w.rows * cols * tokens / if p.input.rest > 0 { 1 } else { 2 },
        };
        let is_streamable = [cols, p.stride].iter().all(|n| n.is_multiple_of(32 * 16));
        macro_rules! streamed {
            ($fours:literal, $columns:literal, $digits:literal, $($finish:ident)*) => {
                match p.finish {
                    $($finish => self
                        .stream::<{ rounded::CODES }, $fours, $columns, $digits, { $finish }>(
                            p, tokens, tile,
                        ),)*
                    _ => unknown_finish(&p),
                }
            };
        }
        self.measured(p.name, work, || match p.input.rest {
            0 if is_streamable => {
                streamed!(4, 6, 1, STORE ADD BEND LEAN LEAN_ADD)
            }
            0 => match p.finish {
                STORE => self.product::<{ STORE }>(p, tokens, tile),
                LEAN => self.product::<{ LEAN }>(p, tokens, tile),
                _ => unknown_finish(&p),
            },
            _ => streamed!(2, 3, 2, STORE ADD BEND LEAN LEAN_ADD),
        })
    }

    fn stream<
        const KIND: u32,
        const FOURS: usize,
        const COLUMNS: u32,
        const DIGITS: u32,
        const FINISH: u32,
    >(
        &self,
        p: DigitBatch,
        tokens: usize,
        t: Tile,
    ) -> Res<()> {
        let (s, g, rows) = (self.now(), &self.rounded, p.weights.rows);
        let frame = Frame::streamed(false, FOURS, COLUMNS, DIGITS);
        let name = rounded::gpu::stream_ptx_name::<KIND, FOURS, COLUMNS, DIGITS, FINISH>();
        self.widen(g.as_cuda_module(), name, self.most_shared)?;
        let (line, held) = (rounded::LINE, COLUMNS * WARP_TOKENS);
        let rest = evenly(p.input.rest, t.stride, p.name)?;
        let steps = evenly(t.bytes, line as usize, p.name)? as u32;
        let x_steps = evenly(t.x_bytes, line as usize, p.name)? as u32;
        evenly(t.stride, 32, p.name)?;
        let codes = Plane::whole(t.codes, t.bytes, rows);
        let inputs = Plane {
            stride: t.stride,
            ..Plane::whole(t.x, t.x_bytes, rest + tokens)
        };
        let scales = |of: Plane, from: *const u8| Plane {
            from,
            width: of.width / 32,
            stride: of.stride / 32,
            ..of
        };
        let (scales, x_scales) = if t.scales.is_null() {
            (codes, inputs)
        } else {
            (scales(codes, t.scales), scales(inputs, t.x_scales))
        };
        unsafe {
            Ok(g.stream::<KIND, FOURS, COLUMNS, DIGITS, FINISH>(
                s,
                frame.sweeps(
                    rows,
                    tokens,
                    ((self.sweep.get() << 20) / (DIGITS as usize * t.x_bytes)) as u32,
                )?,
                codes.described(line, TILE_ROWS)?,
                scales.described(4 * rounded::AHEAD, TILE_ROWS)?,
                inputs.described(line, held)?,
                x_scales.described(4 * rounded::AHEAD, held)?,
                rest as u32,
                p.output,
                p.bent.codes,
                p.bent.tops as *mut u8,
                p.bent.rest as u32,
                rows as u32,
                steps,
                x_steps,
                tokens as u32,
                null(),
            )?)
        }
    }

    fn product<const FINISH: u32>(&self, p: DigitBatch, tokens: usize, t: Tile) -> Res<()> {
        let (s, g, rows) = (self.now(), &self.rounded, p.weights.rows);
        let frame = Frame::rounded();
        for size in [t.bytes, t.x_bytes] {
            evenly(size, rounded::LINE as usize, p.name)?;
        }
        evenly(t.stride, 32, p.name)?;
        let name = rounded::gpu::product_ptx_name::<FINISH>();
        self.widen(g.as_cuda_module(), name, self.most_shared)?;
        unsafe {
            Ok(g.product::<FINISH>(
                s,
                frame.sweeps(rows, tokens, ((self.sweep.get() << 20) / t.x_bytes) as u32)?,
                t.codes,
                t.scales,
                t.x,
                t.x_scales,
                p.output,
                rows as u32,
                t.bytes as u32,
                t.x_bytes as u32,
                t.stride as u32,
                tokens as u32,
            )?)
        }
    }

    pub fn gemm_digits(&self, tokens: usize, p: DigitBatch) -> Res<()> {
        let (s, g, w) = (self.now(), &self.fast, p.weights);
        let (pair, cols) = match (&w.doubled, w.storage) {
            (Some(doubled), _) => (doubled, 2 * w.cols),
            (None, Storage::MxFp8) => (&w.plain, w.cols),
            _ => return Err(format!("{} has no weights for the fast product", p.name).into()),
        };
        if p.input.count == 1 && !p.input.whole.is_null() && w.storage == Storage::Bf16 {
            return self.gemm_whole(tokens, p);
        }
        if p.input.count == 1 {
            return self.gemm_rounded(tokens, p, pair, cols);
        }
        let Digits {
            codes: x,
            tops,
            count: digits,
            ..
        } = p.input;
        let work = Work {
            bytes: pair.bytes(),
            products: digits * w.rows * cols * tokens / 2,
        };
        let codes = ptr(&pair.codes) as *const u8;
        let scales = ptr(&pair.scales) as *const u8;
        let (rows, cols, x_cols) = (w.rows as u32, cols as u32, w.cols as u32);
        let (stride, count, none) = (p.stride as u32, tokens as u32, null());
        macro_rules! launch {
            ($digits:literal, $columns:literal, $stages:literal, $finish:expr) => {{
                let frame = Frame::digits(false, $digits, $columns, $stages);
                let name =
                    fast::gpu::multiply_ptx_name::<0, $digits, $columns, $stages, { $finish }>();
                self.widen(g.as_cuda_module(), name, self.most_shared)?;
                g.multiply::<{ fast::WHOLE }, $digits, $columns, $stages, { $finish }>(
                    s,
                    frame.tiles(w.rows, tokens)?,
                    codes,
                    scales,
                    x,
                    tops,
                    none,
                    p.output,
                    p.bent.codes,
                    rows,
                    cols,
                    x_cols,
                    stride,
                    count,
                    none,
                )?
            }};
        }
        macro_rules! sized {
            ($finish:expr) => {
                match (digits, tokens <= WARP_TOKENS as usize) {
                    (4, true) => launch!(4, 1, 3, $finish),
                    (4, _) => launch!(4, 2, 2, $finish),
                    _ => launch!(3, 4, 2, $finish),
                }
            };
        }
        self.measured(p.name, work, || unsafe {
            Ok(match p.finish {
                STORE => sized!(STORE),
                BEND => sized!(BEND),
                _ => sized!(ADD),
            })
        })
    }

    pub fn gemm_sheet(&self, tokens: usize, p: Few) -> Res<()> {
        let (s, g, w) = (self.now(), &self.sheets, p.weights);
        let sheet = w.sheet.as_ref().ok_or(format!("{} has no sheet", p.name))?;
        let (codes, scales) = (ptr(&sheet.codes), ptr(&sheet.scales));
        let (rows, cols) = (w.rows as u32, w.cols as u32);
        let (stride, count) = (p.stride as u32, tokens as u32);
        macro_rules! launch {
            ($quads:literal, $wide:literal) => {{
                let blocks = LaunchConfig {
                    shared_mem_bytes: ($quads * 8 * STEP * 4) as u32,
                    ..grid(evenly(w.rows, SHEET_ROWS, p.name)?, BLOCK)
                };
                let name = sheets::gpu::sheet_ptx_name::<$quads, $wide>();
                self.widen(g.as_cuda_module(), name, self.most_shared)?;
                g.sheet::<$quads, $wide>(
                    s, blocks, codes, scales, p.input, p.output, rows, cols, stride, count,
                    p.finish,
                )?
            }};
        }
        self.timed(p.name, sheet.bytes(), || unsafe {
            Ok(match (tokens, w.storage) {
                (0..=8, Storage::Bf16) => launch!(1, 2),
                (9..=16, Storage::Bf16) => launch!(2, 2),
                (17..=32, Storage::Bf16) => launch!(4, 2),
                (33..=64, Storage::Bf16) => launch!(8, 2),
                (0..=8, _) => launch!(1, 1),
                (9..=16, _) => launch!(2, 1),
                (17..=32, _) => launch!(4, 1),
                (33..=64, _) => launch!(8, 1),
                _ => return Err(format!("{tokens} rows are too many for {}", p.name).into()),
            })
        })
    }

    pub fn winners(
        &self,
        tokens: usize,
        rows: usize,
        best: *const u32,
        winners: *mut u32,
    ) -> Res<()> {
        let (s, blocks, tiles) = (
            self.now(),
            grid(tokens, BLOCK),
            evenly(rows, sheets::TILE, "pick")?,
        );
        self.timed("pick", tokens * rows / 2, || unsafe {
            Ok(self
                .sheets
                .top_of_tiles(s, blocks, best, tiles as u32, winners)?)
        })
    }
}
