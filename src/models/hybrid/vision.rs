mod ops;
mod weights;

use crate::device::{Batch, Device, Res, grid, plane, ptr};
use crate::format::Brain;
use crate::kernels::{ADD, ATTEND_BLOCK, BLOCK, GROUP, HEAD, STORE, TILE_ROWS, attention, vision};
use crate::source::Source;
use cuda_core::DeviceBuffer;
pub use weights::{EXTRA_BYTES, check};
use weights::{Linear, Loaded, Norm, PADDED};

pub const TEXT: usize = 5120;
const WIDTH: usize = 1152;
const HEADS: usize = 16;
const DIM: usize = WIDTH / HEADS;
const DEPTH: usize = 27;
const FILTERS: usize = 4304;
const CHANNELS: usize = 3;
const PIXELS: usize = CHANNELS * 2 * 16 * 16;
const MERGED: usize = 4 * WIDTH;
const SIDE: usize = 48;
const POSITION_COUNT: usize = SIDE * SIDE;
const COORDS: usize = 3 + DIM;
const MAX_PATCHES: usize = 4 * crate::picture::qwen::MAX_CELLS as usize;

pub struct Encoder {
    weights: Loaded,
    gpu: ops::gpu::LoadedModule,
    vision: vision::gpu::LoadedModule,
    attention: attention::gpu::LoadedModule,
}

pub fn check_config(model: &serde_json::Value) -> Result<(), String> {
    let vision = &model["vision_config"];
    for (key, expected) in [
        ("depth", DEPTH),
        ("hidden_size", WIDTH),
        ("num_heads", HEADS),
        ("intermediate_size", FILTERS),
        ("out_hidden_size", TEXT),
        ("num_position_embeddings", POSITION_COUNT),
        ("in_channels", CHANNELS),
        ("patch_size", 16),
        ("temporal_patch_size", 2),
        ("spatial_merge_size", 2),
    ] {
        if vision[key] != expected {
            return Err(format!(
                "unsupported vision_config.{key}, expected {expected}"
            ));
        }
    }
    let rope = &model["text_config"]["rope_parameters"];
    if model["model_type"] != "qwen3_5"
        || vision["hidden_act"] != "gelu_pytorch_tanh"
        || !vision["deepstack_visual_indexes"]
            .as_array()
            .is_some_and(Vec::is_empty)
        || rope["mrope_interleaved"] != true
        || rope["mrope_section"] != serde_json::json!([11, 11, 10])
    {
        return Err("unsupported vision encoder or multimodal rotary configuration".into());
    }
    Ok(())
}

fn patch_count(cols: usize, rows: usize, len: usize) -> Res<usize> {
    let n = cols.checked_mul(rows).ok_or("image grid overflow")?;
    if n == 0 || n > MAX_PATCHES || cols % 2 != 0 || rows % 2 != 0 || len != n * PIXELS {
        return Err("invalid hybrid image grid".into());
    }
    Ok(n)
}

fn coordinates(cols: usize, rows: usize) -> Vec<f32> {
    let mut table = Vec::with_capacity(cols * rows * COORDS);
    let axes = crate::models::images::axis::<{ DIM / 2 }>(cols.max(rows), |i| {
        10000f64.powf(-(i as f64) / (DIM / 4) as f64) as f32
    });
    let interpolate = |p: usize, extent| {
        let at = (p * (SIDE - 1)) as f32 / (extent - 1) as f32;
        let base = (at as usize).min(SIDE - 2);
        (base, at - base as f32)
    };
    for i in 0..cols * rows {
        let cell = i / 4;
        let x = cell % (cols / 2) * 2 + i % 2;
        let y = cell / (cols / 2) * 2 + i / 2 % 2;
        let (left, dx) = interpolate(x, cols);
        let (top, dy) = interpolate(y, rows);
        table.extend([(top * SIDE + left) as f32, dx, dy]);
        table.extend_from_slice(&axes[y]);
        table.extend_from_slice(&axes[x]);
    }
    table
}

impl Encoder {
    pub fn load(d: &Device, source: &dyn Source) -> Res<Self> {
        Ok(Self {
            weights: Loaded::read(d, source)?,
            gpu: ops::gpu::load(&d.context)?,
            vision: vision::gpu::load(&d.context)?,
            attention: attention::gpu::load(&d.context)?,
        })
    }

    pub fn encode(
        &self,
        d: &Device,
        patches: &[f32],
        cols: usize,
        rows: usize,
    ) -> Res<DeviceBuffer<f32>> {
        let n = patch_count(cols, rows, patches.len())?;
        let cells = n / 4;
        let padded = n.next_multiple_of(TILE_ROWS as usize);
        let capacity = (padded * PADDED).max(cells.next_multiple_of(TILE_ROWS as usize) * MERGED);
        let cache = padded * HEADS * HEAD as usize;
        let pixels = d.vector(patches)?;
        let table = d.vector(&coordinates(cols, rows))?;
        let states = d.zeroed::<f32>(n * WIDTH)?;
        let wide = d.zeroed::<f32>(capacity)?;
        let high = d.zeroed::<u16>(capacity)?;
        let queries = d.zeroed::<f32>(cache)?;
        let keys = d.zeroed::<u16>(cache)?;
        let values = d.zeroed::<u16>(cache)?;
        let output = d.zeroed::<f32>(cells * TEXT)?;
        let x = ptr(&states);
        let hi = ptr(&high);
        let temp = ptr(&wide);
        let compact = temp.cast::<u16>();
        let s = d.now();
        let product = |count, layer: &Linear, input, output, finish| {
            d.gemm(
                count,
                Batch {
                    name: "vision",
                    weights: &layer.weight,
                    input: (input, std::ptr::null()),
                    stride: layer.weight.cols,
                    output,
                    gated: (std::ptr::null_mut(), std::ptr::null_mut()),
                    finish,
                },
            )
        };
        let norm = |bias: &DeviceBuffer<f32>, norm: &Norm| unsafe {
            self.gpu.layer_norm(
                s,
                grid(n, BLOCK),
                x,
                ptr(bias),
                ptr(&norm.weight),
                ptr(&norm.bias),
                hi,
            )
        };
        let blocks = plane(
            HEADS,
            n.div_ceil((GROUP * ATTEND_BLOCK / 32) as usize),
            ATTEND_BLOCK,
        );
        let launch = |len: usize| grid(len / BLOCK as usize, BLOCK);
        let w = &self.weights;
        unsafe {
            self.vision
                .adapter(s, launch(patches.len()), ptr(&pixels), hi, 0)?;
            product(n, &w.patch, hi, x, STORE)?;
            self.gpu
                .positions(s, grid(n, BLOCK), x, ptr(&w.positions), ptr(&table))?;
            let mut bias = &w.patch.bias;
            for block in &w.blocks {
                norm(bias, &block.norm)?;
                product(n, &block.qkv, hi, temp, STORE)?;
                self.gpu.place(
                    s,
                    plane(HEADS, n, HEAD),
                    temp,
                    ptr(&block.qkv.bias),
                    ptr(&table),
                    ptr(&queries),
                    ptr(&keys),
                    ptr(&values),
                    padded as u32,
                )?;
                self.attention.attend::<Brain, Brain, false>(
                    s,
                    blocks,
                    ptr(&queries),
                    ptr(&keys).cast(),
                    ptr(&values).cast(),
                    x,
                    hi,
                    compact,
                    x,
                    n as u32,
                    0,
                    padded as u32,
                    HEADS as u32,
                    HEADS as u32,
                    1,
                    HEADS as u32 * HEAD,
                    1.0 / (DIM as f32).sqrt(),
                )?;
                self.gpu.compact_heads(s, launch(n * WIDTH), hi, compact)?;
                product(n, &block.proj, compact, x, ADD)?;
                let feed = &block.feed;
                norm(&block.proj.bias, &feed.norm)?;
                product(n, &feed.up, hi, temp, STORE)?;
                self.gpu.activate(
                    s,
                    launch(n * PADDED),
                    temp,
                    ptr(&feed.up.bias),
                    hi,
                    PADDED as u32,
                )?;
                product(n, &feed.down, hi, x, ADD)?;
                bias = &feed.down.bias;
            }
            let merger = &w.merger;
            norm(bias, &merger.norm)?;
            product(cells, &merger.up, hi, temp, STORE)?;
            self.gpu.activate(
                s,
                launch(cells * MERGED),
                temp,
                ptr(&merger.up.bias),
                hi,
                MERGED as u32,
            )?;
            product(cells, &merger.down, hi, ptr(&output), STORE)?;
            self.gpu.output_bias(
                s,
                launch(cells * TEXT),
                ptr(&output),
                ptr(&merger.down.bias),
            )?;
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests;
