use crate::device::{Device, Res, fits, plane, ptr};
use crate::kernels::BLOCK;
use crate::kernels::recall::{COLLECTED, MOST_HEADS, RATED, RATERS, gpu};
use crate::kernels::sparse::{CHOSEN, FINDER, ROW, WIDTH};
use cuda_core::{DeviceBuffer, LaunchConfig};

pub struct Recall {
    gpu: gpu::LoadedModule,
    scores: DeviceBuffer<f32>,
    values: DeviceBuffer<u8>,
    value_scales: DeviceBuffer<f32>,
    heads: usize,
    limit: usize,
}

#[derive(Clone, Copy)]
pub struct Cache {
    pub codes: *const u8,
    pub scales: *const f32,
}

pub struct Asked {
    pub rows: usize,
    pub before: usize,
    pub seen: usize,
    pub queries: *const f32,
    pub stride: usize,
    pub cache: Cache,
    pub chosen: *const u32,
    pub first_chosen: usize,
    pub table: *const u32,
    pub span: usize,
}

impl Recall {
    pub fn new(device: &Device, rows: usize, heads: usize, limit: usize) -> Res<Self> {
        if !heads.is_multiple_of(MOST_HEADS) || !(1..=CHOSEN).contains(&limit) {
            return Err(format!("no kernel for {heads} heads and {limit} positions").into());
        }
        Ok(Self {
            gpu: gpu::load(&device.context)?,
            scores: device.zeroed(rows * heads * CHOSEN)?,
            values: device.zeroed(rows * CHOSEN * WIDTH)?,
            value_scales: device.zeroed(rows * CHOSEN * WIDTH / FINDER)?,
            heads,
            limit,
        })
    }

    pub fn attend(&self, device: &Device, asked: Asked, out: *mut f32) -> Res<()> {
        let (s, rows, heads) = (device.now(), asked.rows, self.heads);
        fits(rows * heads * CHOSEN, self.scores.len(), "rated positions")?;
        let read = asked.seen.min(self.limit);
        let (scores, values) = (ptr(&self.scores), ptr(&self.values));
        let value_scales = ptr(&self.value_scales);
        let (count, limit) = (heads as u32, self.limit as u32);
        let (before, table) = (asked.before as u32, asked.table);
        device.timed("rate", rows * read * ROW, || unsafe {
            let groups = (heads / MOST_HEADS) as u32;
            let blocks = LaunchConfig {
                grid_dim: (read.div_ceil(RATED) as u32, rows as u32, groups),
                ..plane(1, 1, RATERS)
            };
            Ok(self.gpu.rate(
                s,
                blocks,
                asked.queries,
                asked.stride as u32,
                asked.cache.codes,
                asked.cache.scales,
                asked.chosen,
                asked.first_chosen as u32,
                scores,
                values,
                value_scales,
                count,
                before,
                limit,
                table,
                asked.span as u32,
            )?)
        })?;
        device.timed("collect", rows * read * WIDTH, || unsafe {
            Ok(self.gpu.collect(
                s,
                plane(2 * heads / COLLECTED, rows, BLOCK),
                scores,
                values,
                value_scales,
                out,
                count,
                before,
                limit,
                table,
            )?)
        })
    }
}
