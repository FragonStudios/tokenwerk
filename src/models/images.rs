use crate::device::{Device, Res, fits, ptr};
use crate::picture::Plan;
use cuda_core::DeviceBuffer;

pub fn axis<const WIDTH: usize>(
    extent: usize,
    frequency: impl Fn(usize) -> f32,
) -> Vec<[f32; WIDTH]> {
    let rates: Vec<_> = (0..WIDTH / 2).map(frequency).collect();
    let mut rows = vec![[0.0; WIDTH]; extent];
    for (index, row) in rows.iter_mut().enumerate() {
        for (pair, rate) in row.chunks_exact_mut(2).zip(&rates) {
            let (sin, cos) = (index as f32 * rate).sin_cos();
            pair.copy_from_slice(&[cos, sin]);
        }
    }
    rows
}

pub struct Encoded {
    pub start: usize,
    pub plan: Plan,
    pub rows: DeviceBuffer<f32>,
}

impl Encoded {
    pub fn insert(
        &self,
        d: &Device,
        update: &DeviceBuffer<f32>,
        width: usize,
        pos: usize,
        count: usize,
    ) -> Res<()> {
        if self.start >= pos + count || self.start + self.plan.tokens() <= pos {
            return Ok(());
        }
        fits(count * width, update.len(), "image embeddings")?;
        for (from, to, len) in self.plan.spans(self.start, pos, count) {
            fits((from + len) * width, self.rows.len(), "encoded image")?;
            d.copy(
                ptr(&self.rows).wrapping_add(from * width),
                ptr(update).wrapping_add(to * width),
                len * width,
            )?;
        }
        Ok(())
    }
}
