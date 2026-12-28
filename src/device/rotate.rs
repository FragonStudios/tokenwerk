use super::{Batch, Device, Res, Single, Weights, grid, ptr};
use crate::kernels::{
    BLOCK, NORM, PLAIN,
    rotate::{WIDTH, gpu},
};
use cuda_core::DeviceBuffer;
use std::ptr::null;

pub(super) struct Workspace {
    module: gpu::LoadedModule,
    temp: DeviceBuffer<f32>,
}

impl Device {
    pub fn attach_signs(&self, weights: &mut Weights, signs: &[i8], capacity: usize) -> Res<()> {
        if signs.len() != weights.cols
            || capacity < weights.cols
            || self
                .rotations
                .get()
                .is_some_and(|w| capacity > w.temp.len())
            || signs.is_empty()
            || !signs.len().is_multiple_of(WIDTH)
            || !signs.iter().all(|v| matches!(v, -1 | 1))
        {
            return Err("invalid block rotation".into());
        }
        if self.rotations.get().is_none() {
            let state = Workspace {
                module: gpu::load(&self.context)?,
                temp: self.zeroed(capacity)?,
            };
            self.rotations.get_or_init(|| state);
        }
        let signs = self.vector(&signs.iter().map(|&v| v as f32).collect::<Vec<_>>())?;
        self.count_weights(4 * signs.len());
        weights.signs = Some(signs);
        Ok(())
    }

    fn workspace(&self, tokens: usize, cols: usize) -> Res<&Workspace> {
        let w = self.rotations.get().ok_or("missing rotation workspace")?;
        if tokens == 0
            || tokens > w.temp.len() / cols
            || tokens > 65535
            || cols > u32::MAX as usize / 2
        {
            return Err("rotation exceeds workspace".into());
        }
        Ok(w)
    }

    pub(super) fn rotate_vector<'a>(&self, mut p: Single<'a>, tokens: usize) -> Res<Single<'a>> {
        let Some(signs) = &p.weights.signs else {
            return Ok(p);
        };
        let cols = signs.len();
        let w = self.workspace(tokens, cols)?;
        if p.input.is_null() || (p.mode == NORM && p.norm.is_none_or(|n| n.len() < cols)) {
            return Err("invalid input for rotation".into());
        }
        let norm = p.norm.map_or(null(), |n| ptr(n) as *const f32);
        unsafe {
            w.module.hadamard::<false, false>(
                self.now(),
                grid(tokens * cols / WIDTH, BLOCK),
                p.input,
                null(),
                null(),
                ptr(&w.temp),
                ptr(signs),
                norm,
                cols as u32,
                0,
                tokens as u32,
                p.mode,
                self.eps,
            )?;
        }
        p.input = ptr(&w.temp);
        p.mode = PLAIN;
        p.norm = None;
        Ok(p)
    }

    pub(super) fn rotate_batch<'a>(&self, mut p: Batch<'a>, tokens: usize) -> Res<Batch<'a>> {
        let Some(signs) = &p.weights.signs else {
            return Ok(p);
        };
        let cols = signs.len();
        let stride = tokens
            .checked_next_multiple_of(4 * crate::kernels::WARP_TOKENS as usize)
            .ok_or("invalid rotation batch")?;
        let w = self.workspace(stride, cols)?;
        if p.input.0.is_null()
            || p.input.1.is_null()
            || p.stride < cols
            || p.stride > u32::MAX as usize
        {
            return Err("invalid split input for rotation".into());
        }
        unsafe {
            w.module.hadamard::<true, false>(
                self.now(),
                grid(tokens * cols / WIDTH, BLOCK),
                null(),
                p.input.0,
                p.input.1,
                ptr(&w.temp),
                ptr(signs),
                null(),
                cols as u32,
                p.stride as u32,
                stride as u32,
                PLAIN,
                self.eps,
            )?;
        }
        let high = ptr(&w.temp).cast::<u16>();
        p.input = (high, high.wrapping_add(stride * cols));
        p.stride = cols;
        Ok(p)
    }

    pub(super) fn unrotate_embeddings(
        &self,
        table: &Weights,
        out: *mut f32,
        tokens: usize,
    ) -> Res<()> {
        let Some(signs) = &table.signs else {
            return Ok(());
        };
        let cols = signs.len();
        let w = self.workspace(tokens, cols)?;
        unsafe {
            w.module.hadamard::<false, true>(
                self.now(),
                grid(tokens * cols / WIDTH, BLOCK),
                out,
                null(),
                null(),
                out,
                ptr(signs),
                null(),
                cols as u32,
                0,
                tokens as u32,
                PLAIN,
                self.eps,
            )?;
        }
        Ok(())
    }
}
