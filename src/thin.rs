use crate::clusters::best_and_chance;
use crate::device::{Device, Res, Weights, for_format, grid, plane, ptr};
use crate::kernels::thin::{LEADERS, STEP, THIN_ROWS, gpu};
use crate::kernels::{BLOCK, WARPS};
use cuda_core::{DeviceBuffer, LaunchConfig};
use std::cell::RefCell;

pub struct Thin {
    gpu: gpu::LoadedModule,
    codes: DeviceBuffer<u8>,
    sizes: DeviceBuffer<u16>,
    best: DeviceBuffer<u32>,
    leaders: DeviceBuffer<u32>,
    exact: DeviceBuffer<f32>,
    picks: RefCell<DeviceBuffer<u32>>,
    most: usize,
}

impl Thin {
    pub fn of(device: &Device, w: &Weights, most: usize) -> Res<Self> {
        let gpu = gpu::load(&device.context)?;
        let (s, cols) = (&device.stream, w.cols as u32);
        let codes = device.zeroed::<u8>(w.rows * w.cols / 8)?;
        let sizes = device.zeroed::<u16>(w.rows * w.cols / STEP)?;
        let blocks = |len: usize| grid(len.div_ceil(BLOCK as usize), BLOCK);
        unsafe {
            let from = ptr(&w.plain.codes) as *const u64;
            let scales = ptr(&w.plain.scales) as *const u8;
            for_format!(w.storage, F => {
                gpu.arrange_signs::<F>(s, blocks(codes.len()), from, ptr(&codes), cols)?;
                gpu.arrange_sizes::<F>(s, blocks(sizes.len()), from, scales, ptr(&sizes), cols)?
            });
        }
        s.synchronize()?;
        device.count_weights(codes.len() + 2 * sizes.len());
        Ok(Self {
            gpu,
            codes,
            sizes,
            best: device.zeroed(most * w.rows / 8)?,
            leaders: device.zeroed(most * LEADERS)?,
            exact: device.zeroed(most * LEADERS)?,
            picks: RefCell::new(device.zeroed(most)?),
            most,
        })
    }

    pub fn guess(
        &self,
        device: &Device,
        w: &Weights,
        x: *const f32,
        rows: &[u32],
    ) -> Res<Vec<(u32, f32)>> {
        let (s, tokens) = (device.now(), rows.len());
        let mut picks = rows.to_vec();
        picks.resize(self.most, 0);
        self.picks.borrow_mut().copy_from_host(s, &picks)?;
        let picks = ptr(&self.picks.borrow());
        let (codes, sizes, best) = (ptr(&self.codes), ptr(&self.sizes), ptr(&self.best));
        let (leaders, exact) = (ptr(&self.leaders), ptr(&self.exact));
        let (r, c, count) = (w.rows as u32, w.cols as u32, tokens as u32);
        macro_rules! sketch {
            ($quads:literal) => {{
                let shared_mem_bytes = $quads * 8 * 128 * 2;
                let blocks = LaunchConfig {
                    shared_mem_bytes,
                    ..grid(w.rows / THIN_ROWS, BLOCK)
                };
                let name = gpu::sketch_ptx_name::<$quads>();
                device.widen(self.gpu.as_cuda_module(), name, device.most_shared)?;
                self.gpu
                    .sketch::<$quads>(s, blocks, codes, sizes, x, picks, best, r, c, count)?
            }};
        }
        device.timed(
            "sketch",
            self.codes.len() + 2 * self.sizes.len(),
            || unsafe {
                Ok(match tokens {
                    0..=8 => sketch!(1),
                    9..=16 => sketch!(2),
                    _ => sketch!(4),
                })
            },
        )?;
        device.timed("lead", tokens * w.rows / 2, || unsafe {
            Ok(self
                .gpu
                .thin_lead(s, grid(tokens, BLOCK), best, r / 16, leaders)?)
        })?;
        device.timed("check", tokens * LEADERS * w.cols, || unsafe {
            let blocks = plane(LEADERS / WARPS as usize, tokens, BLOCK);
            let codes = ptr(&w.plain.codes) as *const u64;
            let scales = ptr(&w.plain.scales) as *const u8;
            Ok(for_format!(w.storage, F => {
                self.gpu.thin_check::<F>(s, blocks, codes, scales, x, picks, leaders, exact, c)?
            }))
        })?;
        let (ids, exact) = (self.leaders.to_host_vec(s)?, self.exact.to_host_vec(s)?);
        let one = |(ids, exact): (&[u32], &[f32])| {
            let (best, chance) = best_and_chance(exact);
            (ids[best], chance)
        };
        Ok(ids
            .chunks_exact(LEADERS)
            .zip(exact.chunks_exact(LEADERS))
            .take(tokens)
            .map(one)
            .collect())
    }
}
