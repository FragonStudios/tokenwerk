use crate::format::{Brain, Core};
use crate::kernels::{BLOCK, PICK, rms_scale, warp_best, warp_sum};
use cuda_device::{SharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn normalized_rows(
        embeddings: *const f32,
        states: *const f32,
        embedding_gain: *const f32,
        state_gain: *const f32,
        full: *mut f32,
        high: *mut u16,
        low: *mut u16,
        width: u32,
        eps: f32,
    ) {
        static mut SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
        let part = thread::blockIdx_x() as usize;
        let row = if states.is_null() { part } else { part / 2 };
        let (input, gain) = if !states.is_null() && part % 2 == 1 {
            (states, state_gain)
        } else {
            (embeddings, embedding_gain)
        };
        unsafe {
            let x = input.add(row * width as usize);
            let scale = rms_scale(x, width, eps, SharedArray::as_raw_mut_ptr(&raw mut SUMS));
            let mut i = thread::threadIdx_x() as usize;
            while i < width as usize {
                let value = x.add(i).read() * scale * gain.add(i).read();
                let at = part * width as usize + i;
                if full.is_null() {
                    let (a, b) = Brain::split(value);
                    high.add(at).write(a);
                    low.add(at).write(b);
                } else {
                    full.add(at).write(value);
                }
                i += BLOCK as usize;
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(32)]
    pub unsafe fn best_probability<const FINAL: bool>(
        input: *const u32,
        width: u32,
        output: *mut u32,
    ) {
        let lane = warp::lane_id();
        let tile = thread::blockIdx_x();
        let row = thread::blockIdx_y() as usize;
        let stride = if FINAL { 3 } else { 1 };
        let end = if FINAL {
            width
        } else {
            ((tile + 1) * PICK).min(width)
        };
        let first = tile * PICK + lane;
        unsafe {
            let input = input.add(row * width as usize * stride);
            let mut best = f32::MIN;
            let mut id = u32::MAX;
            let mut i = first;
            while i < end {
                let p = input.add(i as usize * stride);
                let value = f32::from_bits(p.read());
                let token = if FINAL { p.add(1).read() } else { i };
                if value > best || (value == best && token < id) {
                    best = value;
                    id = token;
                }
                i += 32;
            }
            let (best, id) = warp_best(best, id);
            let mut sum = 0.0;
            let mut i = first;
            while i < end {
                let p = input.add(i as usize * stride);
                let value = f32::from_bits(p.read());
                let mass = if FINAL {
                    f32::from_bits(p.add(2).read())
                } else {
                    1.0
                };
                sum += (value - best).exp() * mass;
                i += 32;
            }
            let sum = warp_sum(sum);
            if lane == 0 {
                if FINAL {
                    output.add(2 * row).write(id);
                    output.add(2 * row + 1).write((1.0 / sum).to_bits());
                } else {
                    let slot = row * thread::gridDim_x() as usize + tile as usize;
                    let out = output.add(slot * 3);
                    out.write(best.to_bits());
                    out.add(1).write(id);
                    out.add(2).write(sum.to_bits());
                }
            }
        }
    }
}
