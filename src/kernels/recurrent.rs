use super::delta::{against, lanes, unit};
use super::{four, sigmoid, warp_sum};
use cuda_device::{SharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

pub const MAX_VALUE: usize = 256;
pub const THREADS: u32 = 512;
const WARPS: usize = THREADS as usize / 32;

#[inline(always)]
unsafe fn columns(row: *const f32, width: usize) -> [f32; 4] {
    unsafe {
        if width == 128 {
            return lanes(row);
        }
        let mut values = [0.0; 4];
        four!(c {
            if c * 32 < width {
                values[c] = row.add(c * 32 + warp::lane_id() as usize).read();
            }
        });
        values
    }
}

#[inline(always)]
fn softplus(x: f32) -> f32 {
    if x < -16.0 {
        x.exp()
    } else {
        x.max(0.0) + (1.0 + (-x.abs()).exp()).ln()
    }
}

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    pub unsafe fn causal_silu(
        input: *const f32,
        weights: *const f32,
        history: *mut f32,
        channels: u32,
        taps: u32,
        reset: u32,
    ) {
        let i = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
        if i >= channels {
            return;
        }
        let (i, stride, taps) = (i as usize, channels as usize, taps as usize);
        unsafe {
            let w = weights.add(i * taps);
            let mut last = input.add(i).read();
            let mut at = taps - 1;
            let mut sum = last * w.add(at).read();
            while at > 0 {
                at -= 1;
                let slot = history.add(at * stride + i);
                let old = if reset == 0 { slot.read() } else { 0.0 };
                slot.write(last);
                last = old;
                sum += old * w.add(at).read();
            }
            history
                .add((taps - 1) * stride + i)
                .write(sum * sigmoid(sum));
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(512)]
    pub unsafe fn gated_delta(
        mixed: *const f32,
        z: *const f32,
        a: *const f32,
        b: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        norm: *const f32,
        state: *mut f32,
        out: *mut f32,
        key_heads: u32,
        group: u32,
        key_width: u32,
        value_width: u32,
        eps: f32,
        reset: u32,
    ) {
        static mut READ: SharedArray<f32, MAX_VALUE> = SharedArray::UNINIT;
        static mut SQUARES: SharedArray<f32, WARPS> = SharedArray::UNINIT;
        let head = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let (warp, lane) = (tid / 32, tid % 32);
        let (keys, values) = (key_width as usize, value_width as usize);
        let first = head * values;
        unsafe {
            let q = mixed.add(head / group as usize * keys);
            let k = q.add(key_heads as usize * keys);
            let v = mixed.add(2 * key_heads as usize * keys + first);
            let query = unit(columns(q, keys));
            let key = unit(columns(k, keys));
            let scale = 1.0 / (keys as f32).sqrt();
            let rate = softplus(a.add(head).read() + dt_bias.add(head).read());
            let fade = (-a_log.add(head).read().exp() * rate).exp();
            let beta = sigmoid(b.add(head).read());
            let mut row = warp;
            let mut squares = 0.0f32;
            while row < values {
                let p = state.add((first + row) * keys);
                let mut memory = if reset == 0 {
                    columns(p, keys)
                } else {
                    [0.0; 4]
                };
                four!(c {
                    memory[c] *= fade;
                });
                let change = beta * (v.add(row).read() - against(memory, key));
                four!(c {
                    memory[c] += key[c] * change;
                    if c * 32 < keys {
                        p.add(c * 32 + lane).write(memory[c]);
                    }
                });
                let y = against(memory, query) * scale;
                if lane == 0 {
                    READ[row] = y;
                    squares += y * y;
                }
                row += WARPS;
            }
            if lane == 0 {
                SQUARES[warp] = squares;
            }
            thread::sync_threads();
            let sum = warp_sum(if lane < WARPS { SQUARES[lane] } else { 0.0 });
            if tid < values {
                let gain = 1.0 / (sum / values as f32 + eps).sqrt();
                let gate = z.add(first + tid).read();
                let normalized = READ[tid] * gain * norm.add(tid).read();
                out.add(first + tid)
                    .write(normalized * gate * sigmoid(gate));
            }
        }
    }
}
