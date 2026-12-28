use super::{rms_scale, sigmoid, warp_sum};
use crate::format::{Brain, Core};
use cuda_device::{SharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn prepare_gated_heads(
        qkv: *mut f32,
        query_norm: *const f32,
        key_norm: *const f32,
        rope: *const f32,
        keys: *mut u16,
        values: *mut u16,
        heads: u32,
        kv_heads: u32,
        width: u32,
        rotary: u32,
        context: u32,
        pos: u32,
        eps: f32,
    ) {
        static mut SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
        static mut NORMED: SharedArray<f32, 256> = SharedArray::UNINIT;
        let head = thread::blockIdx_x();
        let i = thread::threadIdx_x() as usize;
        let query = head < heads;
        let row = if query { 2 * head } else { heads + head };
        unsafe {
            let input = qkv.add(row as usize * width as usize);
            let scale = rms_scale(
                input,
                width,
                eps,
                SharedArray::as_raw_mut_ptr(&raw mut SUMS),
            );
            let norm = if query { query_norm } else { key_norm };
            if i < width as usize {
                NORMED[i] = input.add(i).read() * scale * norm.add(i).read();
            }
            thread::sync_threads();
            if i >= width as usize {
                return;
            }
            let mut x = NORMED[i];
            if i < rotary as usize {
                let half = rotary as usize / 2;
                let (index, other) = if i < half {
                    (i, -NORMED[i + half])
                } else {
                    (i - half, NORMED[i - half])
                };
                x = x * rope.add(index).read() + other * rope.add(index + half).read();
            }
            if query {
                input.add(i).write(x);
            } else {
                let token = (head - heads) as usize * context as usize + pos as usize;
                let index = token * width as usize + i;
                let v = input.add(kv_heads as usize * width as usize + i).read();
                keys.add(index).write(Brain::round(x));
                values.add(index).write(Brain::round(v));
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(32)]
    pub unsafe fn gated_attention(
        qkv: *const f32,
        keys: *const u16,
        values: *const u16,
        pieces: *mut f32,
        out: *mut f32,
        shared: u32,
        width: u32,
        context: u32,
        seen: u32,
        parts: u32,
        scale: f32,
    ) {
        let head = thread::blockIdx_x();
        let part = thread::blockIdx_y() as usize;
        let lane = warp::lane_id() as usize;
        let width = width as usize;
        let row = head as usize * width;
        let base = (head / shared) as usize * context as usize;
        let mut query = [0.0f32; 8];
        let mut mixed = [0.0f32; 8];
        let mut top = f32::MIN;
        let mut total = 0.0f32;
        unsafe {
            let q = qkv.add(2 * row);
            #[unroll]
            for k in 0..8usize {
                let i = lane + k * 32;
                if i < width {
                    query[k] = q.add(i).read();
                }
            }
            let mut token = part;
            while token < seen as usize {
                let at = (base + token) * width;
                let mut dot = 0.0f32;
                #[unroll]
                for k in 0..8usize {
                    let i = lane + k * 32;
                    if i < width {
                        dot += query[k] * Brain::widen(keys.add(at + i).read());
                    }
                }
                let score = warp_sum(dot) * scale;
                let next = score.max(top);
                let decay = (top - next).exp();
                let weight = (score - next).exp();
                top = next;
                total = total * decay + weight;
                #[unroll]
                for k in 0..8usize {
                    let i = lane + k * 32;
                    if i < width {
                        let value = Brain::widen(values.add(at + i).read());
                        mixed[k] = mixed[k] * decay + weight * value;
                    }
                }
                token += parts as usize;
            }
            let slot = (head as usize * parts as usize + part) * (width + 2);
            if parts > 1 && lane == 0 {
                pieces.add(slot + width).write(top);
                pieces.add(slot + width + 1).write(total);
            }
            #[unroll]
            for k in 0..8usize {
                let i = lane + k * 32;
                if i < width {
                    if parts == 1 {
                        let gate = sigmoid(q.add(width + i).read());
                        out.add(row + i).write(mixed[k] / total * gate);
                    } else {
                        pieces.add(slot + i).write(mixed[k]);
                    }
                }
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn merge_gated_attention(
        qkv: *const f32,
        pieces: *const f32,
        out: *mut f32,
        width: u32,
        parts: u32,
    ) {
        let head = thread::blockIdx_x() as usize;
        let i = thread::threadIdx_x() as usize;
        let width = width as usize;
        let parts = parts as usize;
        let mut top = f32::MIN;
        let (mut value, mut total) = (0.0f32, 0.0f32);
        unsafe {
            let base = pieces.add(head * parts * (width + 2));
            let mut part = 0;
            while part < parts {
                top = top.max(base.add(part * (width + 2) + width).read());
                part += 1;
            }
            let mut part = 0;
            while part < parts {
                let slot = base.add(part * (width + 2));
                let weight = (slot.add(width).read() - top).exp();
                value += weight * slot.add(i).read();
                total += weight * slot.add(width + 1).read();
                part += 1;
            }
            let gate = sigmoid(qkv.add((2 * head + 1) * width + i).read());
            out.add(head * width + i).write(value / total * gate);
        }
    }
}
