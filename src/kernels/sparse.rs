use super::{BLOCK, Four, LIFT, fold, row_of, sum8, sunk_codes, warp_max, warp_sum};
use crate::format::{code_e4m3, power_scale};
use cuda_device::{DynamicSharedArray, SharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

pub const WIDTH: usize = 256;
pub const ROW: usize = 2 * WIDTH;
pub const FINDERS: usize = 4;
pub const FINDER: usize = 128;
pub const CHOSEN: usize = 2048;
pub const TOGETHER: usize = 8;
pub const SHARES_BYTES: usize = 4 * TOGETHER * CHOSEN;

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn center(
        x: *const f32,
        weight: *const f32,
        bias: *const f32,
        out: *mut f32,
        stride: u32,
        n: u32,
        eps: f32,
    ) {
        static mut S: SharedArray<f32, 8> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x();
        let row = thread::blockIdx_x() as usize;
        unsafe {
            let x = x.add(row * stride as usize);
            let sums = SharedArray::as_raw_mut_ptr(&raw mut S);
            let mut found = [0.0f32; 2];
            #[unroll]
            for pass in 0..2usize {
                let mean = found[0];
                let mut sum = 0.0f32;
                let mut i = tid;
                while i < n {
                    let v = x.add(i as usize).read() - mean;
                    sum += if pass == 0 { v } else { v * v };
                    i += BLOCK;
                }
                let sum = warp_sum(sum);
                if tid % 32 == 0 {
                    sums.add((tid / 32) as usize).write(sum);
                }
                thread::sync_threads();
                found[pass] = sum8(sums, 1) / n as f32;
                thread::sync_threads();
            }
            let scale = 1.0 / (found[1] + eps).sqrt();
            let mut i = tid as usize;
            while i < n as usize {
                let v = (x.add(i).read() - found[0]) * scale;
                let v = v * weight.add(i).read() + bias.add(i).read();
                out.add(row * n as usize + i).write(v);
                i += BLOCK as usize;
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(32)]
    pub unsafe fn quantise(
        rows: *const f32,
        stride: u32,
        per_token: u32,
        codes: *mut u8,
        scales: *mut f32,
        table: *const u32,
        span: u32,
    ) {
        let block = thread::blockIdx_x();
        let row = if table.is_null() {
            block as usize
        } else {
            let (_, place, agent) = unsafe { row_of(table, block / per_token, 0) };
            (agent * span as usize + place as usize) * per_token as usize
                + (block % per_token) as usize
        };
        let lane = warp::lane_id() as usize;
        let from = (block / per_token * stride) as usize + (block % per_token) as usize * FINDER;
        unsafe {
            let p = rows.add(from + lane);
            let v = [
                p.read(),
                p.add(32).read(),
                p.add(64).read(),
                p.add(96).read(),
            ];
            let top = warp_max(v[0].abs().max(v[1].abs()).max(v[2].abs().max(v[3].abs())));
            let scale = power_scale(top);
            let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            #[unroll]
            for c in 0..4usize {
                codes
                    .add(row * FINDER + lane + c * 32)
                    .write(code_e4m3(v[c] * inverse).0);
            }
            if lane == 0 {
                scales.add(row).write(scale);
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn attend_together(
        queries: *const f32,
        stride: u32,
        cache: *const u8,
        cache_scales: *const f32,
        chosen: *const u32,
        first_chosen: u32,
        out: *mut f32,
        heads: u32,
        before: u32,
        limit: u32,
    ) {
        static mut Q: SharedArray<f32, 2048> = SharedArray::UNINIT;
        static mut S: SharedArray<f32, 64> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let (warp, lane) = (tid / 32, tid % 32);
        let first_head = thread::blockIdx_x() as usize * 8;
        let token = thread::blockIdx_y();
        let seen = before + token + 1;
        let count = seen.min(limit) as usize;
        unsafe {
            let query = SharedArray::as_raw_mut_ptr(&raw mut Q);
            let weights = DynamicSharedArray::<u8, 16>::get_raw() as *mut f32;
            let sums = SharedArray::as_raw_mut_ptr(&raw mut S);
            let chosen = if seen > limit {
                chosen.add((token - first_chosen) as usize * limit as usize)
            } else {
                core::ptr::null()
            };
            let row = |n: usize| {
                let at = if n >= count {
                    0
                } else if chosen.is_null() {
                    n
                } else {
                    chosen.add(n).read() as usize
                };
                at
            };
            let queries = queries.add(token as usize * stride as usize + first_head * WIDTH);
            #[unroll]
            for k in 0..8usize {
                query
                    .add(k * 256 + tid)
                    .write(queries.add(k * 256 + tid).read());
            }
            thread::sync_threads();
            let mut q = [[0.0f32; 8]; 8];
            #[unroll]
            for h in 0..8usize {
                #[unroll]
                for d in 0..8usize {
                    q[h][d] = query.add(h * 256 + lane * 8 + d).read() * LIFT;
                }
            }
            let turns = count.div_ceil(32);
            let shift = (token as usize * 13 + first_head * 3) % turns;
            let mut turn = 0;
            while turn < turns {
                let n = warp + (turn + shift) % turns * 32;
                let mut v = [0.0f32; 32];
                #[unroll]
                for r in 0..4usize {
                    let at = row(n + r * 8);
                    let key = sunk_codes(cache.add(at * ROW + lane * 8));
                    let scale = cache_scales.add(at * 4 + lane / 16).read() * LIFT;
                    #[unroll]
                    for h in 0..8usize {
                        #[unroll]
                        for d in 0..8usize {
                            v[r * 8 + h] += key[d] * q[h][d];
                        }
                        v[r * 8 + h] *= scale;
                    }
                }
                fold!(v, lane);
                let at = n + lane / 8 * 8;
                if at < count {
                    weights.add(at * 8 + lane % 8).write(v[0] * 0.0625);
                }
                turn += 1;
            }
            thread::sync_threads();
            let head = lane % 8;
            let first = lane / 8 + warp * 4;
            let mut top = f32::MIN;
            let mut n = first;
            while n < count {
                top = top.max(weights.add(n * 8 + head).read());
                n += 32;
            }
            let top = top.max(warp::shuffle_xor_f32(top, 8));
            let top = top.max(warp::shuffle_xor_f32(top, 16));
            if lane < 8 {
                sums.add(warp * 8 + head).write(top);
            }
            thread::sync_threads();
            let mut top = f32::MIN;
            #[unroll]
            for w in 0..8usize {
                top = top.max(sums.add(w * 8 + head).read());
            }
            thread::sync_threads();
            let mut sum = 0.0f32;
            let mut n = first;
            while n < count {
                let weight = (weights.add(n * 8 + head).read() - top).exp();
                weights.add(n * 8 + head).write(weight);
                sum += weight;
                n += 32;
            }
            let sum = sum + warp::shuffle_xor_f32(sum, 8);
            let sum = sum + warp::shuffle_xor_f32(sum, 16);
            if lane < 8 {
                sums.add(warp * 8 + head).write(sum);
            }
            thread::sync_threads();
            let mut found = [[0.0f32; 8]; 8];
            let mut turn = 0;
            while turn < turns {
                let n = warp + (turn + shift) % turns * 32;
                let mut read = [[0.0f32; 8]; 4];
                let mut scales = [0.0f32; 4];
                #[unroll]
                for r in 0..4usize {
                    let at = row(n + r * 8);
                    read[r] = sunk_codes(cache.add(at * ROW + WIDTH + lane * 8));
                    scales[r] = cache_scales.add(at * 4 + 2 + lane / 16).read() * LIFT;
                }
                #[unroll]
                for r in 0..4usize {
                    let n = n + r * 8;
                    if n < count {
                        let near = (weights.add(n * 8) as *const Four).read().0;
                        let far = (weights.add(n * 8 + 4) as *const Four).read().0;
                        #[unroll]
                        for h in 0..4usize {
                            let (near, far) = (near[h] * scales[r], far[h] * scales[r]);
                            #[unroll]
                            for d in 0..8usize {
                                found[h][d] += near * read[r][d];
                                found[h + 4][d] += far * read[r][d];
                            }
                        }
                    }
                }
                turn += 1;
            }
            thread::sync_threads();
            #[unroll]
            for h in 0..8usize {
                #[unroll]
                for d in 0..8usize {
                    weights
                        .add((warp * 8 + h) * 256 + lane * 8 + d)
                        .write(found[h][d]);
                }
            }
            thread::sync_threads();
            let out = out.add((token * heads) as usize * WIDTH + first_head * WIDTH);
            #[unroll]
            for h in 0..8usize {
                let (mut v, mut total) = (0.0f32, 0.0f32);
                #[unroll]
                for w in 0..8usize {
                    v += weights.add((w * 8 + h) * 256 + tid).read();
                    total += sums.add(w * 8 + h).read();
                }
                out.add(h * WIDTH + tid).write(v * LIFT / total);
            }
        }
    }
}
