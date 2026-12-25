use super::sparse::{ROW, WIDTH};
use super::{FINER, Four, GAP, near_codes, top4};
use crate::format::{Format, MxFp8, power_scale};
use cuda_device::async_copy::{
    cp_async_cg_16, cp_async_commit_group, cp_async_wait_all, cp_async_wait_group,
};
use cuda_device::float::ex2_approx_ftz_f32;
use cuda_device::prmt::prmt;
use cuda_device::wmma::{ldmatrix_x4, mma_m16n8k32_fp8_f32_e4m3_e4m3};
use cuda_device::{DynamicSharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

pub const HEADS: usize = 16;
pub const ROWS: usize = 32;
pub const THREADS: usize = 128;
const PITCH: usize = ROW + GAP as usize;
const SHARE: usize = ROWS + GAP as usize;
const STAGE: usize = ROWS * (PITCH + 16);
const TOPS: usize = 4 * (HEADS + 2);

pub const fn bytes(stages: usize) -> usize {
    stages * STAGE + 4 * HEADS * SHARE + 4 * TOPS
}

#[cuda_module]
pub mod gpu {
    use super::*;

    #[inline(always)]
    fn turn(a: u32, b: u32, c: u32, d: u32) -> [u32; 4] {
        let (near, far) = (prmt(a, b, 0x5140), prmt(c, d, 0x5140));
        let (near_2, far_2) = (prmt(a, b, 0x7362), prmt(c, d, 0x7362));
        [
            prmt(near, far, 0x5410),
            prmt(near, far, 0x7632),
            prmt(near_2, far_2, 0x5410),
            prmt(near_2, far_2, 0x7632),
        ]
    }

    #[inline(always)]
    fn near_exp(v: f32) -> f32 {
        ex2_approx_ftz_f32(v * core::f32::consts::LOG2_E)
    }

    #[inline(always)]
    fn near_four<const DIGITS: usize>(v: [f32; 4]) -> [u32; 2] {
        let word = |v: [f32; 4]| {
            let (low, high) = (near_codes(v[0], v[1]), near_codes(v[2], v[3]));
            u32::from_le_bytes([low[0], low[1], high[0], high[1]])
        };
        let near = word(v);
        if DIGITS == 1 {
            return [near, 0];
        }
        let left = |i: usize| (v[i] - MxFp8::value((near >> (8 * i) & 0xff) as u64, 0)) * FINER;
        [near, word([left(0), left(1), left(2), left(3)])]
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(128)]
    pub unsafe fn attend_tiles<const STAGES: usize, const DIGITS: usize>(
        queries: *const f32,
        stride: u32,
        cache: *const u8,
        cache_scales: *const f32,
        chosen: *const u32,
        first_chosen: u32,
        out: *mut f32,
        before: u32,
        limit: u32,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let (warp, lane) = (tid / 32, tid % 32);
        let (group, part) = (lane / 4, lane % 4);
        let token = thread::blockIdx_x();
        let seen = before + token + 1;
        let count = seen.min(limit) as usize;
        let stages = DynamicSharedArray::<u8, 16>::get_raw();
        unsafe {
            let weights = stages.add(STAGES * STAGE);
            let tops = weights.add(4 * HEADS * SHARE) as *mut f32;
            let chosen = if seen > limit {
                chosen.add((token - first_chosen) as usize * limit as usize)
            } else {
                core::ptr::null()
            };
            let place_of = |line: usize| {
                if line >= count {
                    0
                } else if chosen.is_null() {
                    line
                } else {
                    chosen.add(line).read() as usize
                }
            };
            let line = tid / 4;
            let fetch = |tile: usize, place: usize| {
                let stage = stages.add(tile % STAGES * STAGE);
                let source = cache.add(place * ROW + tid % 4 * 16);
                let target = stage.add(line * PITCH + tid % 4 * 16);
                #[unroll]
                for k in 0..8usize {
                    let to = target.add(k * 64) as *mut u32;
                    cp_async_cg_16(to, source.add(k * 64) as *const u32);
                }
                if tid % 4 == 0 {
                    let source = cache_scales.add(place * 4) as *const u32;
                    let to = stage.add(ROWS * PITCH + line * 16) as *mut u32;
                    cp_async_cg_16(to, source);
                }
                cp_async_commit_group();
            };
            let tiles = count.div_ceil(ROWS);
            let mut place = place_of(line);
            let mut tile = 0;
            while tile < STAGES - 1 && tile < tiles {
                fetch(tile, place);
                tile += 1;
                place = place_of(tile * ROWS + line);
            }
            let queries = queries.add(token as usize * stride as usize + group * WIDTH + part * 4);
            let mut query = [[[0.0f32; 4]; 4]; 8];
            let mut size = [0.0f32; 2];
            #[unroll]
            for step in 0..8usize {
                #[unroll]
                for k in 0..4usize {
                    let at = k % 2 * 8 * WIDTH + step * 32 + k / 2 * 16;
                    query[step][k] = (queries.add(at) as *const Four).read().0;
                    #[unroll]
                    for i in 0..4usize {
                        size[k % 2] = size[k % 2].max(query[step][k][i].abs());
                    }
                }
            }
            let mut a = [[[0u32; 4]; 8]; 2];
            #[unroll]
            for h in 0..2usize {
                let top = size[h].max(warp::shuffle_xor_f32(size[h], 1));
                let top = top.max(warp::shuffle_xor_f32(top, 2));
                size[h] = power_scale(top);
                let inverse = if size[h] == 0.0 { 0.0 } else { 1.0 / size[h] };
                #[unroll]
                for step in 0..8usize {
                    #[unroll]
                    for k in 0..2usize {
                        let v = query[step][k * 2 + h];
                        let [near, rest] = near_four::<DIGITS>([
                            v[0] * inverse,
                            v[1] * inverse,
                            v[2] * inverse,
                            v[3] * inverse,
                        ]);
                        a[0][step][k * 2 + h] = near;
                        a[1][step][k * 2 + h] = rest;
                    }
                }
            }
            let mut found = [[[0.0f32; 4]; 4]; 2];
            let mut best = [f32::NEG_INFINITY; 2];
            let mut sums = [0.0f32; 2];
            let mut tile = 0;
            while tile < tiles {
                if tile + STAGES - 1 < tiles {
                    thread::sync_threads();
                    fetch(tile + STAGES - 1, place);
                    place = place_of((tile + STAGES) * ROWS + line);
                    if STAGES == 2 {
                        cp_async_wait_group(1);
                    } else {
                        cp_async_wait_group(2);
                    }
                } else {
                    cp_async_wait_all();
                }
                thread::sync_threads();
                let stage = stages.add(tile % STAGES * STAGE);
                let scales = stage.add(ROWS * PITCH) as *const Four;
                let mut c = [[[0.0f32; 4]; 2]; 2];
                let line = stage.add((warp * 8 + lane % 8) * PITCH + lane / 8 * 16);
                #[unroll]
                for quarter in 0..4usize {
                    let b = ldmatrix_x4(line.add(quarter * 64) as *const u32);
                    #[unroll]
                    for q in 0..2usize {
                        let b = [b[2 * q], b[2 * q + 1]];
                        #[unroll]
                        for digit in 0..DIGITS {
                            let (sum, a) = (c[digit][quarter / 2], a[digit][quarter * 2 + q]);
                            c[digit][quarter / 2] = mma_m16n8k32_fp8_f32_e4m3_e4m3(sum, a, b);
                        }
                    }
                }
                let mut logits = [[0.0f32; 2]; 2];
                let mut paces = [[0.0f32; 4]; 2];
                let mut now = [f32::NEG_INFINITY; 2];
                let mut most = [0.0f32; 2];
                #[unroll]
                for e in 0..2usize {
                    let line = warp * 8 + part * 2 + e;
                    paces[e] = scales.add(line).read().0;
                    let is_real = tile * ROWS + line < count;
                    #[unroll]
                    for h in 0..2usize {
                        let at = h * 2 + e;
                        let near = c[0][0][at] + c[1][0][at] * (1.0 / FINER);
                        let far = c[0][1][at] + c[1][1][at] * (1.0 / FINER);
                        let v = (near * paces[e][0] + far * paces[e][1]) * size[h] * 0.0625;
                        logits[h][e] = if is_real { v } else { f32::NEG_INFINITY };
                        now[h] = now[h].max(logits[h][e]);
                        most[h] = most[h].max(paces[e][2 + h]);
                    }
                }
                #[unroll]
                for h in 0..2usize {
                    let top = now[h].max(warp::shuffle_xor_f32(now[h], 1));
                    now[h] = top.max(warp::shuffle_xor_f32(top, 2));
                    let top = most[h].max(warp::shuffle_xor_f32(most[h], 1));
                    most[h] = top.max(warp::shuffle_xor_f32(top, 2));
                }
                if part == 0 {
                    let own = tops.add(warp * (HEADS + 2));
                    own.add(group).write(now[0]);
                    own.add(group + 8).write(now[1]);
                    if group < 2 {
                        own.add(HEADS + group).write(most[group]);
                    }
                }
                thread::sync_threads();
                let top_of = |i: usize| top4(tops.add(i), HEADS + 2);
                let most = [top_of(HEADS), top_of(HEADS + 1)];
                let mut fades = [0.0f32; 2];
                #[unroll]
                for h in 0..2usize {
                    let top = best[h].max(top_of(group + h * 8));
                    fades[h] = near_exp(best[h] - top);
                    best[h] = top;
                    sums[h] *= fades[h];
                    #[unroll]
                    for e in 0..2usize {
                        let weight = near_exp(logits[h][e] - top);
                        sums[h] += weight;
                        let line = part * 2 + e + warp * 8;
                        let to = weights.add((group + h * 8) * SHARE + line);
                        #[unroll]
                        for side in 0..2usize {
                            let pace = paces[e][2 + side] / most[side].max(f32::MIN_POSITIVE);
                            let v = weight * pace * 256.0;
                            let to = to.add(side * 2 * HEADS * SHARE);
                            let [code, _] = near_codes(v, 0.0);
                            to.write(code);
                            if DIGITS == 2 {
                                let rest = v - MxFp8::value(code as u64, 0);
                                let [code, _] = near_codes(rest * FINER, 0.0);
                                to.add(HEADS * SHARE).write(code);
                            }
                        }
                    }
                }
                thread::sync_threads();
                let side = warp / 2;
                let own = weights.add(side * 2 * HEADS * SHARE + group * SHARE + part * 4);
                let mut a = [[0u32; 4]; 2];
                #[unroll]
                for digit in 0..DIGITS {
                    #[unroll]
                    for k in 0..4usize {
                        let at = digit * HEADS * SHARE + k % 2 * 8 * SHARE + k / 2 * 16;
                        a[digit][k] = (own.add(at) as *const u32).read();
                    }
                }
                let lift = most[side] * (1.0 / 256.0);
                #[unroll]
                for s in 0..2usize {
                    let column = WIDTH + warp * 64 + s * 32 + group * 4;
                    let mut b = [[0u32; 4]; 2];
                    #[unroll]
                    for q in 0..2usize {
                        let word = |i: usize| {
                            let line = q * 16 + part * 4 + i;
                            (stage.add(line * PITCH + column) as *const u32).read()
                        };
                        b[q] = turn(word(0), word(1), word(2), word(3));
                    }
                    #[unroll]
                    for j in 0..4usize {
                        let b = [b[0][j], b[1][j]];
                        let mut c = [0.0f32; 4];
                        if DIGITS == 2 {
                            c = mma_m16n8k32_fp8_f32_e4m3_e4m3(c, a[1], b);
                            #[unroll]
                            for i in 0..4usize {
                                c[i] *= 1.0 / FINER;
                            }
                        }
                        let c = mma_m16n8k32_fp8_f32_e4m3_e4m3(c, a[0], b);
                        #[unroll]
                        for i in 0..4usize {
                            found[s][j][i] = found[s][j][i] * fades[i / 2] + c[i] * lift;
                        }
                    }
                }
                tile += 1;
            }
            thread::sync_threads();
            #[unroll]
            for h in 0..2usize {
                let sum = sums[h] + warp::shuffle_xor_f32(sums[h], 1);
                sums[h] = sum + warp::shuffle_xor_f32(sum, 2);
                if part == 0 {
                    tops.add(warp * HEADS + group + h * 8).write(sums[h]);
                }
            }
            thread::sync_threads();
            let out = out.add((token as usize * HEADS + group) * WIDTH + warp * 64);
            #[unroll]
            for h in 0..2usize {
                let sum_of = |w: usize| tops.add(w * HEADS + group + h * 8).read();
                let total = sum_of(0) + sum_of(1) + sum_of(2) + sum_of(3);
                #[unroll]
                for s in 0..2usize {
                    #[unroll]
                    for j in 0..4usize {
                        #[unroll]
                        for e in 0..2usize {
                            let at = h * 8 * WIDTH + s * 32 + (part * 2 + e) * 4 + j;
                            out.add(at).write(found[s][j][h * 2 + e] / total);
                        }
                    }
                }
            }
        }
    }
}
