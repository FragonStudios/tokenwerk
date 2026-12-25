use super::sparse::{CHOSEN, ROW, WIDTH};
use super::{Four, LIFT, Two, TwoWords, fold, row_of, sum8, sunk, warp_max, warp_sum};
use cuda_device::float::{add_rn_f32, fma_rn_f32, mul_rn_f32};
use cuda_device::{SharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

pub const RATED: usize = 16;
pub const RATED_HEADS: usize = 8;
pub const RATERS: u32 = 64;
pub const MOST_HEADS: usize = RATERS as usize / 32 * RATED_HEADS;
const COPIED: usize = RATED * RATED_HEADS / MOST_HEADS;
pub const COLLECTED: usize = 2;
const HALF: usize = WIDTH / 2;
const AHEAD: usize = 8;

#[cuda_module]
pub mod gpu {
    use super::*;

    #[inline(always)]
    fn dot_in_order(a: [f32; 4], b: [f32; 4]) -> f32 {
        let v = fma_rn_f32(a[0], b[0], mul_rn_f32(a[1], b[1]));
        fma_rn_f32(a[3], b[3], fma_rn_f32(a[2], b[2], v))
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(64)]
    pub unsafe fn rate(
        queries: *const f32,
        stride: u32,
        cache: *const u8,
        cache_scales: *const f32,
        chosen: *const u32,
        first_chosen: u32,
        scores: *mut f32,
        values: *mut u8,
        value_scales: *mut f32,
        heads: u32,
        before: u32,
        limit: u32,
        table: *const u32,
        span: u32,
    ) {
        let lane = warp::lane_id() as usize;
        let group = thread::blockIdx_z() * (RATERS / 32) + thread::threadIdx_x() / 32;
        let first_head = group as usize * RATED_HEADS;
        let token = thread::blockIdx_y() as usize;
        let (_, place, agent) = unsafe { row_of(table, token as u32, before) };
        let seen = place + 1;
        let count = seen.min(limit) as usize;
        let first = thread::blockIdx_x() as usize * RATED;
        if first >= count {
            return;
        }
        unsafe {
            let home = agent * span as usize;
            let (cache, cache_scales) = (cache.add(home * ROW), cache_scales.add(home * 4));
            let mut rows = [0usize; RATED];
            #[unroll]
            for k in 0..RATED {
                let n = first + k;
                if n < count {
                    rows[k] = if seen > limit {
                        let list = (token - first_chosen as usize) * limit as usize;
                        chosen.add(list + n).read() as usize
                    } else {
                        n
                    };
                }
            }

            let queries = queries.add(token * stride as usize + first_head * WIDTH + lane * 8);
            let mut query = [[[0.0f32; 4]; 2]; RATED_HEADS];
            #[unroll]
            for h in 0..RATED_HEADS {
                #[unroll]
                for part in 0..2usize {
                    let four = (queries.add(h * WIDTH + part * 4) as *const Four).read().0;
                    #[unroll]
                    for d in 0..4usize {
                        query[h][part][d] = four[d] * LIFT;
                    }
                }
            }
            let mut codes = [[0u32; 2]; RATED];
            let mut scales = [[0.0f32; 2]; RATED];
            #[unroll]
            for k in 0..RATED {
                let from = cache.add(rows[k] * ROW + lane * 8);
                codes[k] = (from as *const TwoWords).read().0;
                scales[k] = (cache_scales.add(rows[k] * 4) as *const Two).read().0;
            }
            let mut held = [TwoWords([0; 2]); COPIED];
            let mut held_scales = [0.0f32; COPIED];
            let own = if group == 0 { 0 } else { COPIED };
            #[unroll]
            for k in 0..COPIED {
                let row = if group == 0 {
                    rows[k]
                } else {
                    rows[COPIED + k]
                };
                let from = cache.add(row * ROW + WIDTH + lane * 8);
                held[k] = (from as *const TwoWords).read();
                held_scales[k] = cache_scales.add(row * 4 + 2 + lane % 2).read();
            }
            #[unroll]
            for k in 0..COPIED {
                let n = first + own + k;
                if n < count && first_head < MOST_HEADS {
                    let line = token * CHOSEN + n;
                    (values.add(line * WIDTH + lane * 8) as *mut TwoWords).write(held[k]);
                    if lane < 2 {
                        value_scales.add(line * 2 + lane).write(held_scales[k]);
                    }
                }
            }
            let is_upper = lane >= 16;
            #[unroll]
            for part in 0..RATED / 4 {
                let mut v = [0.0f32; 32];
                #[unroll]
                for r in 0..4usize {
                    let [near, far] = codes[part * 4 + r];
                    let (near, far) = (sunk(near), sunk(far));
                    #[unroll]
                    for h in 0..RATED_HEADS {
                        v[r * RATED_HEADS + h] = add_rn_f32(
                            dot_in_order(near, query[h][0]),
                            dot_in_order(far, query[h][1]),
                        );
                    }
                }
                #[unroll]
                for k in 0..16usize {
                    let (low, high) = (v[k], v[k + 16]);
                    let (keep, send) = if is_upper { (high, low) } else { (low, high) };
                    let other = warp::shuffle_xor_f32(send, 16);
                    let row = part * 4 + k / RATED_HEADS;
                    let [a, b] = if is_upper {
                        scales[row + 2]
                    } else {
                        scales[row]
                    };
                    let (first, last) = if is_upper {
                        (other, keep)
                    } else {
                        (keep, other)
                    };
                    v[k] = fma_rn_f32(first, a * LIFT, mul_rn_f32(last, b * LIFT));
                }
                fold!(v, lane, 8, 0 1 2 3 4 5 6 7);
                fold!(v, lane, 4, 0 1 2 3);
                fold!(v, lane, 2, 0 1);
                fold!(v, lane, 1, 0);
                let n = first + part * 4 + lane / RATED_HEADS;
                if n < count {
                    let line = token * heads as usize + first_head + lane % RATED_HEADS;
                    scores.add(line * CHOSEN + n).write(v[0] * 0.0625);
                }
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn collect(
        scores: *const f32,
        values: *const u8,
        value_scales: *const f32,
        out: *mut f32,
        heads: u32,
        before: u32,
        limit: u32,
        table: *const u32,
    ) {
        static mut P: SharedArray<f32, { COLLECTED * CHOSEN }, 16> = SharedArray::UNINIT;
        static mut S: SharedArray<f32, { COLLECTED * 8 }> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let (warp, lane) = (tid / 32, tid % 32);
        let half = thread::blockIdx_x() as usize % 2;
        let first_head = thread::blockIdx_x() as usize / 2 * COLLECTED;
        let token = thread::blockIdx_y() as usize;
        let (_, place, _) = unsafe { row_of(table, token as u32, before) };
        let count = (place + 1).min(limit) as usize;
        unsafe {
            let weights = SharedArray::as_raw_mut_ptr(&raw mut P);
            let sums = SharedArray::as_raw_mut_ptr(&raw mut S);
            let line = token * heads as usize + first_head;
            let scores = scores.add(line * CHOSEN);
            let mut own = [[0.0f32; 8]; COLLECTED];
            #[unroll]
            for h in 0..COLLECTED {
                let mut top = f32::MIN;
                #[unroll]
                for k in 0..8usize {
                    let n = tid + k * 256;
                    if n < count {
                        own[h][k] = scores.add(h * CHOSEN + n).read();
                        top = top.max(own[h][k]);
                    }
                }
                let top = warp_max(top);
                if lane == 0 {
                    sums.add(h * 8 + warp).write(top);
                }
            }
            thread::sync_threads();
            let mut tops = [f32::MIN; COLLECTED];
            #[unroll]
            for h in 0..COLLECTED {
                #[unroll]
                for w in 0..8usize {
                    tops[h] = tops[h].max(sums.add(h * 8 + w).read());
                }
            }
            thread::sync_threads();
            #[unroll]
            for h in 0..COLLECTED {
                let mut sum = 0.0f32;
                #[unroll]
                for k in 0..8usize {
                    let n = tid + k * 256;
                    if n < count {
                        let weight = (own[h][k] - tops[h]).exp();
                        weights.add(n * COLLECTED + h).write(weight);
                        sum += weight;
                    }
                }
                let sum = warp_sum(sum);
                if lane == 0 {
                    sums.add(h * 8 + warp).write(sum);
                }
            }
            thread::sync_threads();

            let values = values.add((token * CHOSEN * 2 + half) * HALF + lane * 4);
            let value_scales = value_scales.add(token * CHOSEN * 2 + half);
            let look = |n: usize| {
                let mut codes = [0u32; AHEAD];
                let mut scales = [0.0f32; AHEAD];
                #[unroll]
                for k in 0..AHEAD {
                    let at = n + 8 * k;
                    if at < count {
                        codes[k] = (values.add(at * WIDTH) as *const u32).read();
                        scales[k] = value_scales.add(at * 2).read();
                    }
                }
                (codes, scales)
            };
            let mut found = [[0.0f32; 4]; COLLECTED];
            let mut n = warp;
            let mut next = look(n);
            while n < count {
                let (codes, scales) = next;
                if n + 8 * AHEAD < count {
                    next = look(n + 8 * AHEAD);
                }
                #[unroll]
                for k in 0..AHEAD {
                    let at = n + 8 * k;
                    let read = sunk(codes[k]);
                    #[unroll]
                    for h in 0..COLLECTED {
                        let weight = if at < count {
                            weights.add(at * COLLECTED + h).read()
                        } else {
                            0.0
                        };
                        let share = weight * (scales[k] * LIFT);
                        #[unroll]
                        for i in 0..4usize {
                            found[h][i] = if k == 0 {
                                fma_rn_f32(share, read[i], found[h][i])
                            } else {
                                add_rn_f32(found[h][i], mul_rn_f32(share, read[i]))
                            };
                        }
                    }
                }
                n += 8 * AHEAD;
            }
            thread::sync_threads();
            #[unroll]
            for h in 0..COLLECTED {
                let to = weights.add((h * 8 + warp) * HALF + lane * 4) as *mut Four;
                to.write(Four(found[h]));
            }
            thread::sync_threads();
            let (h, own) = (tid / HALF, tid % HALF);
            let total = sum8(sums.add(h * 8), 1);
            let v = sum8(weights.add(h * 8 * HALF + own), HALF);
            let out = out.add((line + h) * WIDTH + half * HALF + own);
            out.write(v * LIFT / total);
        }
    }
}
