use super::{ATTEND_BLOCK, GROUP, HEAD, warp_sum};
use crate::format::Core;
use cuda_device::{SharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    #[launch_bounds(128)]
    pub unsafe fn place_heads(
        qkv: *mut f32,
        query_norm: *const f32,
        key_norm: *const f32,
        rope: *const f32,
        keys: *mut u16,
        values: *mut u16,
        before: u32,
        context: u32,
        heads: u32,
        kv_heads: u32,
        eps: f32,
    ) {
        static mut V: SharedArray<f32, 128> = SharedArray::UNINIT;
        static mut S: SharedArray<f32, 4> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x();
        let token = (thread::blockIdx_x() / (heads + kv_heads)) as usize;
        let head = thread::blockIdx_x() % (heads + kv_heads);
        let is_query = head < heads;
        unsafe {
            let row = qkv.add(
                token * ((heads + 2 * kv_heads) * HEAD) as usize + (head * HEAD + tid) as usize,
            );
            let v = row.read();
            let sum = warp_sum(v * v);
            if tid % 32 == 0 {
                S[(tid / 32) as usize] = sum;
            }
            thread::sync_threads();
            let scale = 1.0 / ((S[0] + S[1] + S[2] + S[3]) / HEAD as f32 + eps).sqrt();
            let norm = if is_query { query_norm } else { key_norm };
            let v = v * scale * norm.add(tid as usize).read();
            V[tid as usize] = v;
            thread::sync_threads();
            let angle = rope.add(token * HEAD as usize + (tid % 64) as usize);
            let (cos, sin) = (angle.read(), angle.add(64).read());
            let turned = if tid < 64 {
                v * cos - V[(tid + 64) as usize] * sin
            } else {
                v * cos + V[(tid - 64) as usize] * sin
            };
            if is_query {
                row.write(turned);
            } else {
                let first = ((head - heads) * context) as usize;
                let key = before as usize + token;
                let value = row.add((kv_heads * HEAD) as usize).read();
                keys.add((first + key) * HEAD as usize + tid as usize)
                    .write((turned as f16).to_bits());
                values
                    .add((first + key / 2 * 2) * HEAD as usize + tid as usize * 2 + key % 2)
                    .write((value as f16).to_bits());
            }
        }
    }

    #[inline(always)]
    fn pair<K: Core>(a: f32, b: f32) -> u32 {
        K::round(a) as u32 | (K::round(b) as u32) << 16
    }

    #[inline(always)]
    fn group_sum(v: f32) -> f32 {
        let v = v + warp::shuffle_xor_f32(v, 1);
        v + warp::shuffle_xor_f32(v, 2)
    }

    #[inline(always)]
    fn group_max(v: f32) -> f32 {
        let v = v.max(warp::shuffle_xor_f32(v, 1));
        v.max(warp::shuffle_xor_f32(v, 2))
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(128)]
    pub unsafe fn attend<C: Core, K: Core, const CAUSAL: bool>(
        queries: *const f32,
        keys: *const u32,
        values: *const u32,
        out: *mut f32,
        high: *mut u16,
        low: *mut u16,
        weights: *mut f32,
        tokens: u32,
        before: u32,
        context: u32,
        heads: u32,
        kv_heads: u32,
        parts: u32,
        query_stride: u32,
        scale: f32,
    ) {
        let lane = warp::lane_id();
        let (group, part) = (lane / 4, lane % 4);
        let unit = thread::blockIdx_y() * (ATTEND_BLOCK / 32) + thread::threadIdx_x() / 32;
        let shared = heads / kv_heads;
        let single = tokens == 1;
        let units = if single {
            parts
        } else {
            tokens.div_ceil(GROUP)
        };
        if unit >= units {
            return;
        }
        let row = [group, group + 8];
        let (first_token, first_head) = if single {
            (0, thread::blockIdx_x() * shared)
        } else {
            (unit * GROUP, thread::blockIdx_x())
        };
        let limit = if !CAUSAL {
            tokens
        } else {
            before
                + if single {
                    1
                } else {
                    (first_token + GROUP).min(tokens)
                }
        };
        let span = limit.div_ceil(parts).next_multiple_of(GROUP);
        let start = if single { unit * span } else { 0 };
        let end = (start + span).min(limit);
        unsafe {
            let row_step = if single { HEAD } else { query_stride };
            let query = queries
                .add(first_token as usize * query_stride as usize)
                .add((first_head * HEAD + group * row_step + part * 2) as usize);
            let cache = (first_head / shared * context * HEAD / 2) as usize;
            let keys = keys.add(cache + (group * HEAD / 2 + part) as usize);
            let values = values.add(cache + (part * HEAD + group) as usize);

            let mut queries = [[0u32; 4]; 8];
            #[unroll]
            for k in 0..8usize {
                #[unroll]
                for i in 0..4usize {
                    let p = query.add(k * 16 + i / 2 * 8 + i % 2 * 8 * row_step as usize);
                    queries[k][i] = pair::<K>(p.read(), p.add(1).read());
                }
            }
            let mut top = [f32::MIN; 2];
            let mut sum = [0.0f32; 2];
            let mut mixed = [[0.0f32; 4]; 16];
            let mut key = start;
            while key < end {
                let mut key_part = [[[0u32; 2]; 2]; 8];
                let mut value_part = [[0u32; 2]; 16];
                #[unroll]
                for k in 0..8usize {
                    #[unroll]
                    for g in 0..2usize {
                        let p = keys.add((key as usize + g * 8) * 64 + k * 8);
                        key_part[k][g] = [p.read(), p.add(4).read()];
                    }
                }
                #[unroll]
                for n in 0..16usize {
                    let p = values.add(key as usize * 64 + n * 8);
                    value_part[n] = [p.read(), p.add(4 * HEAD as usize).read()];
                }
                let mut score = [[0.0f32; 4]; 2];
                #[unroll]
                for k in 0..8usize {
                    #[unroll]
                    for g in 0..2usize {
                        score[g] = K::mma(score[g], queries[k], key_part[k][g]);
                    }
                }
                let before_top = top;
                #[unroll]
                for g in 0..2usize {
                    #[unroll]
                    for i in 0..4usize {
                        let column = key + g as u32 * 8 + part * 2 + i as u32 % 2;
                        let seen = if CAUSAL {
                            column <= before + if single { 0 } else { first_token + row[i / 2] }
                        } else {
                            column < tokens
                        };
                        score[g][i] = if seen { score[g][i] * scale } else { f32::MIN };
                        top[i / 2] = top[i / 2].max(score[g][i]);
                    }
                }
                let mut decay = [1.0f32; 2];
                #[unroll]
                for r in 0..2usize {
                    top[r] = group_max(top[r]);
                    decay[r] = (before_top[r] - top[r]).exp();
                    sum[r] *= decay[r];
                }
                if warp::any(decay[0] != 1.0 || decay[1] != 1.0) {
                    #[unroll]
                    for n in 0..16usize {
                        #[unroll]
                        for i in 0..4usize {
                            mixed[n][i] *= decay[i / 2];
                        }
                    }
                }
                let mut shares = [0u32; 4];
                #[unroll]
                for i in 0..4usize {
                    let (g, r) = (i / 2, i % 2);
                    let (a, b) = (score[g][r * 2], score[g][r * 2 + 1]);
                    let a = if a == f32::MIN {
                        0.0
                    } else {
                        (a - top[r]).exp()
                    };
                    let b = if b == f32::MIN {
                        0.0
                    } else {
                        (b - top[r]).exp()
                    };
                    sum[r] += a + b;
                    shares[i] = pair::<K>(a, b);
                }
                #[unroll]
                for n in 0..16usize {
                    mixed[n] = K::mma(mixed[n], shares, value_part[n]);
                }
                key += GROUP;
            }
            #[unroll]
            for r in 0..2usize {
                let total = group_sum(sum[r]);
                let used = if single {
                    row[r] < shared
                } else {
                    first_token + row[r] < tokens
                };
                if used {
                    let slot = if single {
                        unit * heads + first_head + row[r]
                    } else {
                        (first_token + row[r]) * heads + first_head
                    } as usize;
                    let scale = if total > 0.0 { 1.0 / total } else { 0.0 };
                    let at = slot * HEAD as usize + (part * 2) as usize;
                    #[unroll]
                    for n in 0..16usize {
                        #[unroll]
                        for i in 0..2usize {
                            let v = mixed[n][r * 2 + i] * scale;
                            if single {
                                out.add(at + n * 8 + i).write(v);
                            } else {
                                let (a, b) = C::split(v);
                                high.add(at + n * 8 + i).write(a);
                                low.add(at + n * 8 + i).write(b);
                            }
                        }
                    }
                    if parts > 1 && part == 0 {
                        weights.add(slot).write(if total > 0.0 {
                            top[r] + total.ln()
                        } else {
                            f32::MIN
                        });
                    }
                }
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(128)]
    pub unsafe fn merge_parts(
        pieces: *const f32,
        weights: *const f32,
        out: *mut f32,
        heads: u32,
        parts: u32,
    ) {
        let head = thread::blockIdx_x();
        let at = (head * HEAD + thread::threadIdx_x()) as usize;
        unsafe {
            let mut top = f32::MIN;
            let mut i = 0;
            while i < parts {
                top = top.max(weights.add((i * heads + head) as usize).read());
                i += 1;
            }
            let (mut sum, mut total) = (0.0f32, 0.0f32);
            let mut i = 0;
            while i < parts {
                let share = (weights.add((i * heads + head) as usize).read() - top).exp();
                sum += share * pieces.add((i * heads * HEAD) as usize + at).read();
                total += share;
                i += 1;
            }
            out.add(at).write(sum / total);
        }
    }
}
