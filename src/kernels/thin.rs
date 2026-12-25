use super::{BLOCK, MAX_COLS, WARPS, dot, read_scales, read_words, warp_sum};
use crate::format::{Brain, Core, Format, SCALE_GROUP};
use cuda_device::{DynamicSharedArray, SharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

pub const THIN_ROWS: usize = 128;
pub const LEADERS: usize = 256;
const TILE: usize = 16;
pub const STEP: usize = 128;
const DEEP: usize = 4;
const PAIRS: usize = STEP / 2;

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn arrange_signs<F: Format>(codes: *const u64, out: *mut u8, cols: u32) {
        let n = thread::blockIdx_x() as usize * BLOCK as usize + thread::threadIdx_x() as usize;
        let cols = cols as usize;
        let (k, lane, square) = (n % 8, n / 8 % 32, n / 256);
        let (tile, step) = (square / (cols / STEP), square % (cols / STEP));
        let mut all = 0u32;
        #[unroll]
        for i in 0..8usize {
            let (word, odd) = (i / 2, i % 2);
            let row = tile * TILE + lane / 4 + word % 2 * 8;
            let col = step * STEP + k * 16 + word / 2 * 8 + lane % 4 * 2 + odd;
            let at = row * cols + col;
            let word = unsafe { codes.add(at / F::PER_WORD as usize).read() };
            all |= ((F::value(word, at as u32 % F::PER_WORD) < 0.0) as u32) << i;
        }
        unsafe { out.add(n).write(all as u8) };
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn arrange_sizes<F: Format>(
        codes: *const u64,
        scales: *const u8,
        out: *mut u16,
        cols: u32,
    ) {
        let n = thread::blockIdx_x() as usize * BLOCK as usize + thread::threadIdx_x() as usize;
        let (steps, per_word) = (cols as usize / STEP, F::PER_WORD as usize);
        let (place, square) = (n % TILE, n / TILE);
        let (tile, step) = (square / steps, square % steps);
        let row = tile * TILE + place / 2 + place % 2 * 8;
        let first = (row * steps + step) * STEP;
        unsafe {
            let mut sum = 0.0f32;
            let mut at = first;
            while at < first + STEP {
                let v = F::value(codes.add(at / per_word).read(), (at % per_word) as u32);
                sum += v.abs() * F::scale(scales, at / SCALE_GROUP);
                at += 1;
            }
            out.add(n).write(Brain::round(sum * (1.0 / STEP as f32)));
        }
    }

    #[inline(always)]
    fn two(signs: u32) -> u32 {
        0x3f80_3f80 | (signs & 1) << 15 | (signs & 2) << 30
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn sketch<const QUADS: usize>(
        codes: *const u8,
        sizes: *const u16,
        x: *const f32,
        picks: *const u32,
        best: *mut u32,
        rows: u32,
        cols: u32,
        tokens: u32,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id() as usize;
        let (group, part) = (lane / 4, lane % 4);
        let tile = thread::blockIdx_x() as usize * (THIN_ROWS / TILE) + tid / 32;
        let steps = cols as usize / STEP;
        let (rows, cols, tokens) = (rows as usize, cols as usize, tokens as usize);
        unsafe {
            let codes = (codes as *const u64).add(tile * steps * 32 + lane);
            let sizes = (sizes as *const u32).add(tile * steps * 8 + group);
            let staged = DynamicSharedArray::<u8, 16>::get_raw() as *mut u32;
            let mut from = [core::ptr::null::<f32>(); 16];
            #[unroll]
            for k in 0..16usize {
                let token = (tid + k * BLOCK as usize) / PAIRS;
                if k < 2 * QUADS && token < tokens {
                    from[k] = x.add(picks.add(token).read() as usize * cols);
                }
            }
            let weights = |step: usize| {
                let mut words = [0u64; DEEP];
                let mut size = [0u32; DEEP];
                #[unroll]
                for k in 0..DEEP {
                    words[k] = codes.add((step + k) * 32).read();
                    size[k] = sizes.add((step + k) * 8).read();
                }
                (words, size)
            };
            let inputs = |step: usize| {
                let mut read = [0u64; 16];
                #[unroll]
                for k in 0..16usize {
                    if k < 2 * QUADS && !from[k].is_null() {
                        let pair = (tid + k * BLOCK as usize) % PAIRS;
                        read[k] = (from[k].add(step * STEP + pair * 2) as *const u64).read();
                    }
                }
                read
            };
            let (mut words_ahead, mut size_ahead) = weights(0);
            let mut inputs_ahead = inputs(0);
            let mut c = [[0.0f32; 4]; QUADS];
            let mut step = 0;
            while step < steps {
                let (words, size) = (words_ahead, size_ahead);
                if step + DEEP < steps {
                    (words_ahead, size_ahead) = weights(step + DEEP);
                }
                #[unroll]
                for deep in 0..DEEP {
                    let read = inputs_ahead;
                    if step + deep + 1 < steps {
                        inputs_ahead = inputs(step + deep + 1);
                    }
                    #[unroll]
                    for k in 0..16usize {
                        if k < 2 * QUADS {
                            let n = tid + k * BLOCK as usize;
                            let (token, pair) = (n / PAIRS, n % PAIRS);
                            let a = Brain::round(f32::from_bits(read[k] as u32)) as u32;
                            let b = Brain::round(f32::from_bits((read[k] >> 32) as u32)) as u32;
                            let place =
                                (pair / 8 * QUADS + token / 8) * 32 + token % 8 * 4 + pair % 4;
                            staged.add(place * 2 + pair / 4 % 2).write(a | b << 16);
                        }
                    }
                    thread::sync_threads();
                    let mut sum = [[0.0f32; 4]; QUADS];
                    #[unroll]
                    for k in 0..8usize {
                        let signs = (words[deep] >> (8 * k)) as u32;
                        let a = [
                            two(signs),
                            two(signs >> 2),
                            two(signs >> 4),
                            two(signs >> 6),
                        ];
                        #[unroll]
                        for j in 0..QUADS {
                            let from = staged.add(((k * QUADS + j) * 32 + lane) * 2);
                            let b = (from as *const u64).read();
                            sum[j] = Brain::mma(sum[j], a, [b as u32, (b >> 32) as u32]);
                        }
                    }
                    let near = f32::from_bits(size[deep] << 16);
                    let far = f32::from_bits(size[deep] & 0xffff_0000);
                    #[unroll]
                    for j in 0..QUADS {
                        c[j][0] += sum[j][0] * near;
                        c[j][1] += sum[j][1] * near;
                        c[j][2] += sum[j][2] * far;
                        c[j][3] += sum[j][3] * far;
                    }
                    thread::sync_threads();
                }
                step += DEEP;
            }
            #[unroll]
            for j in 0..QUADS {
                #[unroll]
                for r in 0..2usize {
                    let token = j * 8 + part * 2 + r;
                    let (near, far) = (c[j][r], c[j][r + 2]);
                    let first = (tile * TILE + group) as u32;
                    let (mut v, mut row) = if far > near {
                        (far, first + 8)
                    } else {
                        (near, first)
                    };
                    let mut distance = 16;
                    while distance >= 4 {
                        let other = warp::shuffle_xor_f32(v, distance);
                        let other_row = warp::shuffle_xor(row, distance);
                        if other > v || (other == v && other_row < row) {
                            v = other;
                            row = other_row;
                        }
                        distance >>= 1;
                    }
                    if group == 0 && token < tokens {
                        let p = best.add((token * (rows / TILE) + tile) * 2);
                        p.write(v.to_bits());
                        p.add(1).write(row);
                    }
                }
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn thin_lead(best: *const u32, tiles: u32, leaders: *mut u32) {
        let (tid, token) = (
            thread::threadIdx_x() as usize,
            thread::blockIdx_x() as usize,
        );
        let tiles = tiles as usize;
        unsafe {
            let best = (best as *const u64).add(token * tiles);
            let (mut top, mut row) = (f32::MIN, tid as u32 * TILE as u32);
            let mut at = tid;
            while at < tiles {
                let mut read = [0u64; 16];
                #[unroll]
                for k in 0..16usize {
                    if at + k * LEADERS < tiles {
                        read[k] = best.add(at + k * LEADERS).read();
                    }
                }
                #[unroll]
                for k in 0..16usize {
                    let v = f32::from_bits(read[k] as u32);
                    if at + k * LEADERS < tiles && v > top {
                        top = v;
                        row = (read[k] >> 32) as u32;
                    }
                }
                at += 16 * LEADERS;
            }
            leaders.add(token * LEADERS + tid).write(row);
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn thin_check<F: Format>(
        w: *const u64,
        scales: *const u8,
        x: *const f32,
        picks: *const u32,
        leaders: *const u32,
        out: *mut f32,
        cols: u32,
    ) {
        static mut X: SharedArray<f32, MAX_COLS> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let lane = tid % 32;
        let token = thread::blockIdx_y() as usize;
        let place = token * LEADERS + (thread::blockIdx_x() * WARPS) as usize + tid / 32;
        let (cols, per_word) = (cols as usize, F::PER_WORD as usize);
        let words = cols / per_word;
        unsafe {
            let vector = SharedArray::as_raw_mut_ptr(&raw mut X);
            let first = leaders.add(place).read() as usize * cols;
            let base = w.add(first / per_word + lane);
            let from = x.add(picks.add(token).read() as usize * cols);
            let mut i = tid;
            while i < cols {
                vector.add(i).write(from.add(i).read());
                i += BLOCK as usize;
            }
            thread::sync_threads();
            let mut sum = 0.0f32;
            let mut at = 0;
            while at < words {
                let word = read_words(base.add(at), true);
                let scale = read_scales::<F>(scales, first + (at + lane) * per_word, true);
                #[unroll]
                for k in 0..4usize {
                    sum = dot::<F>(
                        word[k],
                        vector.add((at + k * 32 + lane) * per_word),
                        scale[k],
                        sum,
                    );
                }
                at += 128;
            }
            let sum = warp_sum(sum);
            if lane == 0 {
                out.add(place).write(sum);
            }
        }
    }
}
