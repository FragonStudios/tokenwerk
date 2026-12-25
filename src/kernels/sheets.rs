use super::{ADD, BEND, BLOCK, FourWords, TOP, relu2, warp_best};
use crate::format::{Brain, Core, SCALE_GROUP};
use cuda_device::{DynamicSharedArray, SharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

pub const SHEET_ROWS: usize = 128;
pub const STEP: usize = 128;
pub const TILE: usize = 16;
const GROUPS: usize = STEP / SCALE_GROUP;
const PAIRS: usize = STEP / 2;

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn arrange<T: Copy>(codes: *const T, out: *mut T, cols: u32) {
        let n = thread::blockIdx_x() as usize * BLOCK as usize + thread::threadIdx_x() as usize;
        let (places, cols) = (TILE / size_of::<T>(), cols as usize);
        let (place, lane, square) = (n % places, n / places % 32, n / (32 * places));
        let squares = cols / (2 * places);
        let (tile, group) = (square / squares, square % squares);
        let row = tile * TILE + lane / 4 + place / 2 % 2 * 8;
        let step = group * 2 * places + place / 8 * 16;
        let col = step + place % 8 / 4 * 8 + lane % 4 * 2 + place % 2;
        unsafe { out.add(n).write(codes.add(row * cols + col).read()) };
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn arrange_scales(scales: *const u8, out: *mut u8, cols: u32) {
        let n = thread::blockIdx_x() as usize * BLOCK as usize + thread::threadIdx_x() as usize;
        let groups = cols as usize / SCALE_GROUP;
        let (place, square) = (n % TILE, n / TILE);
        let (tile, group) = (square / groups, square % groups);
        let row = tile * TILE + place / 2 + place % 2 * 8;
        unsafe { out.add(n).write(scales.add(row * groups + group).read()) };
    }

    #[inline(always)]
    fn two(codes: u32, scale: f32) -> u32 {
        let low = (f32::from_bits((codes & 0x7f) << 20) * scale).to_bits() >> 16;
        let high = (f32::from_bits((codes & 0x7f00) << 12) * scale).to_bits() & 0xffff_0000;
        low | (codes & 0x80) << 8 | high | (codes & 0x8000) << 16
    }

    #[inline(always)]
    pub fn best_of_tile(near: f32, far: f32, first: u32) -> (f32, u32) {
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
        (v, row)
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn top_of_tiles(best: *const u32, tiles: u32, winners: *mut u32) {
        static mut VALUES: SharedArray<f32, 8> = SharedArray::UNINIT;
        static mut ROWS: SharedArray<u32, 8> = SharedArray::UNINIT;
        let (tid, token) = (
            thread::threadIdx_x() as usize,
            thread::blockIdx_x() as usize,
        );
        let tiles = tiles as usize;
        unsafe {
            let values = SharedArray::as_raw_mut_ptr(&raw mut VALUES);
            let rows = SharedArray::as_raw_mut_ptr(&raw mut ROWS);
            let best = (best as *const u64).add(token * tiles);
            let (mut top, mut row) = (f32::MIN, u32::MAX);
            let mut at = tid;
            while at < tiles {
                let mut read = [0u64; 16];
                #[unroll]
                for k in 0..16usize {
                    if at + k * 256 < tiles {
                        read[k] = best.add(at + k * 256).read();
                    }
                }
                #[unroll]
                for k in 0..16usize {
                    let (v, id) = (f32::from_bits(read[k] as u32), (read[k] >> 32) as u32);
                    if at + k * 256 < tiles && (v > top || (v == top && id < row)) {
                        top = v;
                        row = id;
                    }
                }
                at += 16 * 256;
            }
            let (top, row) = warp_best(top, row);
            if tid % 32 == 0 {
                values.add(tid / 32).write(top);
                rows.add(tid / 32).write(row);
            }
            thread::sync_threads();
            if tid == 0 {
                let (mut top, mut row) = (values.read(), rows.read());
                #[unroll]
                for k in 1..8usize {
                    let (v, id) = (values.add(k).read(), rows.add(k).read());
                    if v > top || (v == top && id < row) {
                        top = v;
                        row = id;
                    }
                }
                let real = top > f32::MIN && top < f32::INFINITY;
                winners.add(token).write(if real { row } else { u32::MAX });
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn sheet<const QUADS: usize, const WIDE: usize>(
        codes: *const u8,
        scales: *const u8,
        x: *const f32,
        y: *mut f32,
        rows: u32,
        cols: u32,
        stride: u32,
        tokens: u32,
        finish: u32,
    ) {
        const FROM_E4M3: f32 = f32::from_bits((127 + 120) << 23);
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id() as usize;
        let (group, part) = (lane / 4, lane % 4);
        let tile = thread::blockIdx_x() as usize * (SHEET_ROWS / TILE) + tid / 32;
        let squares = cols as usize / SCALE_GROUP;
        let steps = cols as usize / STEP;
        let (rows, stride, tokens) = (rows as usize, stride as usize, tokens as usize);
        unsafe {
            let codes = (codes as *const FourWords).add(tile * squares * WIDE * 32 + lane);
            let scales = (scales as *const u16).add(tile * squares * 8 + group);
            let staged = DynamicSharedArray::<u8, 16>::get_raw() as *mut u32;
            let weights = |step: usize| {
                let mut words = [FourWords([0; 4]); 2 * GROUPS];
                let mut sizes = [0u16; GROUPS];
                #[unroll]
                for k in 0..2 * GROUPS {
                    if k < WIDE * GROUPS {
                        words[k] = codes.add((step * GROUPS * WIDE + k) * 32).read();
                    }
                }
                #[unroll]
                for k in 0..GROUPS {
                    if WIDE == 1 {
                        sizes[k] = scales.add((step * GROUPS + k) * 8).read();
                    }
                }
                (words, sizes)
            };
            let inputs = |step: usize| {
                let mut read = [0u64; 16];
                #[unroll]
                for k in 0..16usize {
                    let n = tid + k * BLOCK as usize;
                    if k < 2 * QUADS && n / PAIRS < tokens {
                        let from = x.add(n / PAIRS * stride + step * STEP + n % PAIRS * 2);
                        read[k] = (from as *const u64).read();
                    }
                }
                read
            };
            let (mut words_ahead, mut sizes_ahead) = weights(0);
            let mut inputs_ahead = inputs(0);
            let mut c = [[0.0f32; 4]; QUADS];
            let mut step = 0;
            while step < steps {
                let (words, sizes, read) = (words_ahead, sizes_ahead, inputs_ahead);
                if step + 1 < steps {
                    (words_ahead, sizes_ahead) = weights(step + 1);
                    inputs_ahead = inputs(step + 1);
                }
                #[unroll]
                for k in 0..16usize {
                    if k < 2 * QUADS {
                        let n = tid + k * BLOCK as usize;
                        let (token, pair) = (n / PAIRS, n % PAIRS);
                        let (a, b) = (
                            f32::from_bits(read[k] as u32),
                            f32::from_bits((read[k] >> 32) as u32),
                        );
                        let ((a, a_rest), (b, b_rest)) = (Brain::split(a), Brain::split(b));
                        let place = (pair / 8 * QUADS + token / 8) * 32 + token % 8 * 4 + pair % 4;
                        let to = staged.add(place * 4 + pair / 4 % 2);
                        to.write(a as u32 | (b as u32) << 16);
                        to.add(2).write(a_rest as u32 | (b_rest as u32) << 16);
                    }
                }
                thread::sync_threads();
                #[unroll]
                for k in 0..GROUPS {
                    let size = sizes[k] as u32;
                    let near = f32::from_bits((size & 0xff) << 23) * FROM_E4M3;
                    let far = f32::from_bits((size >> 8) << 23) * FROM_E4M3;
                    #[unroll]
                    for half in 0..2usize {
                        let a = if WIDE == 2 {
                            words[k * 2 + half].0
                        } else {
                            let (low, high) = (words[k].0[half * 2], words[k].0[half * 2 + 1]);
                            [
                                two(low & 0xffff, near),
                                two(low >> 16, far),
                                two(high & 0xffff, near),
                                two(high >> 16, far),
                            ]
                        };
                        #[unroll]
                        for j in 0..QUADS {
                            let from = staged.add((((k * 2 + half) * QUADS + j) * 32 + lane) * 4);
                            let b = (from as *const FourWords).read().0;
                            c[j] = Brain::mma(c[j], a, [b[0], b[1]]);
                            c[j] = Brain::mma(c[j], a, [b[2], b[3]]);
                        }
                    }
                }
                thread::sync_threads();
                step += 1;
            }
            if finish == TOP {
                #[unroll]
                for j in 0..QUADS {
                    #[unroll]
                    for r in 0..2usize {
                        let token = j * 8 + part * 2 + r;
                        let first = (tile * TILE + group) as u32;
                        let (v, row) = best_of_tile(c[j][r], c[j][r + 2], first);
                        if group == 0 && token < tokens {
                            let p = (y as *mut u32).add((token * (rows / TILE) + tile) * 2);
                            p.write(v.to_bits());
                            p.add(1).write(row);
                        }
                    }
                }
                return;
            }
            #[unroll]
            for j in 0..QUADS {
                #[unroll]
                for r in 0..4usize {
                    let token = j * 8 + part * 2 + r % 2;
                    if token < tokens {
                        let p = y.add(token * rows + tile * TILE + group + r / 2 * 8);
                        let v = c[j][r];
                        p.write(if finish == ADD {
                            p.read() + v
                        } else if finish == BEND {
                            relu2(v)
                        } else {
                            v
                        });
                    }
                }
            }
        }
    }
}
