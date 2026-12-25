use super::{Four, FourWords, ROUND, both, eight, four, repeat, warp_best, warp_sum};
use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::wmma::mma_m16n8k16_f32_bf16;
use cuda_device::{DynamicSharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

pub const COLS: usize = 3072;
pub const TILE: usize = 16;
pub const BURST: usize = 4;
pub const BURSTS: usize = COLS / TILE / BURST;
pub const GROUP: usize = 2 * TILE;
pub const LINE: usize = 32;
pub const THREADS: u32 = 1024;
pub const LINES: usize = THREADS as usize / LINE;
pub const AT_ONCE: usize = 8;
pub const FINE: u32 = 19;
pub const MIDDLE: f32 = 1.0 + 7.5 / 16.0;
pub const FEW: u32 = 256;
pub const PARTS: usize = FEW as usize / LINE;

pub const fn shared_bytes(tokens: usize) -> usize {
    4 * tokens * (COLS + COLS / GROUP)
}

#[cuda_module]
pub mod gpu {
    use super::*;

    #[inline(always)]
    fn value_of(pair: u32) -> f32 {
        f32::from_bits(pair << 16) + f32::from_bits(pair & 0xffff_0000)
    }

    #[inline(always)]
    unsafe fn cut<const T: usize>(x: *const f32, stride: u32, tokens: u32, held: *mut u8) {
        const PLACES: usize = COLS / 4;
        let mut i = thread::threadIdx_x() as usize;
        unsafe {
            while i < PLACES * T {
                let (token, place) = (i / PLACES, i % PLACES);
                let (tile, own) = (place / 4, place % 4);
                let mut all = [[0u32; 2]; 2];
                if token < tokens as usize {
                    let from = x.add(token * stride as usize + tile * TILE + own * 2);
                    let [mut coarse, mut fine] = [[0.0f32; 4]; 2];
                    four!(k {
                        let v = from.add(k / 2 * 8 + k % 2).read();
                        coarse[k] = f32::from_bits(v.to_bits() & 0xffff_0000);
                        let rest = (v - coarse[k]).to_bits() + 0x8000;
                        fine[k] = f32::from_bits(rest & 0xffff_0000);
                    });
                    all = [
                        [both(fine[0], fine[1]), both(fine[2], fine[3])],
                        [both(coarse[0], coarse[1]), both(coarse[2], coarse[3])],
                    ];
                }
                (held as *mut FourWords)
                    .add(tile * 4 * T + token * 4 + own)
                    .write(FourWords([all[0][0], all[0][1], all[1][0], all[1][1]]));
                i += thread::blockDim_x() as usize;
            }
            thread::sync_threads();
            let i = thread::threadIdx_x() as usize;
            if i < COLS / GROUP * T {
                let (group, token) = (i / T, i % T);
                let mut sum = 0.0f32;
                eight!(k {
                    let lane = (2 * group + k / 4) * 4 * T + token * 4 + k % 4;
                    let own = (held as *const FourWords).add(lane).read().0;
                    four!(j {
                        sum += value_of(own[j]);
                    });
                });
                (held as *mut f32).add(COLS * T + i).write(sum * MIDDLE);
            }
            thread::sync_threads();
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(THREADS)]
    pub unsafe fn sketch<const T: usize>(
        codes: *const u32,
        steps: *const u32,
        base: u32,
        x: *const f32,
        stride: u32,
        near: *mut f32,
        tops: *mut u32,
        rows: u32,
        tokens: u32,
    ) {
        const ONES: u32 = 0x3f80_3f80;
        let tid = thread::threadIdx_x() as usize;
        let (lane, line) = (tid % LINE, tid / LINE);
        let (rows, tokens) = (rows as usize, tokens as usize);
        let shared = DynamicSharedArray::<u8, 16>::get_raw();
        unsafe {
            cut::<T>(x, stride, tokens as u32, shared);
            let middles = (shared as *const f32).add(COLS * T);
            let apart = thread::gridDim_x() as usize * LINES;
            let place = thread::blockIdx_x() as usize * LINES + line;
            let streams = rows / TILE;
            let (own_row, own_token) = (lane / 4, lane % 4 * 2);
            let load = |place: usize| {
                let words = (codes as *const FourWords).add(place * LINE + lane);
                (words.read().0, steps.add(place * 8 + own_row).read())
            };
            let mut stream = place;
            let mut near_part = load(stream * BURSTS);
            let mut far_part = load(stream * BURSTS + 1);
            let mut best = [f32::MIN; 2];
            let mut best_row = [0u32; 2];
            while stream < streams {
                let next = if stream + apart < streams {
                    stream + apart
                } else {
                    stream
                };
                let mut sum = [0.0f32; 4];
                let mut burst = 0;
                while burst < BURSTS {
                    let (words, sizes) = near_part;
                    near_part = far_part;
                    far_part = load(if burst + 2 < BURSTS {
                        stream * BURSTS + burst + 2
                    } else {
                        next * BURSTS + burst + 2 - BURSTS
                    });
                    let mut part = [0.0f32; 4];
                    four!(k {
                        let word = words[k];
                        let pair = |j: u32| {
                            let two = word >> (8 * j);
                            ONES | two << 3 & 0x78 | two << 15 & 0x0078_0000
                        };
                        let a = [pair(0), pair(1), pair(2), pair(3)];
                        let mut b = [0u32; 4];
                        if lane < 4 * T {
                            let at = (burst * BURST + k) * 4 * T + lane;
                            b = (shared as *const FourWords).add(at).read().0;
                        }
                        part = mma_m16n8k16_f32_bf16(part, a, [b[0], b[1]]);
                        part = mma_m16n8k16_f32_bf16(part, a, [b[2], b[3]]);
                        if k % 2 == 1 {
                            let own = |half: u32| {
                                let step = sizes >> (16 * half + 8 * (k as u32 / 2)) & 255;
                                f32::from_bits((step << FINE) + base)
                            };
                            let (low, high) = (own(0), own(1));
                            let mut middle = [0.0f32; 2];
                            let at = (2 * burst + k / 2) * T + own_token;
                            if own_token < T {
                                middle[0] = middles.add(at).read();
                            }
                            if own_token + 1 < T {
                                middle[1] = middles.add(at + 1).read();
                            }
                            sum[0] += (part[0] - middle[0]) * low;
                            sum[1] += (part[1] - middle[1]) * low;
                            sum[2] += (part[2] - middle[0]) * high;
                            sum[3] += (part[3] - middle[1]) * high;
                            part = [0.0; 4];
                        }
                    });
                    burst += 1;
                }
                let row = stream * TILE + own_row;
                four!(k {
                    let (token, row) = (own_token + k % 2, row + k / 2 * 8);
                    if token < tokens {
                        near.add(token * rows + row).write(sum[k]);
                        if sum[k] > best[k % 2] {
                            best[k % 2] = sum[k];
                            best_row[k % 2] = row as u32;
                        }
                    }
                });
                stream += apart;
            }
            repeat!(half {
                let mut far = 4u32;
                while far < LINE as u32 {
                    let from = lane as u32 ^ far;
                    let other = warp::shuffle_f32(best[half], from);
                    let row = warp::shuffle(best_row[half], from);
                    if other > best[half] {
                        best[half] = other;
                        best_row[half] = row;
                    }
                    far *= 2;
                }
                let token = own_token + half;
                if lane < 4 && token < tokens {
                    let top = tops.add((token * apart + place) * 2);
                    top.write(best[half].to_bits());
                    top.add(1).write(best_row[half]);
                }
            } 0 1);
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(32)]
    pub unsafe fn lead(
        tops: *const u32,
        count: u32,
        x: *const f32,
        stride: u32,
        leaders: *mut u32,
        sizes: *mut f32,
        chosen: *mut u32,
        many: *mut u32,
        left: *mut u32,
    ) {
        let lane = warp::lane_id();
        let token = thread::blockIdx_x() as usize;
        unsafe {
            let (mut value, mut row) = (f32::MIN, u32::MAX);
            let mut i = lane;
            while i < count {
                let top = tops.add((token * count as usize + i as usize) * 2);
                let own = f32::from_bits(top.read());
                if own > value {
                    value = own;
                    row = top.add(1).read();
                }
                i += 32;
            }
            let (_, row) = warp_best(value, row);
            let mut square = 0.0f32;
            let mut i = lane as usize;
            while i < COLS {
                let v = x.add(token * stride as usize + i).read();
                square += v * v;
                i += LINE;
            }
            let square = warp_sum(square);
            if lane == 0 {
                let row = if row == u32::MAX { 0 } else { row };
                leaders.add(token).write(row);
                sizes.add(token).write(square.sqrt());
                chosen.add(token).write(row);
                if token == 0 {
                    many.write(thread::gridDim_x());
                    left.write(0);
                }
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn sift(
        near: *const f32,
        rests: *const f32,
        exact: *const f32,
        leaders: *const u32,
        sizes: *const f32,
        chosen: *mut u32,
        many: *mut u32,
        rows: u32,
        tokens: u32,
    ) {
        const ROOM: f32 = 1.00001;
        let (rows, tokens) = (rows as usize, tokens as usize);
        let mut part = (thread::blockIdx_x() * FEW + thread::threadIdx_x()) as usize;
        let apart = (thread::gridDim_x() * FEW) as usize;
        unsafe {
            let mut least = [0.0f32; ROUND];
            let mut size = [0.0f32; ROUND];
            eight!(t {
                if t < tokens {
                    least[t] = exact.add(t * rows + leaders.add(t).read() as usize).read();
                    size[t] = sizes.add(t).read() * ROOM;
                }
            });
            let many = DeviceAtomicU32::from_ptr(many);
            while part < rows / AT_ONCE {
                let four = |p: *const f32, k: usize| {
                    (p.add(part * AT_ONCE + 4 * k) as *const Four).read().0
                };
                let rest = [four(rests, 0), four(rests, 1)];
                let mut stays = [false; AT_ONCE];
                eight!(t {
                    if t < tokens {
                        let from = near.add(t * rows);
                        let own = [four(from, 0), four(from, 1)];
                        eight!(i {
                            let most = own[i / 4][i % 4] + rest[i / 4][i % 4] * size[t];
                            stays[i] |= !(most < least[t]);
                        });
                    }
                });
                eight!(i {
                    if stays[i] {
                        let at = many.fetch_add(1, AtomicOrdering::Relaxed);
                        chosen.add(at as usize).write((part * AT_ONCE + i) as u32);
                    }
                });
                part += apart;
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(FEW)]
    pub unsafe fn settle_words(
        exact: *const f32,
        chosen: *const u32,
        many: *const u32,
        best: *mut u32,
        rows: u32,
    ) {
        let token = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        unsafe {
            let count = many.read() as usize;
            let (mut value, mut row) = (f32::MIN, u32::MAX);
            let mut i = tid;
            while i < count {
                let at = chosen.add(i).read();
                let own = exact.add(token * rows as usize + at as usize).read();
                if own > value || own == value && at < row {
                    value = own;
                    row = at;
                }
                i += FEW as usize;
            }
            let (value, row) = warp_best(value, row);
            if tid % LINE == 0 {
                let best = best.add((token * PARTS + tid / LINE) * 2);
                best.write(value.to_bits());
                best.add(1).write(row);
            }
        }
    }
}
