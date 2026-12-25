use super::experts::{ITEM, NONE, WINDOW, packed_place};
use super::{ADD, BLOCK, FourWords, ROUND, eight, four, held, hold};
use cuda_device::{DynamicSharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

pub const COLS: usize = 4096;
pub const SCALE_ROWS: u32 = 32;
pub const PAIR_STEPS: usize = 8;
pub const DENSE_BLOCK: u32 = 1024;
pub const DENSE_ROWS: usize = 64;
pub const PARTS_BLOCK: u32 = 512;
pub const PARTS_ROWS: usize = 256;

const GROUP: usize = SCALE_ROWS as usize;
const SPARE: usize = 16;
const SIGN: u32 = 0x8000_0000;
const UP: f32 = f32::from_bits((127 + 64) << 23);

pub const DENSE_WARPS: usize = DENSE_BLOCK as usize / 32;
const PARTS_WARPS: usize = PARTS_BLOCK as usize / 32;
const PARTS_SHARE: usize = COLS / PARTS_WARPS;

pub const fn share_of(tokens: usize) -> usize {
    COLS / DENSE_WARPS / (1 + (tokens > WINDOW) as usize)
}

pub const fn dense_shared_bytes(tokens: usize) -> usize {
    let listed = DENSE_WARPS * (share_of(tokens) + SPARE) * (4 * tokens + 1);
    let sums = 4 * DENSE_WARPS * DENSE_ROWS * tokens;
    if listed > sums { listed } else { sums }
}

pub const PARTS_SHARED_BYTES: usize = 4 * PARTS_WARPS * PARTS_ROWS;

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn turn(codes: *const u8, out: *mut u8, rows: u32, cols: u32) {
        let n = thread::blockIdx_x() * BLOCK + thread::threadIdx_x();
        let (col, row) = (n / rows, n % rows);
        unsafe {
            let code = codes.add((row * cols + col) as usize).read();
            out.add(n as usize).write(code);
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn turn_packed(packed: *const u8, apart: u32, out: *mut u8, rows: u32, cols: u32) {
        let n = thread::blockIdx_x() * BLOCK + thread::threadIdx_x();
        let part = thread::blockIdx_y() as usize;
        let bytes = rows / 2;
        let (col, row) = (n / bytes, n % bytes * 2);
        unsafe {
            let packed = packed.add(part * apart as usize);
            let read = |row: u32| {
                let (place, shift) = packed_place((row * cols + col) as usize);
                packed.add(place).read() >> shift & 15
            };
            out.add(part * (cols * bytes) as usize + n as usize)
                .write(read(row) | read(row + 1) << 4);
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn turn_scales(
        scales: *const u8,
        every: u32,
        apart: u32,
        out: *mut u8,
        rows: u32,
        cols: u32,
    ) {
        let n = thread::blockIdx_x() * BLOCK + thread::threadIdx_x();
        let part = thread::blockIdx_y() as usize;
        let groups = cols / SCALE_ROWS;
        unsafe {
            let from = part * apart as usize + (n % rows * groups + n / rows) as usize;
            let to = part * (rows * groups) as usize + n as usize;
            out.add(to).write(scales.add(from * every as usize).read());
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn narrow(scales: *const u8, tops: *mut u16, steps: *mut u32, rows: u32, cols: u32) {
        let n = thread::blockIdx_x() as usize * BLOCK as usize + thread::threadIdx_x() as usize;
        let part = thread::blockIdx_y() as usize;
        let (rows, groups) = (rows as usize, cols as usize / GROUP);
        let (chunks, lane) = (groups / PAIR_STEPS, n % 32);
        let (segment, chunk) = (n / 32 / chunks, n / 32 % chunks);
        let pair = segment * 32 + lane;
        unsafe {
            let scales = scales.add(part * groups * rows + pair * 2);
            let read = |group: usize| {
                let two = (scales.add(group * rows) as *const u16).read() as u32;
                [two & 255, two >> 8]
            };
            let (mut top, mut least) = ([0u32; 2], [255u32; 2]);
            let mut group = 0;
            while group < groups {
                let two = read(group);
                top = [top[0].max(two[0]), top[1].max(two[1])];
                least = [least[0].min(two[0]), least[1].min(two[1])];
                group += 1;
            }
            let mut word = 0u32;
            #[unroll]
            for k in 0..PAIR_STEPS {
                let two = read(chunk * PAIR_STEPS + k);
                word |= (top[0] - two[0] & 3) << (k * 4) | (top[1] - two[1] & 3) << (k * 4 + 2);
            }
            steps.add(part * rows * groups / 16 + n).write(word);
            if chunk == 0 {
                let fits = top[0] - least[0] < 4 && top[1] - least[1] < 4;
                let both = if fits { top[0] | top[1] << 8 } else { 0 };
                tops.add(part * rows / 2 + pair).write(both as u16);
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(DENSE_BLOCK)]
    pub unsafe fn multiply<const T: usize>(
        codes: *const u8,
        scales: *const u8,
        tops: *const u16,
        steps: *const u32,
        x: *const f32,
        stride: u32,
        out: *mut f32,
        rows: u32,
        tokens: u32,
        finish: u32,
    ) {
        const BACK: f32 = f32::from_bits((127 + 120 - 64) << 23);
        const SIZE: u32 = 0x07f0_0000;
        let tid = thread::threadIdx_x() as usize;
        let (lane, warp_id) = (tid % 32, tid / 32);
        let segment = thread::blockIdx_x() as usize;
        let first_row = segment * DENSE_ROWS;
        let (rows, tokens) = (rows as usize, tokens as usize);
        let share = share_of(T);
        let own_col = warp_id * COLS / DENSE_WARPS;
        let room = share + SPARE;
        let shared = DynamicSharedArray::<u8, 16>::get_raw();
        unsafe {
            let values = shared.add(warp_id * room * 4 * T);
            let list = shared.add(DENSE_WARPS * room * 4 * T + warp_id * room);
            let two = tops.add(first_row / 2 + lane).read() as u32;
            let chunks = COLS / GROUP / PAIR_STEPS;
            let chunk = own_col / (GROUP * PAIR_STEPS);
            let below_top = steps.add((segment * chunks + chunk) * 32 + lane).read();
            let below = (1u32 << lane) - 1;
            let mut sum = [[0.0f32; 2]; ROUND];
            let mut first_col = own_col;
            while first_col < own_col + COLS / DENSE_WARPS {
                warp::sync_mask(u32::MAX);
                let codes = codes.add(first_col * rows + first_row + lane * 2);
                let _ = (codes as *const u16).read_volatile();
                let mut inputs = [[0.0f32; ROUND]; 4];
                four!(g {
                    let x = x.add(first_col + g * GROUP + lane);
                    eight!(t {
                        if t < T && g * GROUP < share {
                            inputs[g][t] = x.add(t.min(tokens - 1) * stride as usize).read() * UP;
                        }
                    });
                });
                let mut active = 0usize;
                four!(g {
                    let mut is_hot = false;
                    eight!(t {
                        is_hot |= inputs[g][t] != 0.0;
                    });
                    let mask = warp::ballot(is_hot);
                    if is_hot {
                        let at = active + (mask & below).count_ones() as usize;
                        hold::<T>(values, at, inputs[g]);
                        list.add(at).write((g * GROUP + lane) as u8);
                    }
                    active += mask.count_ones() as usize;
                });
                if lane < SPARE {
                    hold::<T>(values, active + lane, [0.0; ROUND]);
                    list.add(active + lane).write(0);
                }
                warp::sync_mask(u32::MAX);
                let first_group = (first_col / GROUP % PAIR_STEPS) as u32;
                let scales = scales.add(first_col / GROUP * rows + first_row + lane * 2);
                let load = |i: usize| {
                    let col = list.add(i).read() as usize;
                    (codes.add(col * rows) as *const u16).read() as u32
                };
                let mut code = [
                    load(0),
                    load(1),
                    load(2),
                    load(3),
                    load(4),
                    load(5),
                    load(6),
                    load(7),
                ];
                let mut size = [0.0f32; 2];
                let mut group = NONE;
                let mut i = 0;
                while i < active {
                    eight!(k {
                        let own = list.add(i + k).read() as u32 / SCALE_ROWS;
                        if own != group {
                            group = own;
                            let below = below_top >> ((first_group + group) * 4);
                            let mut both = two - (below & 3) - (below >> 2 & 3) * 256;
                            if two == 0 {
                                let from = scales.add(group as usize * rows) as *const u16;
                                both = from.read() as u32;
                            }
                            size = [
                                f32::from_bits(both << 23 & 0x7f80_0000) * BACK,
                                f32::from_bits(both << 15 & 0x7f80_0000) * BACK,
                            ];
                        }
                        let x = held::<T>(values, i + k);
                        let now = code[k];
                        code[k] = load(i + k + 8);
                        let low = f32::from_bits(now << 24 & SIGN | now << 20 & SIZE) * size[0];
                        let high = f32::from_bits(now << 16 & SIGN | now << 12 & SIZE) * size[1];
                        eight!(t {
                            if t < T {
                                sum[t] = [sum[t][0] + low * x[t], sum[t][1] + high * x[t]];
                            }
                        });
                    });
                    i += 8;
                }
                first_col += share;
            }
            thread::sync_threads();
            let sums = shared as *mut f32;
            eight!(t {
                if t < T {
                    let own = sums.add((warp_id * T + t) * DENSE_ROWS + lane * 2);
                    own.write(sum[t][0]);
                    own.add(1).write(sum[t][1]);
                }
            });
            thread::sync_threads();
            let (t, row) = (tid / DENSE_ROWS, tid % DENSE_ROWS);
            if t < tokens {
                let mut sum = 0.0f32;
                let mut k = 0;
                while k < DENSE_WARPS {
                    sum += sums.add(k * T * DENSE_ROWS + tid).read();
                    k += 1;
                }
                let out = out.add(t * rows + first_row + row);
                out.write(if finish == ADD { out.read() + sum } else { sum });
            }
        }
    }

    #[inline(always)]
    fn sorted([a, b, c, d]: [u32; 4]) -> [u32; 4] {
        let [a, b, c, d] = [a.min(b), a.max(b), c.min(d), c.max(d)];
        let [a, c, b, d] = [a.min(c), a.max(c), b.min(d), b.max(d)];
        [a, b.min(c), b.max(c), d]
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(PARTS_BLOCK)]
    pub unsafe fn multiply_parts<const T: usize>(
        codes: *const u8,
        scales: *const u8,
        tops: *const u16,
        steps: *const u32,
        items: *const u32,
        x: *const f32,
        out: *mut f32,
        rows: u32,
    ) {
        const SIZE: u32 = 0x01c0_0000;
        let tid = thread::threadIdx_x() as usize;
        let (lane, warp_id) = (tid % 32, tid / 32);
        let (rows, first_row) = (rows as usize, thread::blockIdx_x() as usize * PARTS_ROWS);
        let first_col = warp_id * PARTS_SHARE;
        let shared = DynamicSharedArray::<u8, 16>::get_raw();
        unsafe {
            let item = items.add(thread::blockIdx_y() as usize * ITEM);
            let part = item.read();
            if part == NONE {
                return;
            }
            let part = part as usize;
            let row = first_row + lane * 8;
            let tops = (tops.add((part * rows + row) / 2) as *const u64).read();
            let chunks = COLS / GROUP / PAIR_STEPS;
            let segment = (part * rows + row) / (2 * 32);
            let steps = steps.add((segment * chunks + warp_id) * 32 + lane % 8 * 4);
            let steps = (steps as *const FourWords).read().0;
            let codes = codes.add(((part * COLS + first_col) * rows + row) / 2);
            let _ = (codes as *const u32).read_volatile();
            let pair = sorted([
                item.add(1).read(),
                item.add(2).read(),
                item.add(3).read(),
                item.add(4).read(),
            ]);
            let at = |pair: u32, other: *const f32| {
                if pair == NONE {
                    other
                } else {
                    x.add(pair as usize * COLS + first_col)
                }
            };
            let first = at(pair[0], x);
            let second = at(pair[1], first);
            let third = at(pair[2], second);
            let from = [first, second, third, at(pair[3], third)];
            let is_single = T == 1 || pair[1] == NONE;
            macro_rules! read {
                ($n:literal, $at:expr) => {
                    [
                        from[0].add($at).read(),
                        if $n > 1 { from[1].add($at).read() } else { 0.0 },
                        if $n > 2 { from[2].add($at).read() } else { 0.0 },
                        if $n > 2 { from[3].add($at).read() } else { 0.0 },
                    ]
                };
            }
            let mut hot = 0u32;
            macro_rules! look {
                ($n:literal) => {
                    eight!(g {
                        let [a, b, c, d] = read!($n, g * GROUP + lane);
                        hot |= ((a != 0.0 || b != 0.0 || c != 0.0 || d != 0.0) as u32) << g;
                    })
                };
            }
            if is_single {
                look!(1);
            } else {
                look!(4);
            }
            let list = shared.add(warp_id * PARTS_SHARE);
            let below = (1u32 << lane) - 1;
            let mut active = 0usize;
            eight!(g {
                let is_hot = hot >> g & 1 != 0;
                let mask = warp::ballot(is_hot);
                if is_hot {
                    list.add(active + (mask & below).count_ones() as usize)
                        .write((g * GROUP + lane) as u8);
                }
                active += mask.count_ones() as usize;
            });
            if active == 0 && lane == 0 {
                list.write(0);
            }
            warp::sync_mask(u32::MAX);
            let scales = scales.add((part * COLS + first_col) / GROUP * rows + row);
            let mut size = [0.0f32; 8];
            let mut sum = [[0.0f32; 8]; WINDOW];
            macro_rules! run {
                ($n:literal) => {{
                    let load = |i: usize| {
                        let is_there = i < active;
                        let col = list.add(if is_there { i } else { 0 }).read() as usize;
                        let code = (codes.add(col * rows / 2) as *const u32).read();
                        let (x, up) = (read!($n, col), if is_there { UP } else { 0.0 });
                        (code, [x[0] * up, x[1] * up, x[2] * up, x[3] * up])
                    };
                    let mut held = [
                        load(0),
                        load(1),
                        load(2),
                        load(3),
                        load(4),
                        load(5),
                        load(6),
                        load(7),
                    ];
                    let mut group = NONE;
                    let mut i = 0;
                    while i < active {
                        eight!(k {
                            let own = list.add((i + k).min(active - 1)).read() as u32 / SCALE_ROWS;
                            if own != group {
                                group = own;
                                eight!(r {
                                    let top = (tops >> (8 * r)) as u32 & 255;
                                    let below = steps[r / 2] >> (group * 4 + r as u32 % 2 * 2) & 3;
                                    let mut own = top - below;
                                    if (tops >> (r / 2 * 16)) as u16 == 0 {
                                        own = scales.add(group as usize * rows + r).read() as u32;
                                    }
                                    size[r] = f32::from_bits((own + 126 - 64) << 23);
                                });
                            }
                            let (code, x) = held[k];
                            held[k] = load(i + k + 8);
                            eight!(r {
                                let bits = code >> (4 * r);
                                let raw = f32::from_bits(bits << 28 & SIGN | bits << 22 & SIZE);
                                let w = raw * size[r];
                                four!(t {
                                    if t < $n {
                                        sum[t][r] += w * x[t];
                                    }
                                });
                            });
                        });
                        i += 8;
                    }
                }};
            }
            if is_single {
                run!(1);
            } else if pair[2] == NONE {
                run!(2);
            } else {
                run!(4);
            }
            let sums = shared as *mut f32;
            four!(t {
                if t < T && pair[t] != NONE {
                    thread::sync_threads();
                    eight!(r {
                        sums.add(warp_id * PARTS_ROWS + lane * 8 + r).write(sum[t][r]);
                    });
                    thread::sync_threads();
                    if tid < PARTS_ROWS {
                        let mut sum = 0.0f32;
                        let mut k = 0;
                        while k < PARTS_WARPS {
                            sum += sums.add(k * PARTS_ROWS + tid).read();
                            k += 1;
                        }
                        out.add(pair[t] as usize * rows + first_row + tid).write(sum);
                    }
                }
            });
        }
    }
}
