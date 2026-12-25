use super::experts::{EXPERTS, INNER, LATENT, NONE};
use super::{relu2, warp_sum};
use cuda_device::{DynamicSharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

pub const HELD_ROWS: usize = 32;
pub const HELD_THREADS: u32 = 768;
const PART: usize = 256;
const FIRST: u32 = 10;
const COUNT: u32 = 20;
const _: () = assert!(EXPERTS <= 1 << FIRST);
pub const HELD_PAIRS: usize = 1 << (COUNT - FIRST);
const UP: f32 = f32::from_bits((127 + 64) << 23);
const SIGN: u32 = 0x8000_0000;
const SIZE: u32 = 0x01c0_0000;

pub const fn held_bytes(rows: usize, pairs: usize) -> usize {
    size_of::<f32>() * (rows * LATENT + 2 * pairs)
}

macro_rules! line_sum {
    ($words:ident, $sizes:ident, $lane:ident, $input:ident) => {{
        let mut sum = 0.0f32;
        macro_rules! part {
            ($k:tt) => {{
                let (word, mut part) = ($words[$k], 0.0f32);
                macro_rules! add {
                    ($i:tt, $size:expr) => {
                        let raw = word << (28 - 4 * $i) & SIGN | $size & SIZE;
                        part += f32::from_bits(raw) * $input!($k, $i);
                    };
                }
                add!(0, word << 22);
                add!(1, word << 18);
                add!(2, word << 14);
                add!(3, word << 10);
                add!(4, word << 6);
                add!(5, word << 2);
                add!(6, word >> 2);
                add!(7, word >> 6);
                let below = ($sizes >> (2 * ($k * 8 + $lane / 4))) as u32 & 3;
                let size = ($sizes >> 56) as u32 - below + 62;
                sum += part * f32::from_bits(size << 23);
            }};
        }
        part!(0);
        part!(1);
        part!(2);
        sum
    }};
}

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    #[launch_bounds(1024)]
    pub unsafe fn expert_up(
        codes: *const u32,
        scales: *const u64,
        ids: *const u32,
        latent: *const f32,
        out: *mut f32,
        tokens: u32,
        used: u32,
    ) {
        let tid = thread::threadIdx_x();
        let (lane, warps) = (tid % 32, thread::blockDim_x() / 32);
        let own = thread::blockIdx_x() * warps + tid / 32;
        let apart = thread::gridDim_x() * warps / tokens;
        let (token, mut line) = (own % tokens, own / tokens);
        let lines = used * INNER as u32;
        let at = lane as usize;
        unsafe {
            let from = latent.add(token as usize * LATENT + at * 8);
            macro_rules! inputs {
                ($k:literal) => {{
                    let x = |i: usize| from.add($k * 256 + i).read() * UP;
                    [x(0), x(1), x(2), x(3), x(4), x(5), x(6), x(7)]
                }};
            }
            let (x0, x1, x2) = (inputs!(0), inputs!(1), inputs!(2));
            let id = if lane < used {
                ids.add((token * used + lane) as usize).read()
            } else {
                NONE
            };
            let (mut rank, mut other) = (0, 0);
            while other < used {
                rank += (warp::shuffle(id, other) < id) as u32;
                other += 1;
            }
            let find = |line: u32| {
                let mask = warp::ballot(lane < used && rank == line / INNER as u32);
                let place = mask.trailing_zeros() & 31;
                (warp::shuffle(id, place) as usize, place)
            };
            let fetch = |line: u32| {
                let line = line.min(lines - 1);
                let (expert, _) = find(line);
                let row = line as usize % INNER;
                let words = codes.add((expert * INNER + row) * (LATENT / 8) + at);
                (
                    words.read(),
                    words.add(32).read(),
                    words.add(64).read(),
                    scales.add(expert * INNER + row).read(),
                )
            };
            let mut a = fetch(line);
            let mut b = fetch(line + apart);
            macro_rules! turn {
                ($held:ident) => {
                    let (first, second, third, sizes) = $held;
                    $held = fetch(line + 2 * apart);
                    macro_rules! input {
                        (0, $i:tt) => {
                            x0[$i]
                        };
                        (1, $i:tt) => {
                            x1[$i]
                        };
                        (2, $i:tt) => {
                            x2[$i]
                        };
                    }
                    let words = [first, second, third];
                    let sum = line_sum!(words, sizes, lane, input);
                    let sum = warp_sum(sum);
                    let (_, place) = find(line.min(lines - 1));
                    if lane == 0 && line < lines {
                        let pair = (token * used + place) as usize;
                        out.add(pair * INNER + line as usize % INNER)
                            .write(relu2(sum));
                    }
                    line += apart;
                };
            }
            while line < lines {
                turn!(a);
                turn!(b);
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(1024)]
    pub unsafe fn expert_up_held(
        codes: *const u32,
        scales: *const u64,
        items: *const u32,
        pairs: *const u32,
        total: *const u32,
        latent: *const f32,
        out: *mut f32,
        tokens: u32,
        used: u32,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let (threads, lane) = (thread::blockDim_x() as usize, tid % 32);
        let warps = threads / 32;
        let mut line = thread::blockIdx_x() as usize * warps + tid / 32;
        let apart = thread::gridDim_x() as usize * warps;
        let (tokens, used) = (tokens as usize, used as usize);
        let held = DynamicSharedArray::<u8, 16>::get_raw() as *mut f32;
        unsafe {
            let list = held.add(tokens * LATENT) as *mut u32;
            let order = list.add(tokens * used);
            let mut i = tid;
            while i < tokens * LATENT {
                let (row, col) = (i / PART, i % PART);
                let place = row * PART + col % 8 * 32 + col / 8;
                held.add(place).write(latent.add(i).read() * UP);
                i += threads;
            }
            let count = total.read() as usize;
            let mut i = tid;
            while i < tokens * used {
                order.add(i).write(pairs.add(i).read());
                if i < count {
                    let item = items.add(i * 3);
                    let (id, first, len) = (item.read(), item.add(1).read(), item.add(2).read());
                    list.add(i).write(id | first << FIRST | len << COUNT);
                }
                i += threads;
            }
            thread::sync_threads();
            let lines = count * INNER;
            let fetch = |line: usize| {
                let line = line.min(lines - 1);
                let (item, row) = (list.add(line / INNER).read(), line % INNER);
                let expert = (item % (1 << FIRST)) as usize;
                let words = codes.add((expert * INNER + row) * (LATENT / 8) + lane);
                (
                    words.read(),
                    words.add(32).read(),
                    words.add(64).read(),
                    scales.add(expert * INNER + row).read(),
                )
            };
            let mut ahead = fetch(line);
            while line < lines {
                let (first, second, third, sizes) = ahead;
                ahead = fetch(line + apart);
                let words = [first, second, third];
                let item = list.add(line / INNER).read();
                let mut n = (item >> FIRST) as usize % HELD_PAIRS;
                let end = n + (item >> COUNT) as usize;
                while n < end {
                    let pair = order.add(n).read() as usize;
                    let x = held.add(pair / used * LATENT + lane);
                    macro_rules! input {
                        ($k:tt, $i:tt) => {
                            x.add($k * PART + $i * 32).read()
                        };
                    }
                    let sum = warp_sum(line_sum!(words, sizes, lane, input));
                    if lane == 0 {
                        out.add(pair * INNER + line % INNER).write(relu2(sum));
                    }
                    n += 1;
                }
                line += apart;
            }
        }
    }
}
