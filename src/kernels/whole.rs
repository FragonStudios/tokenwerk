use super::experts::{INNER, LATENT};
use super::rounded::{LINE, turn};
use super::{
    BLOCK, TILE_ROWS, WARP_TOKENS, block_max, in_line, near_codes, relu2_near, scale_code,
};
use crate::format::{Brain, Core};
use cuda_device::async_copy::{cp_async_cg_16, cp_async_wait_all};
use cuda_device::atomic::{AtomicOrdering, BlockAtomicU32};
use cuda_device::barrier::{
    Barrier, fence_proxy_async_shared_cta, mbarrier_arrive_expect_tx, mbarrier_init,
    mbarrier_try_wait_parity,
};
use cuda_device::prmt::prmt;
use cuda_device::tma::{TmaDescriptor, cp_async_bulk_tensor_2d_g2s};
use cuda_device::wmma::{ldmatrix_x4, mma_m16n8k32_s32_s8};
use cuda_device::{DynamicSharedArray, SharedArray, device, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

pub const HELD: u32 = 2 * WARP_TOKENS;
pub const GROUPS: u32 = 3;
pub const SLOTS: u32 = 2;
pub const SIDES: u32 = 4;
pub const RUN: u32 = LINE / 2;
const MOST: f32 = 127.0;
const SMALLEST: u32 = (127 - 24) << 23;
const EIGHTHS: u32 = 20;
const FAR: u32 = 3;
const TILES: u32 = INNER as u32 / TILE_ROWS;
const STEPS: u32 = LATENT as u32 / LINE;
const COPIES: usize = (SLOTS * GROUPS) as usize;

pub const fn shared_bytes() -> u32 {
    let copies = SLOTS * GROUPS;
    let kept = size_of::<Barrier>() as u32 + size_of::<u32>() as u32;
    HELD * (LATENT as u32 + size_of::<f32>() as u32) + copies * (TILE_ROWS * RUN + kept)
}

#[inline(always)]
fn step_above(top: f32) -> f32 {
    const PART: u32 = (1 << EIGHTHS) - 1;
    let bits = (top * (1.0 / MOST)).to_bits().max(SMALLEST);
    f32::from_bits((bits + PART) & !PART)
}

#[inline(always)]
fn low_bits(v: f32) -> u32 {
    const HALF_WAY: f32 = 12_582_912.0;
    (v + HALF_WAY).to_bits() & 0xff
}

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn round_rows(x: *const u16, n: u32, codes: *mut u32, steps: *mut f32) {
        static mut TOPS: SharedArray<f32, 8> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let (token, n) = (thread::blockIdx_x() as usize, n as usize);
        unsafe {
            let (x, codes) = (x.add(token * n), codes.add(token * n / 4));
            let value = |i: usize| Brain::widen(x.add(i).read());
            let mut top = 0.0f32;
            let mut i = tid;
            while i < n {
                top = top.max(value(i).abs());
                i += BLOCK as usize;
            }
            let step = step_above(block_max(top, SharedArray::as_raw_mut_ptr(&raw mut TOPS)));
            let inverse = 1.0 / step;
            let mut i = tid;
            while i < n / 4 {
                let code = |k: usize| low_bits(value(4 * i + k) * inverse) << (8 * k);
                codes.add(i).write(code(0) | code(1) | code(2) | code(3));
                i += BLOCK as usize;
            }
            if tid == 0 {
                steps.add(token).write(step);
            }
        }
    }

    #[inline(always)]
    fn widen(four: u32, low: u32, high: u32) -> u32 {
        const TOPS: u32 = 0x8080_8080;
        let plus = prmt(low, high, four);
        let less = prmt(low, high, four ^ 0x8888);
        (TOPS - less) ^ TOPS | plus
    }

    type Sums = [[[i32; 4]; 8]; 2];

    #[derive(Clone, Copy)]
    struct Stage {
        inputs: *const u8,
        codes: *const u8,
        shifts: [[u32; 2]; 2],
        is_full: bool,
    }

    #[device]
    #[inline(always)]
    unsafe fn add_products(sums: Sums, at: Stage, half: u32) -> Sums {
        let lane = warp::lane_id();
        let (group, part) = (lane / 4, lane % 4);
        let mut c = sums;
        unsafe {
            let mut b = [[[0u32; 2]; 8]; 2];
            #[unroll]
            for j in 0..8usize {
                if j < 4 || at.is_full {
                    let line = at.inputs.add(((j as u32 * 8 + group) * LINE) as usize);
                    #[unroll]
                    for q in 0..2usize {
                        let chunk = (half * 4 + q as u32 * 2 + part / 2) ^ turn(group, LINE);
                        let eight = line.add((chunk * 16 + part % 2 * 8) as usize) as *const u32;
                        b[q][j] = [eight.read(), eight.add(1).read()];
                    }
                }
            }
            #[unroll]
            for i in 0..2usize {
                let row = lane % 16;
                let line = at.codes.add(((i as u32 * 16 + row) * RUN) as usize);
                let chunk = (half * 2 + lane / 16) ^ turn(row, RUN);
                let four = ldmatrix_x4(line.add(chunk as usize * 16) as *const u32);
                #[unroll]
                for q in 0..2usize {
                    let (near, below) = (four[2 * q], four[2 * q + 1]);
                    let place = 2 * (half * 2 + q as u32);
                    let near_shift = at.shifts[i][0] >> place & FAR;
                    let below_shift = at.shifts[i][1] >> place & FAR;
                    let sizes = |shift: u32| (0x0302_0100u32 << shift, 0x0c08_0604u32 << shift);
                    let (low, high) = sizes(near_shift);
                    let (low_below, high_below) = sizes(below_shift);
                    let a = [
                        widen(near, low, high),
                        widen(below, low_below, high_below),
                        widen(near >> 16, low, high),
                        widen(below >> 16, low_below, high_below),
                    ];
                    #[unroll]
                    for j in 0..8usize {
                        if j < 4 || at.is_full {
                            c[i][j] = mma_m16n8k32_s32_s8(c[i][j], a, b[q][j]);
                        }
                    }
                }
            }
        }
        c
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(384)]
    pub unsafe fn experts_up(
        #[grid_constant] w: &TmaDescriptor,
        scales: *const u64,
        x: *const u8,
        x_steps: *const f32,
        rows_of: *const u32,
        bent: *mut u8,
        bent_scales: *mut u8,
        items: *const u32,
    ) {
        let (tid, lane) = (thread::threadIdx_x(), warp::lane_id());
        let warp_id = tid / 32;
        let (group, part) = (lane / 4, lane % 4);
        let threads = GROUPS * SIDES * 32;
        let codes_bytes = TILE_ROWS * RUN;
        let stages = DynamicSharedArray::<u8, 128>::get_raw();
        unsafe {
            let item = items.add(thread::blockIdx_x() as usize * 3);
            let expert = item.read();
            let (first_token, tokens) = (item.add(1).read(), item.add(2).read());
            if first_token >= tokens {
                return;
            }
            let count = tokens - first_token;
            let first_row = expert * INNER as u32;
            let scales = scales.add(expert as usize * INNER);
            let codes = stages.add(HELD as usize * LATENT);
            let full = codes.add(COPIES * codes_bytes as usize) as *mut Barrier;
            let users = full.add(COPIES) as *mut u32;
            let paces = users.add(COPIES) as *mut f32;
            if tid == 0 {
                #[unroll]
                for slot in 0..COPIES {
                    mbarrier_init(full.add(slot), 1);
                    users.add(slot).write(0);
                }
                fence_proxy_async_shared_cta();
            }
            thread::sync_threads();
            let fetch = |own: u32, n: u32| {
                let slot = own * SLOTS + n % SLOTS;
                let bar = full.add(slot as usize);
                mbarrier_arrive_expect_tx(bar, 1, codes_bytes);
                let to = codes.add((slot * codes_bytes) as usize);
                let row = first_row + (own + n / STEPS * GROUPS) * TILE_ROWS;
                let column = n % STEPS * RUN;
                cp_async_bulk_tensor_2d_g2s(to, w, column as i32, row as i32, bar);
            };
            if warp_id == 0 && lane < GROUPS {
                #[unroll]
                for n in 0..SLOTS {
                    fetch(lane, n);
                }
            }
            let token_of = |line: u32| {
                let line = if line < count { line } else { 0 };
                rows_of.add((first_token + line) as usize).read() as usize
            };
            let mut i = tid;
            while i < HELD * LATENT as u32 / 16 {
                let (line, chunk) = (i / (LATENT as u32 / 16), i % (LATENT as u32 / 16));
                let from = x.add(token_of(line) * LATENT + chunk as usize * 16);
                let place = chunk / 8 * HELD * LINE + line * LINE;
                let to = stages.add((place + (chunk % 8 ^ turn(line, LINE)) * 16) as usize);
                cp_async_cg_16(to as *mut u32, from as *const u32);
                i += threads;
            }
            if tid < HELD {
                let pace = x_steps.add(token_of(tid)).read();
                paces.add(tid as usize).write(pace);
            }
            cp_async_wait_all();
            thread::sync_threads();
            let (own, side_line) = (warp_id / SIDES, warp_id % SIDES * (TILE_ROWS / SIDES));
            let look = |tile: u32| {
                let from = scales.add((tile * TILE_ROWS + side_line + group) as usize);
                let mut all = [[0u64; 2]; 2];
                #[unroll]
                for i in 0..2usize {
                    all[i] = [from.add(i * 16).read(), from.add(i * 16 + 8).read()];
                }
                all
            };
            let total = (TILES - own).div_ceil(GROUPS) * STEPS;
            let mut tile = own;
            let mut all = look(tile);
            let mut n = 0;
            while tile < TILES {
                let mut c = [[[0i32; 4]; 8]; 2];
                let mut step = 0;
                while step < STEPS {
                    let slot = own * SLOTS + n % SLOTS;
                    let mut shifts = [[0u32; 2]; 2];
                    #[unroll]
                    for i in 0..2usize {
                        let shift = |e: usize| !((all[i][e] >> (8 * step)) as u32);
                        shifts[i] = [shift(0), shift(1)];
                    }
                    let phase = n / SLOTS & 1;
                    while !mbarrier_try_wait_parity(full.add(slot as usize), phase) {}
                    let at = Stage {
                        inputs: stages.add((step * HELD * LINE) as usize),
                        codes: codes.add((slot * codes_bytes + side_line * RUN) as usize),
                        shifts,
                        is_full: count > WARP_TOKENS,
                    };
                    c = add_products(c, at, 0);
                    c = add_products(c, at, 1);
                    if lane == 0 {
                        let users = BlockAtomicU32::from_ptr(users.add(slot as usize));
                        let before = users.fetch_add(1, AtomicOrdering::AcqRel);
                        if before % SIDES == SIDES - 1 && n + SLOTS < total {
                            fetch(own, n + SLOTS);
                        }
                    }
                    step += 1;
                    n += 1;
                }
                let mut grown = [[0.0f32; 2]; 2];
                #[unroll]
                for i in 0..2usize {
                    #[unroll]
                    for e in 0..2usize {
                        let top = (all[i][e] >> 56) as u32;
                        grown[i][e] = f32::from_bits((top - FAR - 1) << 23);
                    }
                }
                let first_line = (tile * TILE_ROWS + side_line) as usize;
                tile += GROUPS;
                all = look(tile.min(TILES - 1));
                #[unroll]
                for j in 0..8usize {
                    #[unroll]
                    for r in 0..2usize {
                        let line = j as u32 * 8 + part * 2 + r as u32;
                        let pace = paces.add(line as usize).read();
                        let (mut v, mut top) = ([0.0f32; 4], 0.0f32);
                        #[unroll]
                        for k in 0..4usize {
                            let sum = c[k / 2][j][k % 2 * 2 + r] as f32;
                            v[k] = relu2_near(sum * (pace * grown[k / 2][k % 2]));
                            top = top.max(v[k]);
                        }
                        let top = top.max(warp::shuffle_xor_f32(top, 4));
                        let top = top.max(warp::shuffle_xor_f32(top, 8));
                        let top = top.max(warp::shuffle_xor_f32(top, 16));
                        let (code, inverse) = scale_code(top);
                        #[unroll]
                        for k in 0..4usize {
                            v[k] *= inverse;
                        }
                        let word = in_line([near_codes(v[0], v[1]), near_codes(v[2], v[3])]);
                        if line < count {
                            let at = (first_token + line) as usize * INNER + first_line;
                            let place = (group % 4 * 8 + group / 4 * 4) as usize;
                            (bent.add(at + place) as *mut u32).write(word);
                            if group == 0 {
                                bent_scales.add(at / 32).write(code);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_comes_back_within_half_a_step() {
        let mut state = 5u32;
        for _ in 0..2000 {
            let mut next = || {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / 8_388_608.0 - 1.0
            };
            let size = (next() * 20.0).exp2();
            let row: Vec<f32> = (0..32).map(|_| next() * size).collect();
            let top = row.iter().fold(0.0f32, |top, v| top.max(v.abs()));
            let step = step_above(top);
            assert!(step >= top / MOST && step <= (top / MOST * 1.126).max(1.2e-7));
            for v in row {
                let code = low_bits(v / step) as u8 as i8;
                assert!(
                    (code as f32 * step - v).abs() <= 0.5001 * step,
                    "{v} by {step}"
                );
            }
        }
        assert!(step_above(0.0) > 0.0);
    }
}
