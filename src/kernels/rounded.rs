use super::{
    ADD, BEND, BLOCK, FINER, LEAN, LEAN_ADD, TILE_ROWS, WARP_TOKENS, in_line, near_codes,
    relu2_near, round_twice, scale_code,
};
use crate::format::{Brain, Core, Format, MxFp8};
use core::ptr::null_mut;
use cuda_device::async_copy::{
    cp_async_cg_16, cp_async_commit_group, cp_async_wait_all, cp_async_wait_group,
};
use cuda_device::barrier::{
    Barrier, fence_proxy_async_shared_cta, mbarrier_arrive, mbarrier_arrive_expect_tx,
    mbarrier_init, mbarrier_try_wait_parity,
};
use cuda_device::prmt::prmt;
use cuda_device::tma::{TmaDescriptor, cp_async_bulk_tensor_2d_g2s};
use cuda_device::wmma::{
    ldmatrix_x4, ldmatrix_x4_trans, mma_m16n8k16_f32_bf16, mma_m16n8k32_mxf8f6f4_f32_e2m1_e4m3,
    mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3,
};
use cuda_device::{DynamicSharedArray, device, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

pub const CODES: u32 = 0;
pub const HALVES: u32 = 1;
pub const WHOLE: u32 = 2;
pub const LINE: u32 = 128;
pub const AHEAD: u32 = 4;
pub const TILE_COLUMNS: u32 = 4;
const HELD_ROWS: u32 = 32;

pub const fn run_of(kind: u32) -> u32 {
    if kind == HALVES { LINE / 2 } else { LINE }
}

#[inline(always)]
pub fn turn(row: u32, line: u32) -> u32 {
    if line == LINE { row & 7 } else { row / 2 & 3 }
}

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn round(x: *const f32, n: u32, codes: *mut u8, scales: *mut u8, rest: u32) {
        let tid = thread::threadIdx_x() as usize;
        let row = thread::blockIdx_x() as usize * n as usize;
        unsafe {
            let (x, codes, scales) = (x.add(row), codes.add(row), scales.add(row / 32));
            let mut i = tid;
            while i < n as usize {
                let v = x.add(i).read();
                round_twice(v, codes.add(i), scales.add(i / 32), rest as usize);
                i += BLOCK as usize;
            }
        }
    }

    #[inline(always)]
    fn low_halves(word: u32) -> u32 {
        (word & 0x0f0f_0f0f) << 2
    }

    #[inline(always)]
    fn high_halves(word: u32) -> u32 {
        word >> 2 & 0x3c3c_3c3c
    }

    type Sums = [[[f32; 4]; 4]; 4];

    #[derive(Clone, Copy)]
    struct Stage {
        inputs: *const u8,
        rest: usize,
        tiles: *const u8,
        side: u32,
        pace: [u32; 4],
        pace_rest: [u32; 4],
        scale: [u32; 4],
    }

    #[derive(Clone, Copy)]
    struct Target {
        y: *mut f32,
        bent: *mut u8,
        bent_scales: *mut u8,
        bent_rest: u32,
        rows: u32,
        first_line: u32,
        first_token: u32,
        tokens: u32,
    }

    #[device]
    #[inline(always)]
    unsafe fn multiply<const KIND: u32, const DIGITS: u32, const FOURS: usize>(
        sums: Sums,
        at: Stage,
    ) -> Sums {
        let lane = warp::lane_id();
        let (group, part) = (lane / 4, lane % 4);
        let run = run_of(KIND);
        let Stage {
            inputs,
            rest,
            tiles,
            side,
            pace,
            pace_rest,
            scale,
        } = at;
        let mut c = sums;
        unsafe {
            #[unroll]
            for h in 0..2u32 {
                let mut b = [[[0u32; 2]; 4]; 2];
                let mut b_rest = [[[0u32; 2]; 4]; 2];
                #[unroll]
                for j in 0..4usize {
                    let lines = inputs.add(j * 8 * LINE as usize);
                    if KIND == HALVES {
                        let line = lines.add((group * LINE) as usize);
                        #[unroll]
                        for q in 0..2usize {
                            let chunk = (h * 4 + q as u32 * 2 + part / 2) ^ turn(group, LINE);
                            let eight = line.add((chunk * 16 + part % 2 * 8) as usize);
                            let eight = eight as *const u32;
                            let (low, high) = (eight.read(), eight.add(1).read());
                            b[q][j] = [prmt(low, high, 0x6420), prmt(low, high, 0x7531)];
                        }
                    } else {
                        let chunk = (h * 4 + lane / 8) ^ turn(lane % 8, LINE);
                        let line = lines.add((lane % 8 * LINE + chunk * 16) as usize);
                        let four = ldmatrix_x4(line as *const u32);
                        b[0][j] = [four[0], four[1]];
                        b[1][j] = [four[2], four[3]];
                        if DIGITS == 2 {
                            let line = line.add(rest);
                            let four = ldmatrix_x4(line as *const u32);
                            b_rest[0][j] = [four[0], four[1]];
                            b_rest[1][j] = [four[2], four[3]];
                        }
                    }
                }
                if KIND == HALVES {
                    #[unroll]
                    for half in 0..4usize {
                        let (q, rows) = (half / 2, half % 2);
                        let column = lane % 8 / 2 * 8 + lane % 2 * 2 + lane / 8 % 2 * 4 + lane / 16;
                        let line = (h * 2 + q as u32) * 32 + column;
                        let chunk = (side * 2 + rows as u32) ^ turn(line, run);
                        let four = ldmatrix_x4_trans(
                            tiles.add((line * run + chunk * 16) as usize) as *const u32
                        );
                        #[unroll]
                        for e in 0..2usize {
                            let pick = if e == 0 { 0x6420 } else { 0x7531 };
                            let even = prmt(four[0], four[1], pick);
                            let odd = prmt(four[2], four[3], pick);
                            let a = [
                                low_halves(even),
                                high_halves(even),
                                low_halves(odd),
                                high_halves(odd),
                            ];
                            let i = rows * 2 + e;
                            let (scale, byte) = (scale[i], (h * 2) as u16 + q as u16);
                            #[unroll]
                            for j in 0..4usize {
                                c[i][j] = mma_m16n8k32_mxf8f6f4_f32_e2m1_e4m3(
                                    c[i][j], a, b[q][j], scale, byte, 0, pace[j], byte, 0,
                                );
                            }
                        }
                    }
                }
                #[unroll]
                for i in 0..FOURS {
                    if KIND == HALVES {
                        continue;
                    }
                    let row = i as u32 * 16 + lane % 16;
                    let line = tiles.add((row * run) as usize);
                    let mut a = [[0u32; 4]; 2];
                    #[unroll]
                    for q in 0..2usize {
                        let chunk = (h * 4 + q as u32 * 2 + lane / 16) ^ turn(row, run);
                        a[q] = ldmatrix_x4(line.add(chunk as usize * 16) as *const u32);
                    }
                    #[unroll]
                    for q in 0..2usize {
                        let (a, scale, byte) = (a[q], scale[i], (h * 2) as u16 + q as u16);
                        #[unroll]
                        for j in 0..4usize {
                            let (sum, b, pace) = (c[i][j], b[q][j], pace[j]);
                            c[i][j] = if KIND == WHOLE {
                                mma_m16n8k16_f32_bf16(sum, a, b)
                            } else {
                                mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3(
                                    sum, a, b, scale, byte, 0, pace, byte, 0,
                                )
                            };
                            if DIGITS == 2 {
                                let (sum, b, pace) = (c[i][j], b_rest[q][j], pace_rest[j]);
                                c[i][j] = mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3(
                                    sum, a, b, scale, byte, 0, pace, byte, 0,
                                );
                            }
                        }
                    }
                }
            }
        }
        c
    }

    #[device]
    #[inline(always)]
    unsafe fn store<const KIND: u32, const FINISH: u32, const FOURS: usize>(c: Sums, to: Target) {
        let lane = warp::lane_id();
        let (group, part) = (lane / 4, lane % 4);
        let Target {
            y,
            bent,
            bent_scales,
            bent_rest,
            rows,
            first_line,
            first_token,
            tokens,
        } = to;
        unsafe {
            let lean = y as *mut u16;
            #[unroll]
            for j in 0..4usize {
                #[unroll]
                for r in 0..2usize {
                    let token = first_token + j as u32 * 8 + part * 2 + r as u32;
                    if FINISH == BEND {
                        let at = token as usize * rows as usize + first_line as usize;
                        #[unroll]
                        for h in 0..FOURS / 2 {
                            let (mut v, mut top) = ([0.0f32; 4], 0.0f32);
                            #[unroll]
                            for k in 0..4usize {
                                let i = h * 4 + k;
                                let sum = c[i / 2][j][i % 2 * 2 + r];
                                v[k] = relu2_near(sum);
                                top = top.max(v[k].abs());
                            }
                            let top = top.max(warp::shuffle_xor_f32(top, 4));
                            let top = top.max(warp::shuffle_xor_f32(top, 8));
                            let top = top.max(warp::shuffle_xor_f32(top, 16));
                            let (code, inverse) = scale_code(top);
                            #[unroll]
                            for k in 0..4usize {
                                v[k] *= inverse;
                            }
                            let codes = [near_codes(v[0], v[1]), near_codes(v[2], v[3])];
                            let word = in_line(codes);
                            let mut rest = 0;
                            if bent_rest > 0 {
                                #[unroll]
                                for k in 0..4usize {
                                    let code = codes[k / 2][k % 2] as u64;
                                    v[k] = (v[k] - MxFp8::value(code, 0)) * FINER;
                                }
                                rest = in_line([near_codes(v[0], v[1]), near_codes(v[2], v[3])]);
                            }
                            if token < tokens {
                                let place = (group % 4 * 8 + group / 4 * 4) as usize;
                                let to = bent.add(at + h * 32 + place) as *mut u32;
                                to.write(word);
                                if bent_rest > 0 {
                                    to.byte_add(bent_rest as usize).write(rest);
                                }
                                if group == 0 {
                                    let to = bent_scales.add(at / 32 + h);
                                    to.write(code);
                                    if bent_rest > 0 {
                                        let to = to.add((bent_rest / 32) as usize);
                                        to.write(code.saturating_sub(4));
                                    }
                                }
                            }
                        }
                    } else if KIND == HALVES {
                        if token < tokens {
                            let line = token * rows + first_line + group * 4;
                            #[unroll]
                            for i in 0..8usize {
                                let v = c[i / 2][j][i % 2 * 2 + r];
                                let line = line as usize + i / 4 * HELD_ROWS as usize + i % 4;
                                if FINISH == LEAN {
                                    lean.add(line).write(Brain::round(v));
                                } else {
                                    y.add(line).write(v);
                                }
                            }
                        }
                    } else if token < tokens {
                        let y = y.add((token * rows + first_line + group) as usize);
                        #[unroll]
                        for i in 0..2 * FOURS {
                            let v = c[i / 2][j][i % 2 * 2 + r];
                            if FINISH == LEAN {
                                let line = (token * rows + first_line + group) as usize + i * 8;
                                lean.add(line).write(Brain::round(v));
                            } else if FINISH == LEAN_ADD {
                                let line = (token * rows + first_line + group) as usize + i * 8;
                                let before = Brain::widen(lean.add(line).read());
                                lean.add(line).write(Brain::round(before + v));
                            } else {
                                let p = y.add(i * 8);
                                p.write(if FINISH == ADD { p.read() + v } else { v });
                            }
                        }
                    }
                }
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn product<const FINISH: u32>(
        w: *const u8,
        w_scales: *const u8,
        x: *const u8,
        x_scales: *const u8,
        y: *mut f32,
        rows: u32,
        cols: u32,
        x_cols: u32,
        stride: u32,
        tokens: u32,
    ) {
        const COLUMNS: u32 = TILE_COLUMNS;
        const STAGES: u32 = 3;
        let tid = thread::threadIdx_x();
        let lane = warp::lane_id();
        let warp_id = tid / 32;
        let (group, part) = (lane / 4, lane % 4);
        let threads = 2 * COLUMNS * 32;
        let block_tokens = COLUMNS * WARP_TOKENS;
        let half = TILE_ROWS / 2;
        let (steps, x_steps) = (cols / LINE, x_cols / LINE);
        let (row_bytes, row_scales) = (cols as usize, (cols / 32) as usize);
        let input_bytes = block_tokens * LINE;
        let stages = DynamicSharedArray::<u8, 16>::get_raw();
        unsafe {
            let column = thread::blockIdx_z() * thread::gridDim_x() + thread::blockIdx_x();
            let (tile, first_token) = (thread::blockIdx_y(), column * block_tokens);
            let tile = tile * TILE_ROWS;
            if first_token >= tokens {
                return;
            }
            let codes = stages.add((STAGES * input_bytes) as usize);
            let w = w.add(tile as usize * row_bytes);
            let w_scales = w_scales.add(tile as usize * row_scales);
            let source_row = |line: u32| {
                let token = first_token + line;
                (if token < tokens { token } else { first_token }) as usize
            };
            let mut sources = [core::ptr::null::<u8>(); 4];
            let mut targets = [0usize; 4];
            #[unroll]
            for k in 0..4usize {
                let i = tid + k as u32 * threads;
                let (row, chunk) = (i / 8, i % 8);
                sources[k] = x.add(source_row(row) * stride as usize + chunk as usize * 16);
                targets[k] = (row * LINE + (chunk ^ turn(row, LINE)) * 16) as usize;
            }
            let fetch = |step: u32| {
                let slot = step % STAGES;
                let to = stages.add((slot * input_bytes) as usize);
                let place = step % x_steps;
                #[unroll]
                for k in 0..4usize {
                    let from = sources[k].add((place * LINE) as usize);
                    let to = to.add(targets[k]);
                    cp_async_cg_16(to as *mut u32, from as *const u32);
                }
                let to = codes.add((slot * TILE_ROWS * LINE) as usize);
                let mut i = tid;
                while i < TILE_ROWS * LINE / 16 {
                    let (row, chunk) = (i / 8, i % 8);
                    let from =
                        w.add(row as usize * row_bytes + (step * LINE + chunk * 16) as usize);
                    let to = to.add((row * LINE + (chunk ^ turn(row, LINE)) * 16) as usize);
                    cp_async_cg_16(to as *mut u32, from as *const u32);
                    i += threads;
                }
                cp_async_commit_group();
            };
            fetch(0);
            fetch(1);
            let side = warp_id / COLUMNS;
            let warp_column = warp_id % COLUMNS * WARP_TOKENS;
            let side_line = side * half;
            let mut c = [[[0.0f32; 4]; 4]; 4];
            let mut near = [core::ptr::null::<u8>(); 4];
            #[unroll]
            for j in 0..4usize {
                let token = warp_column + group + j as u32 * 8;
                near[j] = x_scales.add(source_row(token) * (stride / 32) as usize);
            }
            let line = (side_line + lane % 2 * 8 + group) as usize;
            let own_scales = w_scales.add(line * row_scales);
            let look = |step: u32| {
                let (mut pace, mut scale) = ([0u32; 4], [0u32; 4]);
                let (at, place) = ((step * 4) as usize, (step % x_steps * 4) as usize);
                #[unroll]
                for j in 0..4usize {
                    pace[j] = (near[j].add(place) as *const u32).read();
                    scale[j] = (own_scales.add(j * 16 * row_scales + at) as *const u32).read();
                }
                (pace, scale)
            };
            let mut ahead = look(0);
            let mut step = 0;
            while step < steps {
                if step + 1 < steps {
                    cp_async_wait_group(1);
                } else {
                    cp_async_wait_all();
                }
                thread::sync_threads();
                if step + 2 < steps {
                    fetch(step + 2);
                }
                let slot = step % STAGES;
                let inputs = stages.add((slot * input_bytes + warp_column * LINE) as usize);
                let tiles = codes.add(((slot * TILE_ROWS + side_line) * LINE) as usize);
                let (pace, scale) = ahead;
                if step + 1 < steps {
                    ahead = look(step + 1);
                }
                let at = Stage {
                    inputs,
                    rest: 0,
                    tiles,
                    side: 0,
                    pace,
                    pace_rest: [0; 4],
                    scale,
                };
                c = multiply::<CODES, 1, 4>(c, at);
                step += 1;
            }
            let to = Target {
                y,
                bent: null_mut(),
                bent_scales: null_mut(),
                bent_rest: 0,
                rows,
                first_line: tile + side_line,
                first_token: first_token + warp_column,
                tokens,
            };
            store::<CODES, FINISH, 4>(c, to);
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(416)]
    pub unsafe fn stream<
        const KIND: u32,
        const FOURS: usize,
        const COLUMNS: u32,
        const DIGITS: u32,
        const FINISH: u32,
    >(
        #[grid_constant] w: &TmaDescriptor,
        #[grid_constant] w_scales: &TmaDescriptor,
        #[grid_constant] x: &TmaDescriptor,
        #[grid_constant] x_scales: &TmaDescriptor,
        x_rest: u32,
        y: *mut f32,
        bent: *mut u8,
        bent_scales: *mut u8,
        bent_rest: u32,
        rows: u32,
        steps: u32,
        x_steps: u32,
        tokens: u32,
        items: *const u32,
    ) {
        let tid = thread::threadIdx_x();
        let lane = warp::lane_id();
        let warp_id = tid / 32;
        let group = lane / 4;
        let block_tokens = COLUMNS * WARP_TOKENS;
        let (lines, sides) = (16 * FOURS as u32, TILE_ROWS / 16 / FOURS as u32);
        let run = run_of(KIND);
        let (codes_bytes, input_bytes) = (TILE_ROWS * run, block_tokens * LINE);
        let paces_apart = AHEAD * DIGITS * block_tokens;
        let stages = DynamicSharedArray::<u8, 128>::get_raw();
        unsafe {
            let (tile, first_token, tokens, first_row) = if items.is_null() {
                let group = thread::blockIdx_z() * thread::gridDim_x() + thread::blockIdx_x();
                (thread::blockIdx_y(), group * block_tokens, tokens, 0)
            } else {
                let item = items.add(thread::blockIdx_y() as usize * 3);
                let expert = item.read();
                let (first, last) = (item.add(1).read(), item.add(2).read());
                (thread::blockIdx_x(), first, last, expert * steps * LINE)
            };
            let tile = tile * TILE_ROWS;
            if first_token >= tokens {
                return;
            }
            let codes = stages.add((2 * DIGITS * input_bytes) as usize);
            let paces_of = codes.add((2 * codes_bytes) as usize) as *mut u32;
            let scales_of = paces_of.add((2 * paces_apart) as usize);
            let full = scales_of.add((2 * AHEAD * TILE_ROWS) as usize) as *mut Barrier;
            let empty = full.add(2);
            if tid == 0 {
                #[unroll]
                for slot in 0..2usize {
                    mbarrier_init(full.add(slot), 1);
                    mbarrier_init(empty.add(slot), sides * COLUMNS);
                }
                fence_proxy_async_shared_cta();
            }
            thread::sync_threads();
            if warp_id == sides * COLUMNS {
                if lane > 0 {
                    return;
                }
                let (first_line, first_row) = (first_row, (first_row + tile) as i32);
                let mut step = 0;
                while step < steps {
                    let (slot, place) = (step % 2, step % x_steps);
                    if step >= 2 {
                        let phase = step / 2 + 1 & 1;
                        while !mbarrier_try_wait_parity(empty.add(slot as usize), phase) {}
                    }
                    let bar = full.add(slot as usize);
                    let has_scales = KIND != WHOLE && step % AHEAD == 0;
                    let scales_bytes = if has_scales {
                        4 * AHEAD * (TILE_ROWS + DIGITS * block_tokens)
                    } else {
                        0
                    };
                    let bytes = codes_bytes + DIGITS * input_bytes + scales_bytes;
                    mbarrier_arrive_expect_tx(bar, 1, bytes);
                    if has_scales {
                        let slot = step / AHEAD % 2;
                        let to = scales_of.add((slot * AHEAD * TILE_ROWS) as usize) as *mut u8;
                        let (column, row) = if KIND == HALVES {
                            (tile as i32, (first_line / 32 + step * 4) as i32)
                        } else {
                            ((step * 4) as i32, first_row)
                        };
                        cp_async_bulk_tensor_2d_g2s(to, w_scales, column, row, bar);
                        #[unroll]
                        for digit in 0..DIGITS {
                            let to = slot * paces_apart + digit * AHEAD * block_tokens;
                            let to = paces_of.add(to as usize) as *mut u8;
                            let (column, row) = (place * 4, first_token + digit * x_rest);
                            cp_async_bulk_tensor_2d_g2s(
                                to,
                                x_scales,
                                column as i32,
                                row as i32,
                                bar,
                            );
                        }
                    }
                    #[unroll]
                    for digit in 0..DIGITS {
                        let to = stages.add(((slot * DIGITS + digit) * input_bytes) as usize);
                        let (column, row) = (place * LINE, first_token + digit * x_rest);
                        cp_async_bulk_tensor_2d_g2s(to, x, column as i32, row as i32, bar);
                    }
                    let to = codes.add((slot * codes_bytes) as usize);
                    let (column, row) = if KIND == HALVES {
                        ((tile / 2) as i32, (first_line + step * LINE) as i32)
                    } else {
                        ((step * run) as i32, first_row)
                    };
                    cp_async_bulk_tensor_2d_g2s(to, w, column, row, bar);
                    step += 1;
                }
                return;
            }
            let warp_column = warp_id % COLUMNS * WARP_TOKENS;
            let side_line = warp_id / COLUMNS * lines;
            let mut c = [[[0.0f32; 4]; 4]; 4];
            let mut step = 0;
            while step < steps {
                let slot = step % 2;
                let phase = step / 2 & 1;
                while !mbarrier_try_wait_parity(full.add(slot as usize), phase) {}
                let inputs = (slot * DIGITS * block_tokens + warp_column) * LINE;
                let (scale_slot, ahead) = (step / AHEAD % 2, step % AHEAD);
                let paces = scale_slot * paces_apart + (warp_column + group) * AHEAD + ahead;
                let paces = paces_of.add(paces as usize);
                let line = side_line + lane % 2 * 8 + group;
                let scales = (scale_slot * TILE_ROWS + line) * AHEAD + ahead;
                let scales = scales_of.add(scales as usize);
                let turned = scales_of.add((scale_slot * AHEAD * TILE_ROWS) as usize) as *const u8;
                let mut pace = [0u32; 4];
                let mut pace_rest = [0u32; 4];
                let mut scale = [0u32; 4];
                if KIND != WHOLE {
                    #[unroll]
                    for j in 0..4usize {
                        pace[j] = paces.add(j * 8 * AHEAD as usize).read();
                        if KIND != HALVES {
                            scale[j] = scales.add(j * 16 * AHEAD as usize).read();
                        }
                        if DIGITS == 2 {
                            let rest = (block_tokens as usize + j * 8) * AHEAD as usize;
                            pace_rest[j] = paces.add(rest).read();
                        }
                    }
                }
                if KIND == HALVES {
                    #[unroll]
                    for rows in 0..2usize {
                        let row = side_line + rows as u32 * HELD_ROWS + group * 4;
                        let mut four = [0u32; 4];
                        #[unroll]
                        for k in 0..4usize {
                            let line = ahead * 4 + k as u32;
                            let place = (row / 16 ^ turn(line, LINE)) * 16 + row % 16;
                            let at = turned.add((line * LINE + place) as usize);
                            four[k] = (at as *const u32).read();
                        }
                        #[unroll]
                        for e in 0..2usize {
                            let pick = 0x40 + 0x11 * (e as u32 * 2 + lane % 2);
                            let near = prmt(four[0], four[1], pick);
                            let far = prmt(four[2], four[3], pick);
                            scale[rows * 2 + e] = prmt(near, far, 0x5410);
                        }
                    }
                }
                let at = Stage {
                    inputs: stages.add(inputs as usize),
                    rest: input_bytes as usize,
                    tiles: if KIND == HALVES {
                        codes.add((slot * codes_bytes) as usize)
                    } else {
                        codes.add(((slot * TILE_ROWS + side_line) * run) as usize)
                    },
                    side: side_line / (TILE_ROWS / 2),
                    pace,
                    pace_rest,
                    scale,
                };
                c = multiply::<KIND, DIGITS, FOURS>(c, at);
                if lane == 0 {
                    mbarrier_arrive(empty.add(slot as usize));
                }
                step += 1;
            }
            let to = Target {
                y,
                bent,
                bent_scales,
                bent_rest,
                rows,
                first_line: tile + side_line,
                first_token: first_token + warp_column,
                tokens,
            };
            store::<KIND, FINISH, FOURS>(c, to);
        }
    }
}
