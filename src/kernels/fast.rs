use super::experts::four_scales;
use super::{
    ADD, BEND, BLOCK, FINER, GAP, TILE_ROWS, WARP_TOKENS, block_max, relu2, spread, weight_fragment,
};
use crate::format::{power_scale, widen_half_bytes};
use cuda_device::async_copy::{
    cp_async_ca_4, cp_async_cg_16, cp_async_commit_group, cp_async_wait_all, cp_async_wait_group,
};
use cuda_device::prmt::prmt;
use cuda_device::wmma::mma_m16n8k32_fp8_f32_e4m3_e4m3;
use cuda_device::{DynamicSharedArray, SharedArray, device, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

pub const LINE: u32 = 64;
pub const RUN: u32 = 128;
pub const COPIES: u32 = LINE / 16;
pub const WHOLE: u32 = 0;
pub const ROWS: u32 = 1;
pub const TURNED: u32 = 2;

#[cuda_module]
pub mod gpu {
    use super::*;

    #[inline(always)]
    unsafe fn half_bytes_fragment(w: *const u16, pitch: usize) -> [u32; 4] {
        unsafe {
            let below = w.add(8 * pitch);
            [
                widen_half_bytes(w.read() as u32),
                widen_half_bytes(below.read() as u32),
                widen_half_bytes(w.add(4).read() as u32),
                widen_half_bytes(below.add(4).read() as u32),
            ]
        }
    }

    #[device]
    #[inline(always)]
    unsafe fn turned_fragments(columns: *const u32, pitch: usize) -> [[u32; 4]; 4] {
        const LOW: u32 = 0x0f0f_0f0f;
        let mut a = [[0u32; 4]; 4];
        unsafe {
            #[unroll]
            for s in 0..2usize {
                let column = |k: usize| columns.add((s * 16 + k) * pitch).read();
                let four = [column(0), column(1), column(2), column(3)];
                let near = |k: usize| four[k] & LOW | four[k + 1] << 4 & !LOW;
                let below = |k: usize| four[k] >> 4 & LOW | four[k + 1] & !LOW;
                let both = [[near(0), near(2)], [below(0), below(2)]];
                #[unroll]
                for i in 0..4usize {
                    let pick = 0x40 + 0x11 * i as u32;
                    #[unroll]
                    for k in 0..2usize {
                        a[i][s * 2 + k] = widen_half_bytes(prmt(both[k][0], both[k][1], pick));
                    }
                }
            }
        }
        a
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn split(x: *const f32, n: u32, digits: *mut u8, tops: *mut f32, count: u32) {
        static mut S: SharedArray<f32, 8> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x();
        let token = thread::blockIdx_x() as usize;
        unsafe {
            let sums = SharedArray::as_raw_mut_ptr(&raw mut S);
            let x = x.add(token * n as usize);
            let mut top = 0.0f32;
            let mut i = tid;
            while i < n {
                top = top.max(x.add(i as usize).read().abs());
                i += BLOCK;
            }
            let scale = power_scale(block_max(top, sums));
            let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            if tid == 0 {
                tops.add(token).write(scale);
            }
            let digits = digits.add(token * count as usize * n as usize);
            let mut i = tid;
            while i < n {
                let v = x.add(i as usize).read() * inverse;
                spread(digits.add(i as usize), n as usize, count, v);
                i += BLOCK;
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn multiply<
        const HALF: u32,
        const DIGITS: usize,
        const COLUMNS: u32,
        const STAGES: u32,
        const FINISH: u32,
    >(
        w: *const u8,
        scales: *const u8,
        x: *const u8,
        tops: *const f32,
        rows_of: *const u32,
        y: *mut f32,
        bent: *mut u8,
        rows: u32,
        cols: u32,
        x_cols: u32,
        stride: u32,
        tokens: u32,
        items: *const u32,
    ) {
        let tid = thread::threadIdx_x();
        let lane = warp::lane_id();
        let warp_id = tid / 32;
        let (group, part) = (lane / 4, lane % 4);
        let threads = 2 * COLUMNS * 32;
        let block_tokens = COLUMNS * WARP_TOKENS;
        let half = TILE_ROWS / 2;
        let steps = cols / LINE;
        let x_steps = x_cols / LINE;
        let run_codes = if HALF != WHOLE { RUN / 2 } else { RUN };
        let run_bytes = run_codes + GAP;
        let line_bytes = LINE + GAP;
        let stage_bytes = DIGITS as u32 * block_tokens * line_bytes;
        let weight_bytes = (if HALF != WHOLE { cols / 2 } else { cols }) as usize;
        let groups = (cols / 32) as usize;
        let apart = if HALF == TURNED { cols } else { rows };
        let stages = DynamicSharedArray::<u8, 16>::get_raw();
        unsafe {
            let (tile, first_token, tokens, first_row) = if items.is_null() {
                let group = thread::blockIdx_z() * thread::gridDim_x() + thread::blockIdx_x();
                (thread::blockIdx_y(), group * block_tokens, tokens, 0)
            } else {
                let item = items.add(thread::blockIdx_y() as usize * 3);
                let expert = item.read();
                let (first, last) = (item.add(1).read(), item.add(2).read());
                (thread::blockIdx_x(), first, last, expert * apart)
            };
            let tile = tile * TILE_ROWS;
            if first_token >= tokens {
                return;
            }
            let codes = stages.add((STAGES * stage_bytes) as usize);
            let held_scales = codes.add((2 * TILE_ROWS * run_bytes) as usize) as *mut u32;
            let source_row = |token: u32| {
                if rows_of.is_null() {
                    token as usize
                } else {
                    rows_of.add(token as usize).read() as usize
                }
            };
            let mut own = [0u64; 2];
            if HALF == ROWS {
                #[unroll]
                for k in 0..2usize {
                    let line = (tid + k as u32 * threads).min(TILE_ROWS - 1);
                    let row = (first_row + tile + line) as usize;
                    own[k] = (scales as *const u64).add(row).read();
                }
            }
            let fetch_run = |run: u32| {
                if run * 2 < steps {
                    let target = codes.add((run % 2 * TILE_ROWS * run_bytes) as usize);
                    let mut i = tid;
                    while i < TILE_ROWS * run_codes / 16 {
                        let (line, column) = (i / (run_codes / 16), i % (run_codes / 16) * 16);
                        let source = if HALF == TURNED {
                            let turned =
                                (first_row + run * RUN + line) as usize * rows as usize / 2;
                            w.add(turned + (tile / 2 + column) as usize)
                        } else {
                            let row = w.add((first_row + tile + line) as usize * weight_bytes);
                            row.add((run * run_codes + column) as usize)
                        };
                        let target = target.add((line * run_bytes + column) as usize);
                        cp_async_cg_16(target as *mut u32, source as *const u32);
                        i += threads;
                    }
                    let held = held_scales.add((run % 2 * TILE_ROWS) as usize);
                    if HALF == ROWS {
                        #[unroll]
                        for k in 0..2usize {
                            let line = tid + k as u32 * threads;
                            if line < TILE_ROWS {
                                held.add(line as usize).write(four_scales(own[k], run));
                            }
                        }
                        return;
                    }
                    let mut line = tid;
                    while line < TILE_ROWS {
                        let source = if HALF == TURNED {
                            let group = first_row / 32 + run * 4 + line / 32;
                            scales.add(
                                group as usize * rows as usize + (tile + line % 32 * 4) as usize,
                            )
                        } else {
                            let row = scales.add((first_row + tile + line) as usize * groups);
                            row.add(run as usize * 4)
                        };
                        let source = source as *const u32;
                        cp_async_ca_4(
                            held_scales.add((run % 2 * TILE_ROWS + line) as usize),
                            source,
                        );
                        line += threads;
                    }
                }
            };
            let mut sources = [core::ptr::null::<u8>(); 8];
            let mut targets = [0usize; 8];
            #[unroll]
            for k in 0..8usize {
                if k < 2 * DIGITS {
                    let i = tid + k as u32 * threads;
                    let (line, column) = (i / COPIES, i % COPIES * 16);
                    let (digit, token) = (line / block_tokens, first_token + line % block_tokens);
                    let token = if token < tokens { token } else { first_token };
                    let row = source_row(token) * DIGITS + digit as usize;
                    sources[k] = x.add(row * stride as usize + column as usize);
                    targets[k] = (line * line_bytes + column) as usize;
                }
            }
            let fetch = |step: u32| {
                let stage = stages.add((step % STAGES * stage_bytes) as usize);
                let place = (step % x_steps * LINE) as usize;
                #[unroll]
                for k in 0..8usize {
                    if k < 2 * DIGITS {
                        let source = sources[k].add(place);
                        cp_async_cg_16(stage.add(targets[k]) as *mut u32, source as *const u32);
                    }
                }
                cp_async_commit_group();
            };
            fetch_run(0);
            fetch_run(1);
            let mut step = 0;
            while step < STAGES - 1 && step < steps {
                fetch(step);
                step += 1;
            }
            let side = warp_id / COLUMNS;
            let warp_column = warp_id % COLUMNS * WARP_TOKENS;
            let side_line = side * half;
            let words = line_bytes as usize / 4;
            let mut c = [[[0.0f32; 4]; 4]; 4];
            let mut step = 0;
            while step < steps {
                if step + STAGES - 1 < steps {
                    thread::sync_threads();
                    if step > 0 && step % 2 == 0 {
                        fetch_run(step / 2 + 1);
                    }
                    fetch(step + STAGES - 1);
                    if STAGES == 2 {
                        cp_async_wait_group(1);
                    } else {
                        cp_async_wait_group(2);
                    }
                } else {
                    cp_async_wait_all();
                }
                thread::sync_threads();
                let inputs = stages.add((step % STAGES * stage_bytes) as usize) as *const u32;
                let lines = inputs.add((warp_column + group) as usize * words + part as usize);
                let mut b = [[[[0u32; 2]; 4]; 2]; 4];
                #[unroll]
                for d in 0..4usize {
                    if d < DIGITS {
                        let lines = lines.add(d * block_tokens as usize * words);
                        #[unroll]
                        for q in 0..2usize {
                            #[unroll]
                            for j in 0..4usize {
                                let p = lines.add(q * 8 + j * 8 * words);
                                b[d][q][j] = [p.read(), p.add(4).read()];
                            }
                        }
                    }
                }
                let run = step / 2 % 2;
                let tiles =
                    codes.add((run * TILE_ROWS * run_bytes + step % 2 * run_codes / 2) as usize);
                let scale_rows = held_scales.add((run * TILE_ROWS + side_line + group) as usize);
                let mut factors = [[0.0f32; 8]; 2];
                #[unroll]
                for k in 0..8usize {
                    if HALF != TURNED {
                        let four = scale_rows.add(k * 8).read() >> (step % 2 * 16);
                        factors[0][k] = f32::from_bits((four & 255) << 23);
                        factors[1][k] = f32::from_bits((four >> 8 & 255) << 23);
                    }
                }
                let mut turned = [[[0u32; 4]; 4]; 2];
                if HALF == TURNED {
                    let first = run * TILE_ROWS + step % 2 * 64 + side_line / 4 + group * 2;
                    #[unroll]
                    for q in 0..2usize {
                        let rows = held_scales.add(first as usize + q * 32);
                        let two = [rows.read(), rows.add(1).read()];
                        #[unroll]
                        for k in 0..8usize {
                            factors[q][k] = f32::from_bits((two[k / 4] >> (k % 4 * 8) & 255) << 23);
                        }
                        let line = step % 2 * 64 + q as u32 * 32 + part * 4;
                        let place = run * TILE_ROWS * run_bytes + line * run_bytes;
                        let place = place + side_line / 2 + group * 4;
                        let columns = codes.add(place as usize) as *const u32;
                        turned[q] = turned_fragments(columns, run_bytes as usize / 4);
                    }
                }
                #[unroll]
                for i in 0..4usize {
                    let row = side_line as usize + group as usize + i * 16;
                    let line = tiles.add(row * run_bytes as usize);
                    let mut a = [[0u32; 4]; 2];
                    #[unroll]
                    for q in 0..2usize {
                        a[q] = if HALF == TURNED {
                            turned[q][i]
                        } else if HALF != WHOLE {
                            let pitch = run_bytes as usize / 2;
                            half_bytes_fragment(
                                (line as *const u16).add(part as usize + q * 8),
                                pitch,
                            )
                        } else {
                            let pitch = run_bytes as usize / 4;
                            weight_fragment((line as *const u32).add(part as usize + q * 8), pitch)
                        };
                    }
                    let mut sums = [[[0.0f32; 4]; 4]; 2];
                    #[unroll]
                    for turn in 0..4usize {
                        let d = 3 - turn;
                        if d < DIGITS {
                            #[unroll]
                            for q in 0..2usize {
                                #[unroll]
                                for j in 0..4usize {
                                    if d + 1 < DIGITS {
                                        #[unroll]
                                        for r in 0..4usize {
                                            sums[q][j][r] *= 1.0 / FINER;
                                        }
                                    }
                                    sums[q][j] = mma_m16n8k32_fp8_f32_e4m3_e4m3(
                                        sums[q][j], a[q], b[d][q][j],
                                    );
                                }
                            }
                        }
                    }
                    #[unroll]
                    for j in 0..4usize {
                        #[unroll]
                        for r in 0..4usize {
                            let k = i * 2 + r / 2;
                            c[i][j][r] +=
                                sums[0][j][r] * factors[0][k] + sums[1][j][r] * factors[1][k];
                        }
                    }
                }
                step += 1;
            }
            #[unroll]
            for j in 0..4usize {
                #[unroll]
                for r in 0..2usize {
                    let token = first_token + warp_column + j as u32 * 8 + part * 2 + r as u32;
                    if token < tokens {
                        let top = if tops.is_null() {
                            1.0
                        } else {
                            tops.add(source_row(token)).read()
                        };
                        #[unroll]
                        for i in 0..8usize {
                            let line = if HALF == TURNED {
                                (tile + side_line + group * 8) as usize + i
                            } else {
                                (tile + side_line + group) as usize + i * 8
                            };
                            let v = c[i / 2][j][i % 2 * 2 + r] * top;
                            if FINISH == BEND {
                                let to = token as usize * DIGITS * rows as usize + line;
                                spread(bent.add(to), rows as usize, DIGITS as u32, relu2(v));
                            } else {
                                let p = y.add(token as usize * rows as usize + line);
                                p.write(if FINISH == ADD { p.read() + v } else { v });
                            }
                        }
                    }
                }
            }
        }
    }
}
