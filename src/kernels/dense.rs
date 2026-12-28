use super::{
    ADD, BEND, BLOCK, GAP, GATE, MAX_COLS, NORM, PICK, PLAIN, SILU, TILE_ROWS, WARP_TOKENS, WARPS,
    dot, input, read_scales, read_words, relu2, rms_scale, warp_best, warp_sum, weight_fragment,
};
use crate::format::{Core, Format, SCALE_GROUP};
use cuda_device::async_copy::{
    cp_async_cg_16, cp_async_commit_group, cp_async_wait_all, cp_async_wait_group,
};
use cuda_device::{DynamicSharedArray, SharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

#[cuda_module]
pub mod gpu {
    use super::*;

    #[inline(always)]
    unsafe fn finished(p: *const f32, sum: f32, finish: u32) -> f32 {
        if finish == ADD {
            unsafe { p.read() + sum }
        } else if finish == BEND {
            relu2(sum)
        } else {
            sum
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(512)]
    pub unsafe fn gemv<F: Format, const TILED: bool, const VECTORS: usize>(
        w: *const u64,
        scales: *const u8,
        x: *const f32,
        norm: *const f32,
        y: *mut f32,
        cols: u32,
        mode: u32,
        finish: u32,
        eps: f32,
        lines: *const u32,
        tokens: u32,
    ) {
        static mut X: SharedArray<f32, MAX_COLS> = SharedArray::UNINIT;
        static mut S: SharedArray<f32, 8> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x();
        let lane = warp::lane_id();
        unsafe {
            let vector = SharedArray::as_raw_mut_ptr(&raw mut X);
            let per_word = F::PER_WORD as usize;
            let words = cols / F::PER_WORD;
            let row = (thread::blockIdx_x() * WARPS + tid / 32) as usize;
            let wanted = if lines.is_null() {
                row as u32
            } else {
                lines.add(row).read()
            };
            let line = if wanted == u32::MAX {
                0
            } else {
                wanted as usize
            };
            let first = line * cols as usize;
            let base = w.add(first / per_word);
            let step = if F::PACKING >= 4 { 32 } else { 128 };
            let fetch = |at: u32| {
                let p = base.add(at as usize);
                let i = first + at as usize * per_word;
                if F::PACKING >= 4 {
                    let scale = F::scale(scales, i / SCALE_GROUP);
                    ([p.read(), 0, 0, 0], [scale, 0., 0., 0.])
                } else {
                    let full = at + 64 < words;
                    (read_words(p, full), read_scales::<F>(scales, i, full))
                }
            };
            let (mut words_ahead, mut scales_ahead) = fetch(lane);
            let tile = MAX_COLS / VECTORS;
            let token = thread::blockIdx_y() as usize * VECTORS;
            let stride = cols as usize * if mode == SILU { 2 } else { 1 };
            let source = |j: usize| x.add((token + j).min(tokens as usize - 1) * stride);
            let mut factors = [1.0f32; VECTORS];
            if mode == NORM {
                let mut j = 0;
                while j < VECTORS {
                    if j > 0 {
                        thread::sync_threads();
                    }
                    factors[j] = rms_scale(
                        source(j),
                        cols,
                        eps,
                        SharedArray::as_raw_mut_ptr(&raw mut S),
                    );
                    j += 1;
                }
            }
            let mut sums = [0.0f32; VECTORS];
            let mut start = 0;
            loop {
                let width = if TILED {
                    (cols - start).min(tile as u32)
                } else {
                    cols
                };
                let mut i = tid;
                while i < width {
                    let mut j = 0;
                    while j < VECTORS {
                        vector.add(j * tile + i as usize).write(input(
                            source(j),
                            norm,
                            start + i,
                            cols,
                            mode,
                            factors[j],
                        ));
                        j += 1;
                    }
                    i += BLOCK;
                }
                thread::sync_threads();
                let count = width / F::PER_WORD;
                let mut at = lane;
                while at < count {
                    let (word, scale) = (words_ahead, scales_ahead);
                    let next = start / F::PER_WORD + at + step;
                    if next < words {
                        (words_ahead, scales_ahead) = fetch(next);
                    }
                    let mut j = 0;
                    while j < VECTORS {
                        let v = vector.add(j * tile + at as usize * per_word);
                        let mut sum = sums[j];
                        sum = dot::<F>(word[0], v, scale[0], sum);
                        if F::PACKING < 4 {
                            sum = dot::<F>(word[1], v.add(32 * per_word), scale[1], sum);
                            if at + 64 < count {
                                sum = dot::<F>(word[2], v.add(64 * per_word), scale[2], sum);
                                sum = dot::<F>(word[3], v.add(96 * per_word), scale[3], sum);
                            }
                        }
                        sums[j] = sum;
                        j += 1;
                    }
                    at += step;
                }
                start += width;
                if !TILED || start == cols {
                    break;
                }
                thread::sync_threads();
            }
            let mut j = 0;
            while j < VECTORS {
                let sum = warp_sum(sums[j]);
                if lane == 0 && token + j < tokens as usize {
                    let p = y.add((token + j) * (thread::gridDim_x() * WARPS) as usize + row);
                    p.write(if wanted == u32::MAX {
                        f32::MIN
                    } else {
                        finished(p, sum, finish)
                    });
                }
                j += 1;
            }
        }
    }

    #[inline(always)]
    unsafe fn split_row<C: Core, const MODE: u32>(
        x: *const f32,
        norm: *const f32,
        high: *mut u16,
        low: *mut u16,
        n: u32,
        scale: f32,
    ) {
        let row = thread::blockIdx_x() as usize * n as usize;
        unsafe {
            let x = x.add(row);
            let mut i = thread::threadIdx_x();
            while i < n {
                let (a, b) = C::split(input(x, norm, i, n, MODE, scale));
                high.add(row + i as usize).write(a);
                low.add(row + i as usize).write(b);
                i += BLOCK;
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn split_input<C: Core>(x: *const f32, high: *mut u16, low: *mut u16, n: u32) {
        unsafe { split_row::<C, PLAIN>(x, core::ptr::null(), high, low, n, 1.0) }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn normalize<C: Core>(
        x: *const f32,
        norm: *const f32,
        high: *mut u16,
        low: *mut u16,
        n: u32,
        eps: f32,
    ) {
        static mut S: SharedArray<f32, 8> = SharedArray::UNINIT;
        let row = thread::blockIdx_x() as usize * n as usize;
        unsafe {
            let sums = SharedArray::as_raw_mut_ptr(&raw mut S);
            let scale = rms_scale(x.add(row), n, eps, sums);
            split_row::<C, NORM>(x, norm, high, low, n, scale);
        }
    }

    #[inline(always)]
    unsafe fn input_fragment(x: *const u32) -> [u32; 2] {
        unsafe { [x.read(), x.add(4).read()] }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn gemm<
        F: Format,
        const COLUMNS: u32,
        const STAGES: u32,
        const LINE: u32,
        const RUN: u32,
        const FINISH: u32,
        const SPLIT: bool,
    >(
        w: *const u8,
        scales: *const u8,
        high: *const u8,
        low: *const u8,
        y: *mut f32,
        gated_high: *mut u16,
        gated_low: *mut u16,
        rows: u32,
        cols: u32,
        stride: u32,
        tokens: u32,
    ) {
        let tid = thread::threadIdx_x();
        let lane = warp::lane_id();
        let warp_id = tid / 32;
        let (group, part) = (lane / 4, lane % 4);
        let threads = 2 * COLUMNS * 32;
        let block_tokens = COLUMNS * WARP_TOKENS;
        let half = TILE_ROWS / 2;
        let steps = cols * 2 / LINE;
        let copies = LINE / 16;
        let words = (LINE + GAP) as usize / 4;
        let codes_line = LINE / F::PACKING;
        let span = RUN / codes_line;
        let line_bytes = LINE + GAP;
        let run_bytes = if F::SCALED { RUN } else { RUN + GAP };
        let stage_bytes = 2 * block_tokens * line_bytes;
        let weight_bytes = (cols * 2 / F::PACKING) as usize;
        let input_bytes = stride as usize * 2;
        let stages = DynamicSharedArray::<u8, 16>::get_raw();
        unsafe {
            let column = thread::blockIdx_z() * thread::gridDim_x() + thread::blockIdx_x();
            let first_token = column * block_tokens;
            let tile = thread::blockIdx_y() * TILE_ROWS;
            if first_token >= tokens {
                return;
            }
            let codes = stages.add((STAGES * stage_bytes) as usize);
            let unpacked = codes.add((2 * TILE_ROWS * run_bytes) as usize) as *mut u32;
            let weight_row = |line: u32| {
                if FINISH != GATE {
                    tile + line
                } else if line < half {
                    tile / 2 + line
                } else {
                    rows / 2 + tile / 2 + line - half
                }
            };
            let fetch_run = |run: u32| {
                if run * span < steps {
                    let target = codes.add((run % 2 * TILE_ROWS * run_bytes) as usize);
                    let mut i = tid;
                    while i < TILE_ROWS * RUN / 16 {
                        let (line, column) = (i / (RUN / 16), i % (RUN / 16) * 16);
                        let row = w.add(weight_row(line) as usize * weight_bytes);
                        let source = row.add((run * RUN + column) as usize);
                        let target = target.add((line * run_bytes + column) as usize);
                        cp_async_cg_16(target as *mut u32, source as *const u32);
                        i += threads;
                    }
                }
            };
            let fetch = |step: u32| {
                let stage = stages.add((step % STAGES * stage_bytes) as usize);
                let mut i = tid;
                while i < (if SPLIT { 2 } else { 1 }) * block_tokens * copies {
                    let (line, column) = (i / copies, i % copies * 16);
                    let line_offset = line * line_bytes;
                    let row = if line < block_tokens {
                        high.add((first_token + line) as usize * input_bytes)
                    } else {
                        low.add((first_token + line - block_tokens) as usize * input_bytes)
                    };
                    let source = row.add((step * LINE + column) as usize);
                    let target = stage.add((line_offset + column) as usize);
                    cp_async_cg_16(target as *mut u32, source as *const u32);
                    i += threads;
                }
                cp_async_commit_group();
            };
            let unpack = |step: u32| {
                let run =
                    codes.add((step / span % 2 * TILE_ROWS * run_bytes) as usize) as *const u32;
                let held = codes_line / 4;
                let mut n = tid;
                while n < TILE_ROWS * held {
                    let at = n / held * (RUN / 4) + step % span * held + n % held;
                    let word = run.add(at as usize).read();
                    let place = (n / held * line_bytes + n % held * 4 * F::PACKING) as usize / 4;
                    let value = |i: u32| F::pack(F::value(word as u64, i)) as u64;
                    let four =
                        |i| value(i) | value(i + 1) << 16 | value(i + 2) << 32 | value(i + 3) << 48;
                    let out = unpacked.add(place) as *mut u64;
                    out.write(four(0));
                    if F::PACKING >= 4 {
                        out.add(1).write(four(4));
                    }
                    if F::PACKING == 8 {
                        out.add(2).write(four(8));
                        out.add(3).write(four(12));
                    }
                    n += threads;
                }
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
            let (side_line, near, far) = if FINISH == GATE {
                (side * 32, 16, half)
            } else {
                (side * half, 16, 32)
            };
            let offset = |i: usize| i % 2 * near as usize + i / 2 * far as usize;
            let read_rows = |step: u32| {
                let mut found = [1.0f32; 8];
                if F::SCALED && step < steps {
                    #[unroll]
                    for k in 0..8usize {
                        let line = offset(k / 2) + k % 2 * 8;
                        let row = weight_row(side_line + group + line as u32) as usize;
                        let at = row * cols as usize + (step * LINE / 2) as usize;
                        found[k] = F::scale(scales, at / SCALE_GROUP);
                    }
                }
                found
            };
            let mut row_scales = read_rows(0);
            let mut c = [[[0.0f32; 4]; 4]; 4];
            let mut step = 0;
            while step < steps {
                if step + STAGES - 1 < steps {
                    thread::sync_threads();
                    if step > 0 && step % span == 0 {
                        fetch_run(step / span + 1);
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
                if F::SCALED {
                    unpack(step);
                    thread::sync_threads();
                }
                let inputs = stages.add((step % STAGES * stage_bytes) as usize) as *const u32;
                let (tiles, pitch) = if F::SCALED {
                    (unpacked as *const u32, words)
                } else {
                    let at = step / span % 2 * TILE_ROWS * run_bytes + step % span * LINE;
                    (codes.add(at as usize) as *const u32, run_bytes as usize / 4)
                };
                let weights = tiles.add((side_line + group) as usize * pitch + part as usize);
                let highs = inputs.add((warp_column + group) as usize * words + part as usize);
                let lows = highs.add(block_tokens as usize * words);
                let now = row_scales;
                row_scales = read_rows(step + 1);
                let mut b = [[[0u32; 2]; 4]; 2];
                let mut d = [[[0u32; 2]; 4]; 2];
                #[unroll]
                for q in 0..2usize {
                    #[unroll]
                    for j in 0..4usize {
                        if q as u32 * 32 < LINE {
                            b[q][j] = input_fragment(highs.add(q * 8 + j * 8 * words));
                            if SPLIT {
                                d[q][j] = input_fragment(lows.add(q * 8 + j * 8 * words));
                            }
                        }
                    }
                }
                #[unroll]
                for i in 0..4usize {
                    let row = weights.add(offset(i) * pitch);
                    let first = weight_fragment(row, pitch);
                    let second = if LINE > 32 {
                        weight_fragment(row.add(8), pitch)
                    } else {
                        first
                    };
                    #[unroll]
                    for j in 0..4usize {
                        if first_token + warp_column + j as u32 * 8 < tokens {
                            let mut sum = if F::SCALED { [0.0f32; 4] } else { c[i][j] };
                            sum = F::Core::mma(sum, first, b[0][j]);
                            if SPLIT {
                                sum = F::Core::mma(sum, first, d[0][j]);
                            }
                            if LINE > 32 {
                                sum = F::Core::mma(sum, second, b[1][j]);
                                if SPLIT {
                                    sum = F::Core::mma(sum, second, d[1][j]);
                                }
                            }
                            if F::SCALED {
                                #[unroll]
                                for r in 0..4usize {
                                    c[i][j][r] += sum[r] * now[i * 2 + r / 2];
                                }
                            } else {
                                c[i][j] = sum;
                            }
                        }
                    }
                }
                step += 1;
            }
            #[unroll]
            for j in 0..4usize {
                #[unroll]
                for r in 0..4usize {
                    let token = first_token + warp_column + j as u32 * 8 + part * 2 + r as u32 % 2;
                    if token < tokens {
                        let below = group + r as u32 / 2 * 8;
                        if FINISH == GATE {
                            let line = token as usize * (rows / 2) as usize
                                + (tile / 2 + side_line + below) as usize;
                            #[unroll]
                            for i in 0..2usize {
                                let gate = c[i][j][r];
                                let (a, b) =
                                    F::Core::split(gate / (1.0 + (-gate).exp()) * c[i + 2][j][r]);
                                gated_high.add(line + i * 16).write(a);
                                if SPLIT {
                                    gated_low.add(line + i * 16).write(b);
                                }
                            }
                        } else {
                            let line = y.add(
                                token as usize * rows as usize
                                    + (tile + side_line + below) as usize,
                            );
                            #[unroll]
                            for i in 0..4usize {
                                let p = line.add(i * 16);
                                let v = c[i][j][r];
                                p.write(if FINISH == ADD { p.read() + v } else { v });
                            }
                        }
                    }
                }
            }
        }
    }

    #[kernel(unchecked_indexing)]
    pub unsafe fn embed<F: Format>(
        table: *const u64,
        scales: *const u8,
        ids: *const u32,
        out: *mut f32,
        n: u32,
    ) {
        let blocks = n / BLOCK;
        let token = (thread::blockIdx_x() / blocks) as usize;
        let i = (thread::blockIdx_x() % blocks * BLOCK + thread::threadIdx_x()) as usize;
        let per_word = F::PER_WORD as usize;
        unsafe {
            let at = ids.add(token).read() as usize * n as usize + i;
            let v = F::value(table.add(at / per_word).read(), (at % per_word) as u32);
            out.add(token * n as usize + i)
                .write(v * F::scale(scales, at / SCALE_GROUP));
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(32)]
    pub unsafe fn pick(logits: *const f32, n: u32, best: *mut u32) {
        let lane = warp::lane_id();
        let block = thread::blockIdx_x();
        unsafe {
            let mut v = f32::MIN;
            let mut k = u32::MAX;
            let mut i = block * PICK + lane;
            let end = ((block + 1) * PICK).min(n);
            while i < end {
                let l = logits.add(i as usize).read();
                if l > v {
                    v = l;
                    k = i;
                }
                i += 32;
            }
            let (v, k) = warp_best(v, k);
            if lane == 0 {
                let p = best.add(block as usize * 2);
                p.write(v.to_bits());
                p.add(1).write(k);
            }
        }
    }
}
