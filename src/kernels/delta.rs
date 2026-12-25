use super::{
    BLOCK, Four, ROUND, ROW_WORDS, Two, TwoWords, block_max, dot4, fold, round_twice, row_of,
    sigmoid, spread, sum8, warp_sum,
};
use crate::format::{Brain, Core, power_scale};
use cuda_device::async_copy::{
    cp_async_ca_4, cp_async_cg_16, cp_async_commit_group, cp_async_wait_all,
};
use cuda_device::convert::cvt_bf16x2_f32;
use cuda_device::float::{ex2_approx_ftz_f32, rcp_approx_ftz_f32, rsqrt_approx_ftz_f32};
use cuda_device::wmma::{ldmatrix_x4, ldmatrix_x4_trans, mma_m16n8k16_f32_bf16};
use cuda_device::{DynamicSharedArray, SharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

pub const KEY: usize = 128;
pub const VALUE: usize = 64;
pub const ROUNDS: usize = 3;
pub const HISTORY: u32 = 3;
pub const RING: u32 = 16;
pub const BATCH: usize = 8;
const _: () = assert!(RING as usize >= ROUND + HISTORY as usize);
pub const MIXED: usize = 4 * KEY + 3 * 32;
pub const HELD: usize = MIXED + 32;
pub const BATCH_BYTES: usize = 4 * (2 * BATCH * HELD + BATCH * MIXED + 4 * MIXED + 8 * BATCH);
pub const STEPS: usize = 16;
pub const COLUMNS: usize = 4 * STEPS;
pub const KEY_PITCH: usize = 2 * KEY + 16;
pub const FINE_PITCH: usize = 2 * COLUMNS + 16;
pub const CORNER_PITCH: usize = 48;
pub const SCAN_BYTES: usize = (COLUMNS + 32) * KEY_PITCH
    + (32 + COLUMNS + 32) * FINE_PITCH
    + (COLUMNS + 128) * CORNER_PITCH
    + 4 * (COLUMNS + STEPS * (3 * 32 + 32 + STEPS + 1 + 4));
pub const LOG: usize = 16;
pub const NOTE: usize = 640;

#[inline(always)]
pub unsafe fn lanes(p: *const f32) -> [f32; 4] {
    unsafe {
        let p = p.add(warp::lane_id() as usize);
        [
            p.read(),
            p.add(32).read(),
            p.add(64).read(),
            p.add(96).read(),
        ]
    }
}

#[inline(always)]
pub fn against(row: [f32; 4], key: [f32; 4]) -> f32 {
    warp_sum(dot4(row, key))
}

#[inline(always)]
pub fn unit(v: [f32; 4]) -> [f32; 4] {
    let scale = 1.0 / (against(v, v) + 1e-6).sqrt();
    [v[0] * scale, v[1] * scale, v[2] * scale, v[3] * scale]
}

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    pub unsafe fn convolve(
        input: *const f32,
        stride: u32,
        history: *mut f32,
        weights: *const f32,
        out: *mut f32,
        channels: u32,
        table: *const u32,
    ) {
        let i = (thread::blockIdx_x() * BLOCK + thread::threadIdx_x()) as usize;
        let token = thread::blockIdx_y();
        unsafe {
            let seen = |token: u32| input.add(token as usize * stride as usize + i).read();
            let (first, place, agent) = row_of(table, token, 0);
            let ring = agent * RING as usize;
            let slot = |at: u32| history.add((ring + (at % RING) as usize) * channels as usize + i);
            let v = seen(token);
            let w = weights.add(4 * i);
            let mut sum = v * w.add(3).read();
            let mut age = 0;
            while age < HISTORY {
                let past = if token + age >= first + HISTORY {
                    seen(token + age - HISTORY)
                } else {
                    slot(place + age + RING - HISTORY).read()
                };
                sum += past * w.add(age as usize).read();
                age += 1;
            }
            slot(place).write(v);
            out.add(token as usize * channels as usize + i)
                .write(sum * sigmoid(sum));
        }
    }

    #[kernel(unchecked_indexing)]
    pub unsafe fn remember(
        input: *const f32,
        is_lean: u32,
        stride: u32,
        history: *mut f32,
        first: u32,
        before: u32,
        channels: u32,
    ) {
        let i = (thread::blockIdx_x() * BLOCK + thread::threadIdx_x()) as usize;
        let token = first + thread::blockIdx_y();
        unsafe {
            let at = token as usize * stride as usize + i;
            let v = if is_lean != 0 {
                Brain::widen((input as *const u16).add(at).read())
            } else {
                input.add(at).read()
            };
            let slot = (before + token) % RING * channels;
            history.add(slot as usize + i).write(v);
        }
    }

    #[inline(always)]
    unsafe fn eight(p: *const f32) -> [f32; 8] {
        unsafe {
            [
                p.read(),
                p.add(1).read(),
                p.add(2).read(),
                p.add(3).read(),
                p.add(4).read(),
                p.add(5).read(),
                p.add(6).read(),
                p.add(7).read(),
            ]
        }
    }

    #[derive(Clone, Copy)]
    struct Input {
        query: [f32; 4],
        keys: [[f32; 4]; 3],
        values: [[f32; 8]; 3],
        gate: [f32; 8],
        pace: f32,
        shares: [f32; 3],
    }

    #[derive(Clone, Copy)]
    struct Mixed {
        channels: *const f32,
        gates: *const f32,
        rates: *const f32,
        rates_apart: usize,
        heads: usize,
        head: usize,
        warp: usize,
    }

    #[inline(always)]
    unsafe fn read_input(m: Mixed, row: usize) -> Input {
        let (heads, head, rest) = (m.heads, m.head, m.warp * 8);
        let channels = heads * ((1 + ROUNDS) * KEY + ROUNDS * VALUE);
        unsafe {
            let mixed = m.channels.add(row * channels);
            let gate = m
                .gates
                .add(row * (channels + heads * VALUE) + head * VALUE + rest);
            let rates = m.rates.add(row * m.rates_apart);
            let keys = mixed.add((heads + head * ROUNDS) * KEY);
            let values = mixed.add(heads * (1 + ROUNDS) * KEY + head * ROUNDS * VALUE + rest);
            let shares = rates.add(heads + head * ROUNDS);
            Input {
                query: lanes(mixed.add(head * KEY)),
                keys: [lanes(keys), lanes(keys.add(KEY)), lanes(keys.add(2 * KEY))],
                values: [
                    eight(values),
                    eight(values.add(VALUE)),
                    eight(values.add(2 * VALUE)),
                ],
                gate: eight(gate),
                pace: rates.add(head).read(),
                shares: [shares.read(), shares.add(1).read(), shares.add(2).read()],
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn delta_crowd(
        mixed: *const f32,
        gates: *const f32,
        rates: *const f32,
        rates_apart: u32,
        speed: *const f32,
        bias: *const f32,
        norm: *const f32,
        states: *mut f32,
        logs: *mut f32,
        groups: *const u32,
        out: *mut f32,
        heads: u32,
        slots: u32,
        eps: f32,
    ) {
        static mut S: SharedArray<f32, 8> = SharedArray::UNINIT;
        let (heads, head) = (heads as usize, thread::blockIdx_x() as usize);
        let lane = warp::lane_id() as usize;
        let warp = (thread::threadIdx_x() / 32) as usize;
        let rates_apart = rates_apart as usize;
        let mixed = Mixed {
            channels: mixed,
            gates,
            rates,
            rates_apart,
            heads,
            head,
            warp,
        };
        unsafe {
            let sums = SharedArray::as_raw_mut_ptr(&raw mut S);
            let group = groups.add(thread::blockIdx_y() as usize * ROW_WORDS);
            let (agent, first) = (group.read() as usize, group.add(1).read() as usize);
            let (tokens, plan) = (group.add(2).read() as usize, group.add(3).read() as usize);
            let (slot, start) = (plan & 15, plan >> 4 & 15);
            let (replays, keep) = (plan >> 8 & 15, plan >> 12 & 1);
            let place = (agent * slots as usize + slot) * heads + head;
            let state = states.add((place * VALUE + warp * 8) * KEY + lane);
            let logs = logs.add((agent * LOG * heads + head) * NOTE);
            let note = |n: usize| logs.add((start + n) % LOG * heads * NOTE);
            let mut rows = [[0.0f32; 4]; 8];
            #[unroll]
            for r in 0..8usize {
                #[unroll]
                for c in 0..4usize {
                    rows[r][c] = state.add(r * KEY + c * 32).read();
                }
            }
            let (speed, bias) = (speed.add(head).read(), bias.add(head).read());
            let mut n = 0;
            while n < replays {
                let note = note(n);
                let fade = note.add(NOTE - 1).read();
                let mut keys = [[0.0f32; 4]; 3];
                let mut missing = [[0.0f32; 8]; 3];
                #[unroll]
                for round in 0..3usize {
                    keys[round] = lanes(note.add(round * KEY));
                    missing[round] = eight(note.add(3 * KEY + round * VALUE + warp * 8));
                }
                #[unroll]
                for r in 0..8usize {
                    #[unroll]
                    for c in 0..4usize {
                        rows[r][c] *= fade;
                    }
                }
                #[unroll]
                for round in 0..3usize {
                    #[unroll]
                    for r in 0..8usize {
                        #[unroll]
                        for c in 0..4usize {
                            rows[r][c] = missing[round][r].mul_add(keys[round][c], rows[r][c]);
                        }
                    }
                }
                n += 1;
            }
            if keep != 0 {
                #[unroll]
                for r in 0..8usize {
                    #[unroll]
                    for c in 0..4usize {
                        state.add(r * KEY + c * 32).write(rows[r][c]);
                    }
                }
            }
            let mut token = 0;
            while token < tokens {
                let row = first + token;
                let note = note(replays + token);
                let now = read_input(mixed, row);
                let fade = (speed * (1.0 + (now.pace + bias).exp()).ln()).exp();
                #[unroll]
                for r in 0..8usize {
                    #[unroll]
                    for c in 0..4usize {
                        rows[r][c] *= fade;
                    }
                }
                #[unroll]
                for round in 0..3usize {
                    let key = unit(now.keys[round]);
                    let share = sigmoid(now.shares[round]);
                    if warp == 0 {
                        #[unroll]
                        for c in 0..4usize {
                            note.add(round * KEY + c * 32 + lane).write(key[c]);
                        }
                    }
                    #[unroll]
                    for r in 0..8usize {
                        let missing = share * (now.values[round][r] - against(rows[r], key));
                        if lane == r {
                            note.add(3 * KEY + round * VALUE + warp * 8 + r)
                                .write(missing);
                        }
                        #[unroll]
                        for c in 0..4usize {
                            rows[r][c] = missing.mul_add(key[c], rows[r][c]);
                        }
                    }
                }
                if warp == 0 && lane == 0 {
                    note.add(NOTE - 1).write(fade);
                }
                let query = unit(now.query);
                let mut square = 0.0f32;
                let mut mine = 0.0f32;
                #[unroll]
                for r in 0..8usize {
                    let open = now.gate[r];
                    let v = against(rows[r], query) * (1.0 / 11.313_708_5) * open * sigmoid(open);
                    square += v * v;
                    if r == lane {
                        mine = v;
                    }
                }
                if lane == 0 {
                    sums.add(warp).write(square);
                }
                thread::sync_threads();
                let scale = 1.0 / (sum8(sums, 1) / VALUE as f32 + eps).sqrt();
                if lane < 8 {
                    let at = head * VALUE + warp * 8 + lane;
                    out.add(row * heads * VALUE + at)
                        .write(mine * scale * norm.add(at).read());
                }
                thread::sync_threads();
                token += 1;
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn delta_many(
        wide: *const f32,
        stride: u32,
        history: *const f32,
        convolution: *const f32,
        rates: *const f32,
        rates_apart: u32,
        speed: *const f32,
        bias: *const f32,
        state: *mut f32,
        from: u32,
        out: *mut f32,
        heads: u32,
        tokens: u32,
        before: u32,
    ) {
        let (heads, tokens) = (heads as usize, tokens as usize);
        let head = thread::blockIdx_x() as usize / 2;
        let half = thread::blockIdx_x() as usize % 2;
        let tid = thread::threadIdx_x() as usize;
        let (warp, lane) = (tid / 32, tid % 32);
        let channels = heads * ((1 + ROUNDS) * KEY + ROUNDS * VALUE);
        let shared = DynamicSharedArray::<u8, 16>::get_raw() as *mut f32;
        unsafe {
            let ring = shared;
            let mixed = ring.add(2 * BATCH * HELD);
            let weights = mixed.add(BATCH * MIXED);
            let paces = weights.add(4 * MIXED);
            let source = |i: usize| {
                if i < KEY {
                    head * KEY + i
                } else if i < 4 * KEY {
                    (heads + head * ROUNDS) * KEY + i - KEY
                } else if i < MIXED {
                    let i = i - 4 * KEY;
                    heads * 4 * KEY + (head * ROUNDS + i / 32) * VALUE + half * 32 + i % 32
                } else {
                    channels + head * VALUE + half * 32 + i - MIXED
                }
            };
            let fetch = |batch: usize| {
                let mut n = tid;
                while n < BATCH * HELD / 4 {
                    let (token, i) = (batch * BATCH + n / (HELD / 4), n % (HELD / 4) * 4);
                    if token < tokens {
                        let from = wide.add(token * stride as usize + source(i));
                        let to = ring.add(token % (2 * BATCH) * HELD + i);
                        cp_async_cg_16(to as *mut u32, from as *const u32);
                    }
                    n += BLOCK as usize;
                }
                if tid < 4 * BATCH {
                    let (token, i) = (batch * BATCH + tid / 4, tid % 4);
                    if token < tokens {
                        let row = rates.add(token * rates_apart as usize);
                        let from = if i == 0 {
                            row.add(head)
                        } else {
                            row.add(heads + head * ROUNDS + i - 1)
                        };
                        let to = paces.add(token % (2 * BATCH) * 4 + i);
                        cp_async_ca_4(to as *mut u32, from as *const u32);
                    }
                }
                cp_async_commit_group();
            };
            let mut i = tid;
            while i < MIXED {
                let four = (convolution.add(4 * source(i)) as *const Four).read();
                (weights.add(4 * i) as *mut Four).write(four);
                #[unroll]
                for age in 0..3usize {
                    let at = (before as usize + RING as usize + age - 3) % RING as usize;
                    let past = history.add(at * channels + source(i)).read();
                    ring.add((2 * BATCH + age - 3) * HELD + i).write(past);
                }
                i += BLOCK as usize;
            }
            fetch(0);
            let state = |slot: usize| {
                let first = (slot * heads + head) * VALUE + half * 32 + warp * 4;
                state.add(first * KEY + lane)
            };
            let old = state(from as usize);
            let mut rows = [[0.0f32; 4]; 4];
            #[unroll]
            for r in 0..4usize {
                #[unroll]
                for c in 0..4usize {
                    rows[r][c] = old.add(r * KEY + c * 32).read();
                }
            }
            let (speed, bias) = (speed.add(head).read(), bias.add(head).read());
            let mut batch = 0;
            while batch * BATCH < tokens {
                cp_async_wait_all();
                thread::sync_threads();
                let mut n = tid;
                while n < BATCH * MIXED {
                    let (token, i) = (n / MIXED, n % MIXED);
                    let at = batch * BATCH + token + 2 * BATCH;
                    let raw = |age: usize| ring.add((at + age - 3) % (2 * BATCH) * HELD + i).read();
                    let w = (weights.add(4 * i) as *const Four).read().0;
                    let sum = raw(3) * w[3] + raw(0) * w[0] + raw(1) * w[1] + raw(2) * w[2];
                    mixed.add(n).write(sum * sigmoid(sum));
                    n += BLOCK as usize;
                }
                thread::sync_threads();
                let slots = batch % 2 * BATCH;
                let mut gates = [[0.0f32; 4]; 8];
                let mut scalars = [[0.0f32; 4]; 8];
                #[unroll]
                for t in 0..8usize {
                    let at = (slots + t) * HELD + MIXED + warp * 4;
                    gates[t] = (ring.add(at) as *const Four).read().0;
                    scalars[t] = (paces.add((slots + t) * 4) as *const Four).read().0;
                }
                thread::sync_threads();
                if (batch + 1) * BATCH < tokens {
                    fetch(batch + 1);
                }
                let mut part = 0;
                while part < 2 {
                    let first = part * 4;
                    let mut keys = [[[0.0f32; 4]; 4]; 4];
                    let mut values = [[[0.0f32; 4]; 3]; 4];
                    let mut fades = [1.0f32; 4];
                    let mut shares = [[0.0f32; 3]; 4];
                    #[unroll]
                    for t in 0..4usize {
                        let valid = batch * BATCH + first + t < tokens;
                        let now = mixed.add((first + t) * MIXED);
                        #[unroll]
                        for k in 0..4usize {
                            let key = lanes(now.add(k * KEY));
                            #[unroll]
                            for c in 0..4usize {
                                keys[t][k][c] = if valid { key[c] } else { 0.0 };
                            }
                        }
                        #[unroll]
                        for k in 0..3usize {
                            let found = (now.add(4 * KEY + k * 32 + warp * 4) as *const Four)
                                .read()
                                .0;
                            #[unroll]
                            for r in 0..4usize {
                                values[t][k][r] = if valid { found[r] } else { 0.0 };
                            }
                        }
                        let scalar = if part == 0 {
                            scalars[t]
                        } else {
                            scalars[t + 4]
                        };
                        let fade = (speed * (1.0 + (scalar[0] + bias).exp()).ln()).exp();
                        fades[t] = if valid { fade } else { 1.0 };
                        #[unroll]
                        for k in 0..3usize {
                            shares[t][k] = if valid { sigmoid(scalar[1 + k]) } else { 0.0 };
                        }
                    }
                    let mut scales = [[0.0f32; 4]; 4];
                    #[unroll]
                    for t in 0..4usize {
                        #[unroll]
                        for k in 0..4usize {
                            scales[t][k] = 1.0 / (against(keys[t][k], keys[t][k]) + 1e-6).sqrt();
                        }
                    }
                    let mut found = [[0.0f32; 4]; 4];
                    #[unroll]
                    for t in 0..4usize {
                        #[unroll]
                        for r in 0..4usize {
                            #[unroll]
                            for c in 0..4usize {
                                rows[r][c] *= fades[t];
                            }
                        }
                        #[unroll]
                        for round in 0..3usize {
                            let mut key = keys[t][1 + round];
                            #[unroll]
                            for c in 0..4usize {
                                key[c] *= scales[t][1 + round];
                            }
                            #[unroll]
                            for r in 0..4usize {
                                let missing = shares[t][round]
                                    * (values[t][round][r] - against(rows[r], key));
                                #[unroll]
                                for c in 0..4usize {
                                    rows[r][c] += missing * key[c];
                                }
                            }
                        }
                        #[unroll]
                        for r in 0..4usize {
                            let open = if part == 0 {
                                gates[t][r]
                            } else {
                                gates[t + 4][r]
                            };
                            let seen = against(rows[r], keys[t][0]) * scales[t][0];
                            found[t][r] = seen * (1.0 / 11.313_708_5) * open * sigmoid(open);
                        }
                    }
                    if lane == 0 {
                        #[unroll]
                        for t in 0..4usize {
                            let token = batch * BATCH + first + t;
                            if token < tokens {
                                let at = (token * heads + head) * VALUE + half * 32 + warp * 4;
                                (out.add(at) as *mut Four).write(Four(found[t]));
                            }
                        }
                    }
                    part += 1;
                }
                batch += 1;
            }
            let new = state(0);
            #[unroll]
            for r in 0..4usize {
                #[unroll]
                for c in 0..4usize {
                    new.add(r * KEY + c * 32).write(rows[r][c]);
                }
            }
        }
    }

    #[inline(always)]
    fn bend(v: f32) -> f32 {
        v * rcp_approx_ftz_f32(1.0 + ex2_approx_ftz_f32(v * -core::f32::consts::LOG2_E))
    }

    #[inline(always)]
    fn lean_pair(a: f32, b: f32) -> u32 {
        cvt_bf16x2_f32(a, b)
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn scan_tiles(
        wide: *const f32,
        stride: u32,
        history: *const f32,
        convolution: *const f32,
        rates: *const f32,
        rates_apart: u32,
        speed: *const f32,
        bias: *const f32,
        state: *mut f32,
        from: u32,
        out: *mut f32,
        heads: u32,
        tokens: u32,
        before: u32,
    ) {
        let (heads, tokens) = (heads as usize, tokens as usize);
        let head = thread::blockIdx_x() as usize / 2;
        let half = thread::blockIdx_x() as usize % 2;
        let tid = thread::threadIdx_x() as usize;
        let (warp, lane) = (tid / 32, tid % 32);
        let (group, part) = (lane / 4, lane % 4);
        let channels = heads * ((1 + ROUNDS) * KEY + ROUNDS * VALUE);
        let first = tid * 4;
        let is_used = first < HELD;
        let source = if first < KEY {
            head * KEY + first
        } else if first < 4 * KEY {
            (heads + head * ROUNDS) * KEY + first - KEY
        } else if first < MIXED {
            let i = first - 4 * KEY;
            heads * 4 * KEY + (head * ROUNDS + i / 32) * VALUE + half * 32 + i % 32
        } else {
            channels + head * VALUE + half * 32 + first - MIXED
        };
        let shared = DynamicSharedArray::<u8, 16>::get_raw();
        unsafe {
            let keys = shared;
            let held = keys.add(COLUMNS * KEY_PITCH);
            let fine = held.add(32 * KEY_PITCH);
            let couple = fine.add(32 * FINE_PITCH);
            let change = couple.add(COLUMNS * FINE_PITCH);
            let inverse = change.add(32 * FINE_PITCH);
            let old = inverse
                .add(COLUMNS * CORNER_PITCH)
                .add(warp * 16 * CORNER_PITCH);
            let values = inverse.add((COLUMNS + 128) * CORNER_PITCH) as *mut f32;
            let gates = values.add(STEPS * 3 * 32);
            let fades = gates.add(STEPS * 32);
            let paces = fades.add(STEPS * STEPS);
            let scalars = paces.add(STEPS);
            let norms = scalars.add(4 * STEPS);
            let first_row = warp / 4 * 16 + group;
            let first_column = warp % 4 * 32 + part * 2;
            let state_at = |slot: usize, j: usize, k: usize| {
                let row = (slot * heads + head) * VALUE + half * 32 + first_row + k * 8;
                state.add(row * KEY + first_column + j * 8) as *mut Two
            };
            let mut own = [[0.0f32; 4]; 4];
            #[unroll]
            for j in 0..4usize {
                #[unroll]
                for k in 0..2usize {
                    let [a, b] = state_at(from as usize, j, k).read().0;
                    own[j][2 * k] = a;
                    own[j][2 * k + 1] = b;
                }
            }
            let mut past = [[0.0f32; 4]; 3];
            let mut weights = [[0.0f32; 4]; 4];
            if first < MIXED {
                #[unroll]
                for age in 0..3usize {
                    let at = (before as usize + RING as usize + age - 3) % RING as usize;
                    past[age] = (history.add(at * channels + source) as *const Four)
                        .read()
                        .0;
                }
                #[unroll]
                for c in 0..4usize {
                    weights[c] = (convolution.add(4 * (source + c)) as *const Four).read().0;
                }
            }
            let (speed, bias) = (speed.add(head).read(), bias.add(head).read());
            let own_rate = if tid % 4 == 0 {
                head
            } else {
                heads + head * ROUNDS + tid % 4 - 1
            };
            let last = tokens - 1;
            let look = |start: usize| {
                let mut ahead = [[0u32; 2]; STEPS];
                #[unroll]
                for t in 0..STEPS {
                    let at = (start + t).min(last) * stride as usize + source;
                    ahead[t] = ((wide as *const u16).add(at) as *const TwoWords).read().0;
                }
                ahead
            };
            let rate_of = |start: usize| {
                let at = (start + tid / 4).min(last) * rates_apart as usize + own_rate;
                rates.add(at).read()
            };
            let mut ahead = look(0);
            let mut rate = if tid < 4 * STEPS { rate_of(0) } else { 0.0 };
            let mut start = 0;
            while start < tokens {
                if first < MIXED {
                    #[unroll]
                    for t in 0..STEPS {
                        let [low, high] = ahead[t];
                        let four = [
                            Brain::widen(low as u16),
                            Brain::widen((low >> 16) as u16),
                            Brain::widen(high as u16),
                            Brain::widen((high >> 16) as u16),
                        ];
                        let is_real = start + t < tokens;
                        let mut mixed = [0.0f32; 4];
                        #[unroll]
                        for c in 0..4usize {
                            let w = weights[c];
                            let sum = four[c] * w[3]
                                + past[0][c] * w[0]
                                + past[1][c] * w[1]
                                + past[2][c] * w[2];
                            past[0][c] = past[1][c];
                            past[1][c] = past[2][c];
                            past[2][c] = four[c];
                            mixed[c] = if is_real { bend(sum) } else { 0.0 };
                        }
                        if first < 4 * KEY {
                            let row = t * 4 + first / KEY;
                            let to = keys.add(row * KEY_PITCH + first % KEY * 2) as *mut TwoWords;
                            to.write(TwoWords([
                                lean_pair(mixed[0], mixed[1]),
                                lean_pair(mixed[2], mixed[3]),
                            ]));
                        } else {
                            let to = values.add(t * 3 * 32 + first - 4 * KEY) as *mut Four;
                            to.write(Four(mixed));
                        }
                    }
                } else if is_used {
                    #[unroll]
                    for t in 0..STEPS {
                        let [low, high] = ahead[t];
                        let to = gates.add(t * 32 + first - MIXED) as *mut Four;
                        to.write(Four([
                            bend(Brain::widen(low as u16)) * (1.0 / 11.313_708_5),
                            bend(Brain::widen((low >> 16) as u16)) * (1.0 / 11.313_708_5),
                            bend(Brain::widen(high as u16)) * (1.0 / 11.313_708_5),
                            bend(Brain::widen((high >> 16) as u16)) * (1.0 / 11.313_708_5),
                        ]));
                    }
                }
                if tid < 4 * STEPS {
                    let is_real = start + tid / 4 < tokens;
                    let v = if tid % 4 == 0 {
                        let fade = (speed * (1.0 + (rate + bias).exp()).ln()).exp();
                        if is_real { fade } else { 1.0 }
                    } else {
                        let share = sigmoid(rate);
                        if is_real { share } else { 0.0 }
                    };
                    scalars.add(tid).write(v);
                }
                #[unroll]
                for j in 0..4usize {
                    #[unroll]
                    for k in 0..2usize {
                        let column = first_column + j * 8;
                        let to = held.add((first_row + k * 8) * KEY_PITCH + column * 2);
                        (to as *mut u32).write(lean_pair(own[j][2 * k], own[j][2 * k + 1]));
                    }
                }
                if is_used && start + STEPS < tokens {
                    ahead = look(start + STEPS);
                }
                if tid < 4 * STEPS && start + STEPS < tokens {
                    rate = rate_of(start + STEPS);
                }
                thread::sync_threads();

                if tid < STEPS + 1 {
                    let mut fade = 1.0f32;
                    let mut t = 0;
                    while t < STEPS {
                        if tid == STEPS || t > tid {
                            fade *= scalars.add(4 * t).read();
                        }
                        fades.add(tid * STEPS + t).write(fade);
                        t += 1;
                    }
                }
                let mut grams = [[0.0f32; 4]; 4];
                let mut seen = [[0.0f32; 4]; 2];
                #[unroll]
                for h in 0..4usize {
                    let mut b = [[[0u32; 2]; 4]; 2];
                    let mut d = [[[0u32; 2]; 2]; 2];
                    #[unroll]
                    for j in 0..4usize {
                        let row = warp % 2 * 32 + j * 8 + lane % 8;
                        let at = row * KEY_PITCH + h * 64 + lane / 8 * 16;
                        let four = ldmatrix_x4(keys.add(at) as *const u32);
                        b[0][j] = [four[0], four[1]];
                        b[1][j] = [four[2], four[3]];
                    }
                    #[unroll]
                    for j in 0..2usize {
                        let row = warp % 4 * 16 + j * 8 + lane % 8;
                        let at = row * KEY_PITCH + h * 64 + lane / 8 * 16;
                        let four = ldmatrix_x4(keys.add(at) as *const u32);
                        d[0][j] = [four[0], four[1]];
                        d[1][j] = [four[2], four[3]];
                    }
                    #[unroll]
                    for q in 0..2usize {
                        let chunk = h * 64 + q * 32 + lane / 16 * 16;
                        let row = warp / 2 * 16 + lane % 16;
                        let a = ldmatrix_x4(keys.add(row * KEY_PITCH + chunk) as *const u32);
                        #[unroll]
                        for j in 0..4usize {
                            grams[j] = mma_m16n8k16_f32_bf16(grams[j], a, b[q][j]);
                        }
                        let row = warp / 4 * 16 + lane % 16;
                        let a = ldmatrix_x4(held.add(row * KEY_PITCH + chunk) as *const u32);
                        #[unroll]
                        for j in 0..2usize {
                            seen[j] = mma_m16n8k16_f32_bf16(seen[j], a, d[q][j]);
                        }
                    }
                }
                #[unroll]
                for k in 0..2usize {
                    #[unroll]
                    for j in 0..4usize {
                        #[unroll]
                        for e in 0..2usize {
                            let row = warp / 2 * 16 + group + k * 8;
                            let column = warp % 2 * 32 + j * 8 + part * 2 + e;
                            if row == column {
                                let square = grams[j][2 * k + e];
                                norms.add(row).write(rsqrt_approx_ftz_f32(square + 1e-6));
                            }
                        }
                    }
                }
                thread::sync_threads();

                #[unroll]
                for k in 0..2usize {
                    let row = warp / 2 * 16 + group + k * 8;
                    let norm = norms.add(row).read();
                    #[unroll]
                    for j in 0..4usize {
                        let column = warp % 2 * 32 + j * 8 + part * 2;
                        let t = column / 4;
                        let is_near = row % 4 != 0 && row / 4 <= t;
                        let fade = fades.add(row / 4 * STEPS + t).read() * norm;
                        let mut new = [0.0f32; 2];
                        #[unroll]
                        for e in 0..2usize {
                            let column = column + e;
                            let v = grams[j][2 * k + e] * norms.add(column).read() * fade;
                            let share = scalars.add(column).read();
                            let v = if column % 4 == 0 { v } else { -share * v };
                            let is_before = column % 4 == 0 || row < column;
                            new[e] = if is_near && is_before { v } else { 0.0 };
                        }
                        let to = couple.add(row * FINE_PITCH + column * 2) as *mut u32;
                        to.write(lean_pair(new[0], new[1]));
                    }
                }
                let mut right = [[0.0f32; 4]; 2];
                let mut paled = [[0.0f32; 4]; 2];
                #[unroll]
                for j in 0..2usize {
                    let column = warp % 4 * 16 + j * 8 + part * 2;
                    let t = column / 4;
                    let (pace, last) =
                        (paces.add(t).read(), fades.add(t * STEPS + STEPS - 1).read());
                    #[unroll]
                    for e in 0..2usize {
                        let column = column + e;
                        let norm = norms.add(column).read();
                        let share = scalars.add(column).read();
                        #[unroll]
                        for k in 0..2usize {
                            let row = warp / 4 * 16 + group + k * 8;
                            let v = seen[j][2 * k + e] * norm * pace;
                            right[j][2 * k + e] = if column % 4 == 0 {
                                v
                            } else {
                                let line = t * 3 + column % 4 - 1;
                                share * (values.add(line * 32 + row).read() - v)
                            };
                            paled[j][2 * k + e] = norm * last;
                        }
                    }
                }
                thread::sync_threads();

                if tid < COLUMNS {
                    let (part_of, r) = (tid / 16, tid % 16);
                    let corner = couple.add(part_of * 16 * FINE_PITCH + part_of * 32) as *const u16;
                    let mut line = [0.0f32; 16];
                    #[unroll]
                    for i in 0..16usize {
                        let mut sum = if i == r { 1.0f32 } else { 0.0 };
                        #[unroll]
                        for j in 0..16usize {
                            if j < i && j % 4 != 0 && i % 4 != 0 {
                                let v = corner.add(j * FINE_PITCH / 2 + i).read();
                                sum += line[j] * Brain::widen(v);
                            }
                        }
                        line[i] = sum;
                    }
                    #[unroll]
                    for i in 0..16usize {
                        let v = if i % 4 == 0 || r % 4 == 0 {
                            0.0
                        } else {
                            line[i]
                        };
                        let to = inverse.add((part_of * 16 + i) * CORNER_PITCH + r * 2) as *mut u16;
                        to.write(Brain::round(v));
                    }
                }
                thread::sync_threads();

                let mut part_of = 0;
                while part_of < 4 {
                    if warp % 4 == part_of {
                        #[unroll]
                        for j in 0..2usize {
                            #[unroll]
                            for k in 0..2usize {
                                let at = (group + k * 8) * CORNER_PITCH + (j * 8 + part * 2) * 2;
                                let two = lean_pair(right[j][2 * k], right[j][2 * k + 1]);
                                (old.add(at) as *mut u32).write(two);
                            }
                        }
                        warp::sync_mask(u32::MAX);
                        let at = lane % 16 * CORNER_PITCH + lane / 16 * 16;
                        let a = ldmatrix_x4(old.add(at) as *const u32);
                        let row = part_of * 16 + lane / 16 * 8 + lane % 8;
                        let at = row * CORNER_PITCH + lane / 8 % 2 * 16;
                        let b = ldmatrix_x4(inverse.add(at) as *const u32);
                        #[unroll]
                        for j in 0..2usize {
                            let new = mma_m16n8k16_f32_bf16([0.0; 4], a, [b[2 * j], b[2 * j + 1]]);
                            #[unroll]
                            for k in 0..2usize {
                                let row = warp / 4 * 16 + group + k * 8;
                                let column = part_of * 16 + j * 8 + part * 2;
                                let at = row * FINE_PITCH + column * 2;
                                let two = lean_pair(new[2 * k], new[2 * k + 1]);
                                (change.add(at) as *mut u32).write(two);
                                let near = new[2 * k] * paled[j][2 * k];
                                let far = new[2 * k + 1] * paled[j][2 * k + 1];
                                (fine.add(at) as *mut u32).write(lean_pair(near, far));
                            }
                        }
                    }
                    thread::sync_threads();
                    if warp % 4 >= part_of {
                        let row = warp / 4 * 16 + lane % 16;
                        let at = row * FINE_PITCH + part_of * 32 + lane / 16 * 16;
                        let a = ldmatrix_x4(change.add(at) as *const u32);
                        let row = part_of * 16 + lane % 16;
                        let at = row * FINE_PITCH + warp % 4 * 32 + lane / 16 * 16;
                        let b = ldmatrix_x4_trans(couple.add(at) as *const u32);
                        right[0] = mma_m16n8k16_f32_bf16(right[0], a, [b[0], b[1]]);
                        right[1] = mma_m16n8k16_f32_bf16(right[1], a, [b[2], b[3]]);
                    }
                    part_of += 1;
                }

                if part % 2 == 0 {
                    #[unroll]
                    for j in 0..2usize {
                        let t = (warp % 4 * 16 + j * 8 + part * 2) / 4;
                        if start + t < tokens {
                            #[unroll]
                            for k in 0..2usize {
                                let row = first_row + k * 8;
                                let v = right[j][2 * k] * gates.add(t * 32 + row).read();
                                let at = ((start + t) * heads + head) * VALUE + half * 32 + row;
                                out.add(at).write(v);
                            }
                        }
                    }
                }

                let pace = paces.add(STEPS - 1).read();
                #[unroll]
                for j in 0..4usize {
                    #[unroll]
                    for k in 0..4usize {
                        own[j][k] *= pace;
                    }
                }
                #[unroll]
                for q in 0..4usize {
                    let row = warp / 4 * 16 + lane % 16;
                    let at = row * FINE_PITCH + q * 32 + lane / 16 * 16;
                    let a = ldmatrix_x4(fine.add(at) as *const u32);
                    #[unroll]
                    for h in 0..2usize {
                        let row = q * 16 + lane % 16;
                        let at = row * KEY_PITCH + warp % 4 * 64 + h * 32 + lane / 16 * 16;
                        let b = ldmatrix_x4_trans(keys.add(at) as *const u32);
                        own[2 * h] = mma_m16n8k16_f32_bf16(own[2 * h], a, [b[0], b[1]]);
                        own[2 * h + 1] = mma_m16n8k16_f32_bf16(own[2 * h + 1], a, [b[2], b[3]]);
                    }
                }
                thread::sync_threads();
                start += STEPS;
            }
            #[unroll]
            for j in 0..4usize {
                #[unroll]
                for k in 0..2usize {
                    let to = state_at(0, j, k);
                    to.write(Two([own[j][2 * k], own[j][2 * k + 1]]));
                }
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn settle(
        x: *const f32,
        norm: *const f32,
        heads: u32,
        digits: *mut u8,
        tops: *mut f32,
        count: u32,
        rest: u32,
        eps: f32,
    ) {
        static mut S: SharedArray<f32, 8> = SharedArray::UNINIT;
        let heads = heads as usize;
        let tid = thread::threadIdx_x() as usize;
        let (warp, lane) = (tid / 32, tid % 32);
        let token = thread::blockIdx_x() as usize;
        let width = heads * VALUE;
        unsafe {
            let sums = SharedArray::as_raw_mut_ptr(&raw mut S);
            let x = x.add(token * width);
            let mut held = [[0.0f32; 2]; 8];
            let mut top = 0.0f32;
            #[unroll]
            for k in 0..8usize {
                let head = warp + k * 8;
                if head < heads {
                    let at = head * VALUE + lane;
                    let (a, b) = (x.add(at).read(), x.add(at + 32).read());
                    let scale = 1.0 / (warp_sum(a * a + b * b) / VALUE as f32 + eps).sqrt();
                    held[k] = [
                        a * scale * norm.add(at).read(),
                        b * scale * norm.add(at + 32).read(),
                    ];
                    top = top.max(held[k][0].abs()).max(held[k][1].abs());
                }
            }
            let digits = digits.add(token * count as usize * width);
            if count == 1 {
                let scales = (tops as *mut u8).add(token * width / 32);
                #[unroll]
                for k in 0..8usize {
                    let head = warp + k * 8;
                    if head < heads {
                        let at = head * VALUE;
                        #[unroll]
                        for h in 0..2usize {
                            let (code, scale) = (at + h * 32 + lane, at / 32 + h);
                            let (code, scale) = (digits.add(code), scales.add(scale));
                            round_twice(held[k][h], code, scale, rest as usize);
                        }
                    }
                }
                return;
            }
            let step = power_scale(block_max(top, sums));
            if tid == 0 {
                tops.add(token).write(step);
            }
            let inverse = if step == 0.0 { 0.0 } else { 1.0 / step };
            #[unroll]
            for k in 0..8usize {
                let head = warp + k * 8;
                if head < heads {
                    let at = head * VALUE + lane;
                    spread(digits.add(at), width, count, held[k][0] * inverse);
                    spread(digits.add(at + 32), width, count, held[k][1] * inverse);
                }
            }
        }
    }
}
