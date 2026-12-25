use super::sparse::{FINDER, FINDERS};
use super::{BLOCK, Four, GAP, ROW_WORDS, Two, fold, row_of};
use crate::format::{Format, MxFp8};
use cuda_device::async_copy::{
    cp_async_ca_4, cp_async_cg_16, cp_async_commit_group, cp_async_wait_all, cp_async_wait_group,
};
use cuda_device::atomic::{AtomicOrdering, BlockAtomicU32, DeviceAtomicU32};
use cuda_device::float::{add_rn_f32, fma_rn_f32, mul_rn_f32};
use cuda_device::wmma::{ldmatrix_x4, mma_m16n8k32_fp8_f32_e4m3_e4m3};
use cuda_device::{DynamicSharedArray, SharedArray, device, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

pub const KEYS: usize = 256;
const AT_ONCE: usize = 64;
pub const SEARCHED: usize = 4;
pub const TILE: usize = 128;
const PITCH: usize = FINDER + GAP as usize;
const SCORES: usize = 256 * 32 * 4;
pub const TILE_BYTES: usize = 2 * TILE * (PITCH + 4) + SCORES;
pub const HELD: usize = 32;
pub const TALLIES: usize = 4096;
pub const BIN_BITS: u32 = u32::BITS - TALLIES.trailing_zeros();
const SCALE: f32 = 0.5 / 11.313_708_5;

#[inline(always)]
pub fn in_order(v: f32) -> u32 {
    let bits = v.to_bits();
    if bits >> 31 == 0 {
        bits | 1 << 31
    } else {
        !bits
    }
}

macro_rules! nth_largest {
    ($held:ident, $rank:expr, $sums:expr) => {{
        let mut value = 0u32;
        let mut bit = 1u32 << 31;
        while bit != 0 {
            let trial = value | bit;
            let count = count_all!($held, |v| v >= trial, $sums);
            if count >= $rank {
                value = trial;
            }
            bit >>= 1;
        }
        value
    }};
}

macro_rules! count_all {
    ($held:ident, |$v:ident| $wanted:expr, $sums:expr) => {
        count_all!($held, $v, $wanted, $sums,
            0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31)
    };
    ($held:ident, $v:ident, $wanted:expr, $sums:expr, $($k:literal)*) => {{
        let mut own = 0u32;
        $({
            let $v = $held[$k];
            own += ($wanted) as u32;
        })*
        block_count(own, $sums)
    }};
}

#[cuda_module]
pub mod gpu {
    use super::*;

    #[inline(always)]
    fn out_of_order(v: u32) -> f32 {
        f32::from_bits(if v >> 31 != 0 { v ^ 1 << 31 } else { !v })
    }

    #[inline(always)]
    unsafe fn block_count(own: u32, sums: *mut u32) -> u32 {
        let tid = thread::threadIdx_x() as usize;
        let own = warp::redux_sync_add(u32::MAX, own);
        unsafe {
            if tid % 32 == 0 {
                sums.add(tid / 32).write(own);
            }
            thread::sync_threads();
            let near = sums.read() + sums.add(1).read() + sums.add(2).read() + sums.add(3).read();
            let far =
                sums.add(4).read() + sums.add(5).read() + sums.add(6).read() + sums.add(7).read();
            thread::sync_threads();
            near + far
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn search(
        queries: *const u8,
        query_scales: *const f32,
        shares: *const f32,
        shares_apart: u32,
        keys: *const u8,
        key_scales: *const f32,
        scores: *mut f32,
        seen: u32,
        tokens: u32,
        apart: u32,
        groups: *const u32,
        table: *const u32,
        span: u32,
        tallies: *mut u32,
    ) {
        let lane = warp::lane_id() as usize;
        let part = lane * 4;
        unsafe {
            let (agent, first, count) = if groups.is_null() {
                (0, 0, tokens as usize)
            } else {
                let group = groups.add(thread::blockIdx_y() as usize * ROW_WORDS);
                let (first, count) = (group.add(1).read(), group.add(2).read());
                (group.read() as usize, first as usize, count as usize)
            };
            let home = agent * span as usize;
            let mut query = [[[0.0f32; 4]; 4]; SEARCHED];
            let mut share = [0.0f32; SEARCHED];
            let mut reach = [0usize; SEARCHED];
            #[unroll]
            for t in 0..SEARCHED {
                if t < count {
                    let row = first + t;
                    let codes = queries.add(row * FINDERS * FINDER + part);
                    #[unroll]
                    for finder in 0..4usize {
                        let word = (codes.add(finder * FINDER) as *const u32).read() as u64;
                        #[unroll]
                        for c in 0..4usize {
                            query[t][finder][c] = MxFp8::value(word, c as u32);
                        }
                    }
                    let finder = lane % 4;
                    share[t] = shares.add(row * shares_apart as usize + finder).read()
                        * query_scales.add(row * FINDERS + finder).read();
                    reach[t] = row_of(table, row as u32, seen - 1).1 as usize + 1;
                }
            }
            let last = reach[0].max(reach[1]).max(reach[2].max(reach[3]));
            let start = thread::blockIdx_x() as usize * KEYS;
            let end = (start + KEYS).min(last);
            let mut at = start + thread::threadIdx_x() as usize / 32;
            let look = |at: usize| {
                let mut words = [0u32; 8];
                #[unroll]
                for k in 0..8usize {
                    let key = at + k * 8;
                    if key < end {
                        words[k] = (keys.add((home + key) * FINDER + part) as *const u32).read();
                    }
                }
                let own = at + lane / 4 * 8;
                let scale = if own < end {
                    key_scales.add(home + own).read()
                } else {
                    0.0
                };
                (words, scale)
            };
            let mut next = look(at);
            while at < end {
                let (words, scale) = next;
                if at + AT_ONCE < end {
                    next = look(at + AT_ONCE);
                }
                let (own, scale) = (at + lane / 4 * 8, scale * SCALE);
                let mut codes = [[0.0f32; 4]; 8];
                #[unroll]
                for k in 0..8usize {
                    #[unroll]
                    for c in 0..4usize {
                        codes[k][c] = MxFp8::value(words[k] as u64, c as u32);
                    }
                }
                #[unroll]
                for t in 0..SEARCHED {
                    if t < count {
                        let mut v = [0.0f32; 32];
                        #[unroll]
                        for k in 0..8usize {
                            #[unroll]
                            for finder in 0..4usize {
                                #[unroll]
                                for c in 0..4usize {
                                    let key = codes[k][c];
                                    let slot = k * 4 + finder;
                                    v[slot] = fma_rn_f32(query[t][finder][c], key, v[slot]);
                                }
                            }
                        }
                        fold!(v, lane);
                        let found = v[0].max(0.0);
                        let part = mul_rn_f32(share[t], found);
                        let other = |k: u32| warp::shuffle_xor_f32(part, k);
                        let v = fma_rn_f32(share[t], found, other(1));
                        let v = add_rn_f32(add_rn_f32(v, other(2)), other(3));
                        if lane % 4 == 0 && own < reach[t] {
                            let to = scores.add((first + t) * apart as usize + own);
                            let score = mul_rn_f32(v, scale);
                            to.write(score);
                            if !tallies.is_null() {
                                let bin = (in_order(score) >> BIN_BITS) as usize;
                                let tally = tallies.add((first + t) * TALLIES + bin);
                                let tally = DeviceAtomicU32::from_ptr(tally);
                                tally.fetch_add(1, AtomicOrdering::Relaxed);
                            }
                        }
                    }
                }
                at += AT_ONCE;
            }
        }
    }

    #[device]
    #[inline(always)]
    unsafe fn counted_before(counts: *const u32, sums: *mut u32) -> u32 {
        let (lane, warp) = (
            warp::lane_id() as usize,
            thread::threadIdx_x() as usize / 32,
        );
        let (mut before, mut total) = (0u32, 0u32);
        unsafe {
            #[unroll]
            for k in 0..32usize {
                let own = counts.add(warp * 32 + k).read();
                before += if k < lane { own } else { 0 };
                total += own;
            }
            if lane == 0 {
                sums.add(warp).write(total);
            }
            thread::sync_threads();
            #[unroll]
            for k in 0..8usize {
                let total = sums.add(k).read();
                before += if k < warp { total } else { 0 };
            }
        }
        before
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn choose(
        scores: *const f32,
        apart: u32,
        seen: u32,
        limit: u32,
        chosen: *mut u32,
        table: *const u32,
    ) {
        static mut BINS: SharedArray<u32, 256> = SharedArray::UNINIT;
        static mut CUT: SharedArray<u32, 4> = SharedArray::UNINIT;
        static mut TOTALS: SharedArray<u32, 8> = SharedArray::UNINIT;
        let (tid, token) = (thread::threadIdx_x(), thread::blockIdx_x());
        let count = unsafe { row_of(table, token, seen - 1).1 } + 1;
        if count <= limit {
            return;
        }
        let share = count.div_ceil(BLOCK).next_multiple_of(4);
        let (start, end) = (tid * share, ((tid + 1) * share).min(count));
        unsafe {
            let bins = SharedArray::as_raw_mut_ptr(&raw mut BINS);
            let cut = SharedArray::as_raw_mut_ptr(&raw mut CUT);
            let totals = SharedArray::as_raw_mut_ptr(&raw mut TOTALS);
            let scores = scores.add(token as usize * apart as usize);
            let read = |at: u32| {
                let mut four = [Four([0.0; 4]); 4];
                #[unroll]
                for k in 0..4usize {
                    if at + (k as u32) * 4 < end {
                        four[k] = (scores.add(at as usize + k * 4) as *const Four).read();
                    }
                }
                four
            };
            let (mut value, mut place, mut need) = (0u32, u32::MAX, limit);
            let mut pass = 0;
            while pass < 8 {
                bins.add(tid as usize).write(0);
                thread::sync_threads();
                let mut at = start;
                while at < end {
                    let read = read(at);
                    #[unroll]
                    for k in 0..16usize {
                        let place_here = at + k as u32;
                        if place_here < end {
                            let key = in_order(read[k / 4].0[k % 4]);
                            let (inside, bin) = if pass < 4 {
                                let shift = 24 - 8 * pass;
                                let above = (key as u64 >> (shift + 8)) as u32;
                                let wanted = (value as u64 >> (shift + 8)) as u32;
                                (above == wanted, 255 - (key >> shift & 255))
                            } else {
                                let shift = 24 - 8 * (pass - 4);
                                let above = (place_here as u64 >> (shift + 8)) as u32;
                                let wanted = (place as u64 >> (shift + 8)) as u32;
                                (key == value && above == wanted, place_here >> shift & 255)
                            };
                            if inside {
                                let bin = BlockAtomicU32::from_ptr(bins.add(bin as usize));
                                bin.fetch_add(1, AtomicOrdering::Relaxed);
                            }
                        }
                    }
                    at += 16;
                }
                thread::sync_threads();
                let before = counted_before(bins, totals);
                let held = bins.add(tid as usize).read();
                if before < need && need <= before + held {
                    cut.write(tid);
                    cut.add(1).write(need - before);
                    cut.add(2).write(held);
                }
                thread::sync_threads();
                let (bin, held) = (cut.read(), cut.add(2).read());
                need = cut.add(1).read();
                if pass < 4 {
                    value |= (255 - bin) << (24 - 8 * pass);
                } else {
                    let shift = 24 - 8 * (pass - 4);
                    place = place & !(255 << shift) | bin << shift;
                }
                thread::sync_threads();
                pass += 1;
                if pass == 4 {
                    if need == held {
                        pass = 8;
                    } else {
                        place = 0;
                    }
                }
            }
            let taken = |read: &[Four; 4], at: u32, k: usize| {
                let key = in_order(read[k / 4].0[k % 4]);
                let at = at + k as u32;
                at < end && (key > value || key == value && at <= place)
            };
            let mut own = 0u32;
            let mut at = start;
            while at < end {
                let read = read(at);
                #[unroll]
                for k in 0..16usize {
                    own += taken(&read, at, k) as u32;
                }
                at += 16;
            }
            bins.add(tid as usize).write(own);
            thread::sync_threads();
            let chosen = chosen.add(token as usize * limit as usize);
            let mut slot = counted_before(bins, totals) as usize;
            let mut at = start;
            while at < end {
                let read = read(at);
                #[unroll]
                for k in 0..16usize {
                    if taken(&read, at, k) {
                        chosen.add(slot).write(at + k as u32);
                        slot += 1;
                    }
                }
                at += 16;
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn sift<const WIDE: usize, const SAMPLE: u32>(
        queries: *const u8,
        query_scales: *const f32,
        shares: *const f32,
        shares_apart: u32,
        keys: *const u8,
        key_scales: *const f32,
        seen: u32,
        tokens: u32,
        samples: u32,
        bars: *const f32,
        found: *mut f32,
        apart: u32,
        room: u32,
        counts: *mut u32,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id() as usize;
        let (group, part) = (lane / 4, lane % 4);
        let threads = WIDE * 32;
        let first = thread::blockIdx_x() as usize * WIDE * 8;
        let token = first + tid / 32 * 8 + group;
        let is_real = token < tokens as usize;
        let last = (first + WIDE * 8).min(tokens as usize) + seen as usize - 1;
        let reach = if is_real { seen as usize + token } else { 0 };
        let stages = DynamicSharedArray::<u8, 16>::get_raw();
        unsafe {
            let held = stages.add(2 * TILE * PITCH) as *mut u32;
            let place_of = |at: usize| {
                if SAMPLE != 0 {
                    let (all, samples) = (seen as usize + first, samples as usize);
                    let other = (at as u32).wrapping_mul(2_654_435_761) >> 12;
                    at * all / samples + other as usize % (all / samples)
                } else {
                    at.min(last - 1)
                }
            };
            let tiles = if SAMPLE != 0 {
                samples as usize / TILE
            } else {
                last.div_ceil(TILE)
            };
            let fetch = |tile: usize| {
                let stage = stages.add(tile % 2 * TILE * PITCH);
                let mut i = tid;
                while i < TILE * FINDER / 16 {
                    let (line, column) = (i / (FINDER / 16), i % (FINDER / 16) * 16);
                    let source = keys.add(place_of(tile * TILE + line) * FINDER + column);
                    let target = stage.add(line * PITCH + column);
                    cp_async_cg_16(target as *mut u32, source as *const u32);
                    i += threads;
                }
                let mut line = tid;
                while line < TILE {
                    let source = key_scales.add(place_of(tile * TILE + line));
                    cp_async_ca_4(held.add(tile % 2 * TILE + line), source as *const u32);
                    line += threads;
                }
                cp_async_commit_group();
            };
            fetch(0);
            let row = if is_real { token } else { 0 };
            let mut a = [[[0u32; 4]; 4]; 2];
            let mut share = [0.0f32; 4];
            let codes = queries.add(row * FINDERS * FINDER + part * 4);
            #[unroll]
            for pair in 0..2usize {
                #[unroll]
                for step in 0..4usize {
                    #[unroll]
                    for k in 0..4usize {
                        let at = (pair * 2 + k % 2) * FINDER + step * 32 + k / 2 * 16;
                        a[pair][step][k] = (codes.add(at) as *const u32).read();
                    }
                }
            }
            #[unroll]
            for finder in 0..4usize {
                share[finder] = shares.add(row * shares_apart as usize + finder).read()
                    * query_scales.add(row * FINDERS + finder).read();
            }
            let bar = if SAMPLE != 0 {
                0.0
            } else {
                bars.add(row).read()
            };
            let list = found.add(row * apart as usize);
            let scores = (held.add(2 * TILE) as *mut f32).add(tid * 32);
            let mut cursor = 0u32;
            let mut tile = 0;
            while tile < tiles {
                if tile + 1 < tiles {
                    thread::sync_threads();
                    fetch(tile + 1);
                    cp_async_wait_group(1);
                } else {
                    cp_async_wait_all();
                }
                thread::sync_threads();
                let stage = stages.add(tile % 2 * TILE * PITCH + lane % 8 * PITCH + lane / 8 * 16);
                let scales = held.add(tile % 2 * TILE + part * 2) as *const f32;
                let mut hits = 0u32;
                #[unroll]
                for four in 0..4usize {
                    let mut c = [[[0.0f32; 4]; 4]; 2];
                    #[unroll]
                    for half in 0..2usize {
                        #[unroll]
                        for j in 0..4usize {
                            let line = stage.add((four * 4 + j) * 8 * PITCH + half * 64);
                            let b = ldmatrix_x4(line as *const u32);
                            #[unroll]
                            for q in 0..2usize {
                                let b = [b[2 * q], b[2 * q + 1]];
                                #[unroll]
                                for pair in 0..2usize {
                                    let a = a[pair][half * 2 + q];
                                    c[pair][j] = mma_m16n8k32_fp8_f32_e4m3_e4m3(c[pair][j], a, b);
                                }
                            }
                        }
                    }
                    #[unroll]
                    for j in 0..4usize {
                        #[unroll]
                        for e in 0..2usize {
                            let line = (four * 4 + j) * 8;
                            let score = share[0] * c[0][j][e].max(0.0)
                                + share[1] * c[0][j][2 + e].max(0.0)
                                + share[2] * c[1][j][e].max(0.0)
                                + share[3] * c[1][j][2 + e].max(0.0);
                            let score = score * (scales.add(line + e).read() * SCALE);
                            let at = (four * 4 + j) * 2 + e;
                            if SAMPLE != 0 {
                                if is_real {
                                    let line = line + part * 2 + e;
                                    list.add(tile * TILE + line).write(score);
                                }
                            } else {
                                let key = tile * TILE + line + part * 2 + e;
                                scores.add(at).write(score);
                                hits |= ((score >= bar && key < reach) as u32) << at;
                            }
                        }
                    }
                }
                if SAMPLE == 0 {
                    let mut all = [0u32; 4];
                    let mut total = 0;
                    #[unroll]
                    for p in 0..4usize {
                        all[p] = warp::shuffle(hits, (group * 4 + p) as u32);
                        total += all[p].count_ones();
                    }
                    let mut rest = hits;
                    while rest != 0 {
                        let at = rest.trailing_zeros();
                        rest &= rest - 1;
                        let line = at & 30;
                        let mut slot = cursor;
                        let score = scores.add(at as usize).read();
                        #[unroll]
                        for p in 0..4usize {
                            slot += (all[p] & ((1 << line) - 1)).count_ones();
                            if p < part {
                                slot += (all[p] >> line & 3).count_ones();
                            }
                        }
                        slot += at & hits >> line & 1;
                        if slot < room {
                            let key = tile * TILE + line as usize * 4 + part * 2;
                            let key = key + (at & 1) as usize;
                            let to = list.add(2 * slot as usize) as *mut Two;
                            to.write(Two([score, f32::from_bits(key as u32)]));
                        }
                    }
                    cursor += total;
                }
                tile += 1;
            }
            if SAMPLE == 0 && part == 0 && is_real {
                counts.add(token).write(cursor);
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn raise(
        samples: *const f32,
        apart: u32,
        count: u32,
        seen: u32,
        limit: u32,
        bars: *mut f32,
    ) {
        static mut S: SharedArray<u32, 8> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let token = thread::blockIdx_x();
        unsafe {
            let sums = SharedArray::as_raw_mut_ptr(&raw mut S);
            let samples = samples.add(token as usize * apart as usize + tid);
            let mut held = [0u32; HELD];
            #[unroll]
            for k in 0..32usize {
                if ((k * 256 + tid) as u32) < count {
                    held[k] = in_order(samples.add(k * 256).read());
                }
            }
            let wanted = limit as f32 / (seen + token) as f32;
            let count = count as f32;
            let spread = (count * wanted * (1.0 - wanted)).sqrt();
            let rank = (count * wanted + 5.0 * spread + 4.0).min(count) as u32;
            let bar = nth_largest!(held, rank, sums);
            if tid == 0 {
                bars.add(token as usize).write(out_of_order(bar));
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn keep_best(
        found: *const f32,
        apart: u32,
        counts: *const u32,
        room: u32,
        limit: u32,
        chosen: *mut u32,
    ) {
        static mut S: SharedArray<u32, 8> = SharedArray::UNINIT;
        static mut OWN: SharedArray<u32, 256> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let token = thread::blockIdx_x() as usize;
        unsafe {
            let count = counts.add(token).read();
            if count < limit || count > room {
                return;
            }
            let sums = SharedArray::as_raw_mut_ptr(&raw mut S);
            let own = SharedArray::as_raw_mut_ptr(&raw mut OWN);
            let list = found.add(token * apart as usize) as *const Two;
            let share = count.div_ceil(BLOCK) as usize;
            let mut held = [0u32; HELD];
            let mut places = [0u32; HELD];
            #[unroll]
            for k in 0..32usize {
                let at = tid * share + k;
                if k < share && at < count as usize {
                    let [score, place] = list.add(at).read().0;
                    (held[k], places[k]) = (in_order(score), place.to_bits());
                }
            }
            let value = nth_largest!(held, limit, sums);
            let above = count_all!(held, |v| v > value, sums);
            let before = |mine: u32| {
                own.add(tid).write(mine);
                thread::sync_threads();
                let before = counted_before(own, sums);
                thread::sync_threads();
                before
            };
            let mut ties = 0u32;
            #[unroll]
            for k in 0..32usize {
                ties += (held[k] == value) as u32;
            }
            let mut tie = above + before(ties);
            let mut taken = 0u32;
            #[unroll]
            for k in 0..32usize {
                let is_tie = held[k] == value;
                let is_taken = held[k] > value || is_tie && tie < limit;
                tie += is_tie as u32;
                taken |= (is_taken as u32) << k;
            }
            let mut slot = before(taken.count_ones()) as usize;
            let chosen = chosen.add(token * limit as usize);
            #[unroll]
            for k in 0..32usize {
                if taken >> k & 1 != 0 {
                    chosen.add(slot).write(places[k]);
                    slot += 1;
                }
            }
        }
    }
}
