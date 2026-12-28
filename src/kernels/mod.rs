pub mod attention;
pub mod choose;
pub mod choose_once;
pub mod clusters;
pub mod columns;
pub mod delta;
pub mod delta_few;
pub mod dense;
pub mod expert_up;
pub mod experts;
pub mod fast;
pub mod gated_attention;
pub mod gather;
pub mod limits;
pub mod outline;
pub mod packed;
pub mod pairs;
pub mod recall;
pub mod recurrent;
pub mod rotate;
pub mod rounded;
pub mod search;
pub mod sheets;
pub mod sparse;
pub mod streams;
pub mod thin;
pub mod tiles;
pub mod unpack;
pub mod vision;
pub mod whole;

use crate::format::{Format, MxFp8, SCALE_GROUP, code_e4m3, power_scale};
use cuda_device::convert::cvt_rn_satfinite_e4m3x2_f32;
use cuda_device::float::{ex2_approx_ftz_f32, rcp_approx_ftz_f32};
use cuda_device::prmt::prmt;
use cuda_device::{thread, warp};

macro_rules! repeat {
    ($k:ident $body:block $($i:literal)*) => {
        $({
            let $k = $i as usize;
            $body
        })*
    };
}

macro_rules! four {
    ($k:ident $body:block) => {
        $crate::kernels::repeat!($k $body 0 1 2 3)
    };
}

macro_rules! eight {
    ($k:ident $body:block) => {
        $crate::kernels::repeat!($k $body 0 1 2 3 4 5 6 7)
    };
}

pub(crate) use {eight, four, repeat};

pub const BLOCK: u32 = 256;
pub const WARPS: u32 = BLOCK / 32;
pub const MAX_COLS: usize = 4096;
pub const MAX_KEYS: usize = 4096;
pub const HEAD: u32 = 128;
pub const PICK: u32 = 1024;

pub const TILE_ROWS: u32 = 128;
pub const GAP: u32 = 16;
pub const WARP_TOKENS: u32 = 32;
pub const STORE: u32 = 0;
pub const ADD: u32 = 1;
pub const GATE: u32 = 2;
pub const BEND: u32 = 3;
pub const TOP: u32 = 4;
pub const LEAN: u32 = 5;
pub const LEAN_ADD: u32 = 6;

pub const PLAIN: u32 = 0;
pub const NORM: u32 = 1;
pub const SILU: u32 = 2;

pub const ATTEND_BLOCK: u32 = 128;
pub const GROUP: u32 = 16;
pub const MAX_PARTS: usize = 64;

#[inline(always)]
pub fn warp_sum(v: f32) -> f32 {
    let v = v + warp::shuffle_xor_f32(v, 16);
    let v = v + warp::shuffle_xor_f32(v, 8);
    let v = v + warp::shuffle_xor_f32(v, 4);
    let v = v + warp::shuffle_xor_f32(v, 2);
    v + warp::shuffle_xor_f32(v, 1)
}

#[inline(always)]
pub fn warp_best(mut value: f32, mut id: u32) -> (f32, u32) {
    let mut distance = 16;
    while distance > 0 {
        let other = warp::shuffle_xor_f32(value, distance);
        let other_id = warp::shuffle_xor(id, distance);
        if other > value || (other == value && other_id < id) {
            value = other;
            id = other_id;
        }
        distance >>= 1;
    }
    (value, id)
}

#[inline(always)]
pub fn warp_max(v: f32) -> f32 {
    let v = v.max(warp::shuffle_xor_f32(v, 16));
    let v = v.max(warp::shuffle_xor_f32(v, 8));
    let v = v.max(warp::shuffle_xor_f32(v, 4));
    let v = v.max(warp::shuffle_xor_f32(v, 2));
    v.max(warp::shuffle_xor_f32(v, 1))
}

macro_rules! fold {
    ($v:ident, $lane:expr) => {
        fold!($v, $lane, 16, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
        fold!($v, $lane, 8, 0 1 2 3 4 5 6 7);
        fold!($v, $lane, 4, 0 1 2 3);
        fold!($v, $lane, 2, 0 1);
        fold!($v, $lane, 1, 0);
    };
    ($v:ident, $lane:expr, $half:literal, $($k:literal)*) => {
        let upper = $lane & $half != 0;
        $({
            let (low, high) = ($v[$k], $v[$k + $half]);
            let (keep, send) = if upper { (high, low) } else { (low, high) };
            $v[$k] = keep + warp::shuffle_xor_f32(send, $half);
        })*
    };
}
pub(crate) use fold;

pub const LIFT: f32 = f32::from_bits((127 + 60) << 23);

#[inline(always)]
pub fn sunk(word: u32) -> [f32; 4] {
    let one = |word: u32| f32::from_bits((word as i32 >> 4) as u32 & 0x87f0_0000);
    [one(word << 24), one(word << 16), one(word << 8), one(word)]
}

#[inline(always)]
pub unsafe fn sunk_codes(p: *const u8) -> [f32; 8] {
    let [low, high] = unsafe { (p as *const TwoWords).read() }.0;
    let ([a, b, c, d], [e, f, g, h]) = (sunk(low), sunk(high));
    [a, b, c, d, e, f, g, h]
}

#[derive(Clone, Copy)]
#[repr(C, align(8))]
pub struct TwoWords(pub [u32; 2]);

pub const FINER: f32 = 16.0;

#[inline(always)]
pub unsafe fn spread(digits: *mut u8, apart: usize, count: u32, v: f32) {
    unsafe {
        let (code, value) = code_e4m3(v);
        digits.write(code);
        let rest = (v - value) * FINER;
        let (code, value) = code_e4m3(rest);
        digits.add(apart).write(code);
        let rest = (rest - value) * FINER;
        let (code, value) = code_e4m3(rest);
        digits.add(2 * apart).write(code);
        if count > 3 {
            digits
                .add(3 * apart)
                .write(code_e4m3((rest - value) * FINER).0);
        }
    }
}

#[inline(always)]
pub fn scale_code(top: f32) -> (u8, f32) {
    let exponent = power_scale(top).to_bits() >> 23;
    let inverse = if exponent == 0 { 0 } else { 254 - exponent };
    (exponent as u8, f32::from_bits(inverse << 23))
}

#[inline(always)]
pub fn near_codes(a: f32, b: f32) -> [u8; 2] {
    let two = cvt_rn_satfinite_e4m3x2_f32(a, b);
    [two as u8, (two >> 8) as u8]
}

#[inline(always)]
pub unsafe fn round_group(v: f32, code: *mut u8, scale: *mut u8) -> f32 {
    let (exponent, inverse) = scale_code(warp_max(v.abs()));
    let [rounded, _] = near_codes(v * inverse, 0.0);
    unsafe {
        code.write(rounded);
        if warp::lane_id() == 0 {
            scale.write(exponent);
        }
    }
    v - MxFp8::value(rounded as u64, 0) * f32::from_bits((exponent as u32) << 23)
}

#[inline(always)]
pub fn in_line([low, high]: [[u8; 2]; 2]) -> u32 {
    let group = warp::lane_id() / 4;
    let own = u32::from_le_bytes([low[0], low[1], high[0], high[1]]);
    let other = warp::shuffle_xor(own, 8);
    let own = prmt(own, other, if group & 2 == 0 { 0x5410 } else { 0x3276 });
    let other = warp::shuffle_xor(own, 4);
    prmt(own, other, if group & 1 == 0 { 0x6240 } else { 0x3715 })
}

#[inline(always)]
pub unsafe fn round_twice(v: f32, code: *mut u8, scale: *mut u8, rest: usize) {
    unsafe {
        let left = round_group(v, code, scale);
        if rest > 0 {
            round_group(left, code.add(rest), scale.add(rest / 32));
        }
    }
}

#[inline(always)]
pub unsafe fn sum8(p: *const f32, step: usize) -> f32 {
    unsafe {
        let a = p.read() + p.add(step).read();
        let b = p.add(2 * step).read() + p.add(3 * step).read();
        let c = p.add(4 * step).read() + p.add(5 * step).read();
        let d = p.add(6 * step).read() + p.add(7 * step).read();
        a + b + c + d
    }
}

#[inline(always)]
pub unsafe fn block_sum(v: f32, sums: *mut f32) -> f32 {
    let tid = thread::threadIdx_x() as usize;
    let v = warp_sum(v);
    unsafe {
        if tid % 32 == 0 {
            sums.add(tid / 32).write(v);
        }
        thread::sync_threads();
        sum8(sums, 1)
    }
}

#[inline(always)]
pub unsafe fn block_max(v: f32, tops: *mut f32) -> f32 {
    let tid = thread::threadIdx_x() as usize;
    let v = warp_max(v);
    unsafe {
        if tid % 32 == 0 {
            tops.add(tid / 32).write(v);
        }
        thread::sync_threads();
        let top = |i: usize| tops.add(i).read();
        let low = top(0).max(top(1)).max(top(2).max(top(3)));
        low.max(top(4).max(top(5)).max(top(6).max(top(7))))
    }
}

#[inline(always)]
pub unsafe fn top4(p: *const f32, step: usize) -> f32 {
    unsafe {
        let near = p.read().max(p.add(step).read());
        near.max(p.add(2 * step).read().max(p.add(3 * step).read()))
    }
}

#[inline(always)]
pub unsafe fn rms_scale(x: *const f32, n: u32, eps: f32, sums: *mut f32) -> f32 {
    let tid = thread::threadIdx_x();
    unsafe {
        let mut sum = 0.0f32;
        let mut i = tid;
        while i < n {
            let v = x.add(i as usize).read();
            sum += v * v;
            i += BLOCK;
        }
        1.0 / (block_sum(sum, sums) / n as f32 + eps).sqrt()
    }
}

#[inline(always)]
pub unsafe fn input(x: *const f32, norm: *const f32, i: u32, n: u32, mode: u32, scale: f32) -> f32 {
    unsafe {
        let v = x.add(i as usize).read();
        if mode == NORM {
            v * scale * norm.add(i as usize).read()
        } else if mode == SILU {
            v / (1.0 + (-v).exp()) * x.add((i + n) as usize).read()
        } else {
            v
        }
    }
}

pub const ROW_WORDS: usize = 4;

#[inline(always)]
pub unsafe fn row_of(table: *const u32, row: u32, before: u32) -> (u32, u32, usize) {
    if table.is_null() {
        return (0, before + row, 0);
    }
    unsafe {
        let own = table.add(row as usize * ROW_WORDS);
        (own.read(), own.add(1).read(), own.add(2).read() as usize)
    }
}

pub const CLAMP: f32 = 16.0;

#[inline(always)]
pub fn relu2_near(v: f32) -> f32 {
    const PACE: f32 = 2.0 / CLAMP * core::f32::consts::LOG2_E;
    let grown = ex2_approx_ftz_f32(v.max(0.0) * PACE);
    let bent = CLAMP - 2.0 * CLAMP * rcp_approx_ftz_f32(grown + 1.0);
    bent * bent
}

#[inline(always)]
pub fn relu2(v: f32) -> f32 {
    let grown = (v.max(0.0) * (2.0 / CLAMP)).exp_m1();
    let bent = CLAMP * grown / (grown + 2.0);
    if v >= 5.0 * CLAMP {
        CLAMP * CLAMP
    } else {
        bent * bent
    }
}

#[inline(always)]
pub fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

#[inline(always)]
pub unsafe fn read_words(p: *const u64, full: bool) -> [u64; 4] {
    unsafe {
        let (a, b) = (p.read(), p.add(32).read());
        if full {
            [a, b, p.add(64).read(), p.add(96).read()]
        } else {
            [a, b, 0, 0]
        }
    }
}

#[inline(always)]
pub unsafe fn read_scales<F: Format>(scales: *const u8, first: usize, full: bool) -> [f32; 4] {
    let step = 32 * F::PER_WORD as usize;
    let at = |k: usize| unsafe { F::scale(scales, (first + k * step) / SCALE_GROUP) };
    if full {
        [at(0), at(1), at(2), at(3)]
    } else {
        [at(0), at(1), 0.0, 0.0]
    }
}

#[inline(always)]
pub unsafe fn dot<F: Format>(word: u64, x: *const f32, scale: f32, sum: f32) -> f32 {
    let mut part = if F::SCALED { 0.0 } else { sum };
    macro_rules! add {
        ($($i:literal)*) => {$(
            if $i < F::PER_WORD {
                part += F::value(word, $i) * unsafe { x.add($i as usize).read() };
            }
        )*};
    }
    add!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
    add!(16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31);
    if F::SCALED { sum + part * scale } else { part }
}

#[derive(Clone, Copy)]
#[repr(C, align(8))]
pub struct Two(pub [f32; 2]);

#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct Four(pub [f32; 4]);

pub const ROUND: usize = 8;
const _: () = assert!(
    ROUND == 8,
    "products, hold and held have forms for 1, 2, 4 and 8 rows"
);

#[inline(always)]
pub unsafe fn hold<const T: usize>(held: *mut u8, at: usize, v: [f32; ROUND]) {
    unsafe {
        if T == 1 {
            (held as *mut f32).add(at).write(v[0]);
        } else if T == 2 {
            (held as *mut Two).add(at).write(Two([v[0], v[1]]));
        } else {
            let to = (held as *mut Four).add(at * T / 4);
            to.write(Four([v[0], v[1], v[2], v[3]]));
            if T > 4 {
                to.add(1).write(Four([v[4], v[5], v[6], v[7]]));
            }
        }
    }
}

#[inline(always)]
pub unsafe fn held<const T: usize>(held: *const u8, at: usize) -> [f32; ROUND] {
    unsafe {
        let mut all = [0.0f32; ROUND];
        if T == 1 {
            all[0] = (held as *const f32).add(at).read();
        } else if T == 2 {
            [all[0], all[1]] = (held as *const Two).add(at).read().0;
        } else {
            let from = (held as *const Four).add(at * T / 4);
            [all[0], all[1], all[2], all[3]] = from.read().0;
            if T > 4 {
                [all[4], all[5], all[6], all[7]] = from.add(1).read().0;
            }
        }
        all
    }
}

#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct FourWords(pub [u32; 4]);

#[inline(always)]
pub fn both(a: f32, b: f32) -> u32 {
    a.to_bits() >> 16 | b.to_bits() & 0xffff_0000
}

#[inline(always)]
pub fn dot4(a: [f32; 4], b: [f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

#[inline(always)]
pub unsafe fn weight_fragment(w: *const u32, pitch: usize) -> [u32; 4] {
    unsafe {
        let below = w.add(8 * pitch);
        [w.read(), below.read(), w.add(4).read(), below.add(4).read()]
    }
}
