use super::{BLOCK, block_max, block_sum, round_twice, spread};
use crate::format::{Brain, Core, power_scale};
use cuda_device::float::{fma_rn_f32, mul_rn_f32};
use cuda_device::{SharedArray, kernel, launch_bounds, thread};
use cuda_host::cuda_module;

pub const PARTS: usize = 3;
pub const FULL: u32 = 0;
pub const BRAIN: u32 = 1;
const DEEP: usize = 12;

macro_rules! deep {
    ($k:ident $body:block) => {
        deep!($k $body 0 1 2 3 4 5 6 7 8 9 10 11)
    };
    ($k:ident $body:block $($i:literal)*) => {
        $({
            let $k = $i as usize;
            $body
        })*
    };
}

#[cuda_module]
pub mod gpu {
    use super::*;

    #[inline(always)]
    unsafe fn read_all(from: *const f32, n: u32) -> [f32; DEEP] {
        let mut read = [0.0f32; DEEP];
        deep!(k {
            if k as u32 * BLOCK < n {
                read[k] = unsafe { from.add(k * BLOCK as usize).read() };
            }
        });
        read
    }

    #[inline(always)]
    unsafe fn read_lean(from: *const u16, n: u32) -> [f32; DEEP] {
        let mut read = [0.0f32; DEEP];
        deep!(k {
            if k as u32 * BLOCK < n {
                read[k] = Brain::widen(unsafe { from.add(k * BLOCK as usize).read() });
            }
        });
        read
    }

    #[inline(always)]
    unsafe fn read_stream<const FORM: u32>(streams: *const f32, at: usize, n: u32) -> [f32; DEEP] {
        unsafe {
            if FORM == FULL {
                read_all(streams.add(at), n)
            } else {
                read_lean((streams as *const u16).add(at), n)
            }
        }
    }

    #[inline(always)]
    unsafe fn write_stream<const FORM: u32>(streams: *mut f32, at: usize, v: f32) {
        unsafe {
            if FORM == FULL {
                streams.add(at).write(v);
            } else {
                (streams as *mut u16).add(at).write(Brain::round(v));
            }
        }
    }

    #[derive(Clone, Copy)]
    struct Target {
        norm: *const f32,
        out: *mut f32,
        digits: *mut u8,
        tops: *mut f32,
        whole: *mut u16,
        rest: u32,
        digit_count: u32,
    }

    #[inline(always)]
    unsafe fn settle(values: [f32; DEEP], n: u32, eps: f32, sums: *mut f32, to: Target) {
        let tid = thread::threadIdx_x() as usize;
        let token = thread::blockIdx_x() as usize;
        let row = token * n as usize;
        let mut values = values;
        unsafe {
            let [first, second, ..] = values;
            let mut square = fma_rn_f32(first, first, mul_rn_f32(second, second));
            deep!(k {
                if k > 1 {
                    square = fma_rn_f32(values[k], values[k], square);
                }
            });
            let norms = read_all(to.norm.add(tid), n);
            let scale = 1.0 / (block_sum(square, sums) / n as f32 + eps).sqrt();
            let mut top = 0.0f32;
            deep!(k {
                values[k] *= scale * norms[k];
                top = top.max(values[k].abs());
            });
            if !to.out.is_null() {
                deep!(k {
                    if k as u32 * BLOCK < n {
                        to.out.add(row + tid + k * BLOCK as usize).write(values[k]);
                    }
                });
            }
            thread::sync_threads();
            if !to.whole.is_null() {
                deep!(k {
                    if k as u32 * BLOCK < n {
                        let to = to.whole.add(row + tid + k * BLOCK as usize);
                        to.write(Brain::round(values[k]));
                    }
                });
            }
            if !to.digits.is_null() && to.digit_count == 1 {
                let (codes, scales) = (to.digits.add(row), (to.tops as *mut u8).add(row / 32));
                let rest = to.rest as usize;
                deep!(k {
                    if k as u32 * BLOCK < n {
                        let i = tid + k * BLOCK as usize;
                        round_twice(values[k], codes.add(i), scales.add(i / 32), rest);
                    }
                });
            } else if !to.digits.is_null() {
                let step = power_scale(block_max(top, sums));
                if tid == 0 {
                    to.tops.add(token).write(step);
                }
                let inverse = if step == 0.0 { 0.0 } else { 1.0 / step };
                let digits = to.digits.add(row * to.digit_count as usize + tid);
                deep!(k {
                    if k as u32 * BLOCK < n {
                        let v = values[k] * inverse;
                        spread(digits.add(k * BLOCK as usize), n as usize, to.digit_count, v);
                    }
                });
                thread::sync_threads();
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(512)]
    pub unsafe fn mix(
        parts: *const f32,
        is_lean: u32,
        apart: u32,
        places: *const u32,
        shares: *const f32,
        norm: *const f32,
        out: *mut f32,
        digits: *mut u8,
        tops: *mut f32,
        whole: *mut u16,
        digit_count: u32,
        count: u32,
        n: u32,
        eps: f32,
    ) {
        static mut S: SharedArray<f32, 8> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x();
        let token = thread::blockIdx_x();
        unsafe {
            let mut values = [0.0f32; DEEP];
            let mut part = 0;
            while part < count {
                let (from, share) = if places.is_null() {
                    (part as usize * apart as usize + (token * n) as usize, part)
                } else {
                    let pair = token * count + part;
                    (places.add(pair as usize).read() as usize * n as usize, pair)
                };
                let share = shares.add(share as usize).read();
                let at = from + tid as usize;
                let read = if is_lean != 0 {
                    read_lean((parts as *const u16).add(at), n)
                } else {
                    read_all(parts.add(at), n)
                };
                #[unroll]
                for k in 0..DEEP {
                    values[k] = fma_rn_f32(read[k], share, values[k]);
                }
                part += 1;
            }
            let to = Target {
                norm,
                out,
                digits,
                tops,
                whole,
                rest: 0,
                digit_count,
            };
            settle(values, n, eps, SharedArray::as_raw_mut_ptr(&raw mut S), to);
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(1024)]
    pub unsafe fn flow<const FORM: u32>(
        streams: *mut f32,
        apart: u32,
        update: *const f32,
        beside: *const f32,
        keep: *const f32,
        take: *const f32,
        first_shares: *const f32,
        first_norm: *const f32,
        first_out: *mut f32,
        first_digits: *mut u8,
        first_tops: *mut f32,
        first_whole: *mut u16,
        first_rest: u32,
        second_shares: *const f32,
        second_norm: *const f32,
        second_out: *mut f32,
        second_digits: *mut u8,
        second_tops: *mut f32,
        second_whole: *mut u16,
        second_rest: u32,
        digit_count: u32,
        is_start: u32,
        n: u32,
        eps: f32,
    ) {
        static mut S: SharedArray<f32, 8> = SharedArray::UNINIT;
        let at = (thread::blockIdx_x() * n + thread::threadIdx_x()) as usize;
        unsafe {
            let sums = SharedArray::as_raw_mut_ptr(&raw mut S);
            let mut held = [[0.0f32; DEEP]; PARTS];
            #[unroll]
            for part in 0..PARTS {
                held[part] = read_stream::<FORM>(streams, part * apart as usize + at, n);
            }
            if !update.is_null() {
                let mut change = if FORM == BRAIN && is_start == 0 {
                    read_lean((update as *const u16).add(at), n)
                } else {
                    read_all(update.add(at), n)
                };
                if FORM == FULL && !beside.is_null() {
                    let more = read_all(beside.add(at), n);
                    deep!(k {
                        change[k] += more[k];
                    });
                }
                #[unroll]
                for part in 0..PARTS {
                    let (keep, take) = (keep.add(part).read(), take.add(part).read());
                    #[unroll]
                    for k in 0..DEEP {
                        let before = if is_start != 0 { 0.0 } else { held[part][k] };
                        held[part][k] = before * keep + change[k] * take;
                        if k as u32 * BLOCK < n {
                            let to = part * apart as usize + at + k * BLOCK as usize;
                            write_stream::<FORM>(streams, to, held[part][k]);
                        }
                    }
                }
            }
            let mixed = |shares: *const f32| {
                let mut values = [0.0f32; DEEP];
                #[unroll]
                for part in 0..PARTS {
                    let share = shares.add(part).read();
                    #[unroll]
                    for k in 0..DEEP {
                        values[k] += held[part][k] * share;
                    }
                }
                values
            };
            let (norm, out, digits, tops) = (first_norm, first_out, first_digits, first_tops);
            let (whole, rest) = (first_whole, first_rest);
            let first = Target {
                norm,
                out,
                digits,
                tops,
                whole,
                rest,
                digit_count,
            };
            settle(mixed(first_shares), n, eps, sums, first);
            if !second_shares.is_null() {
                let (norm, out, digits, tops) =
                    (second_norm, second_out, second_digits, second_tops);
                let (whole, rest) = (second_whole, second_rest);
                let second = Target {
                    norm,
                    out,
                    digits,
                    tops,
                    whole,
                    rest,
                    digit_count,
                };
                settle(mixed(second_shares), n, eps, sums, second);
            }
        }
    }

    #[kernel(unchecked_indexing)]
    pub unsafe fn blend(
        streams: *mut f32,
        update: *const f32,
        beside: *const f32,
        keep: *const f32,
        take: *const f32,
        count: u32,
        n: u32,
    ) {
        let i = thread::blockIdx_x() * BLOCK + thread::threadIdx_x();
        unsafe {
            let mut update = update.add(i as usize).read();
            if !beside.is_null() {
                update += beside.add(i as usize).read();
            }
            let mut stream = 0;
            while stream < count {
                let p = streams.add((stream * n + i) as usize);
                let (keep, take) = (keep.add(stream as usize), take.add(stream as usize));
                p.write(p.read() * keep.read() + update * take.read());
                stream += 1;
            }
        }
    }
}
