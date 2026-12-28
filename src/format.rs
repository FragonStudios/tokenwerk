use cuda_device::convert::f32_to_bf16_rne;
use cuda_device::prmt::prmt;
use cuda_device::wmma::{mma_m16n8k16_f32_bf16, mma_m16n8k16_f32_f16};

pub const SCALE_GROUP: usize = 32;

pub trait Core {
    fn round(v: f32) -> u16;
    fn widen(bits: u16) -> f32;
    unsafe fn mma(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4];

    #[inline(always)]
    fn split(v: f32) -> (u16, u16) {
        let high = Self::round(v);
        (high, Self::round(v - Self::widen(high)))
    }
}

pub struct Brain;
pub struct Half;

impl Core for Brain {
    #[inline(always)]
    fn round(v: f32) -> u16 {
        f32_to_bf16_rne(v)
    }

    #[inline(always)]
    fn widen(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    #[inline(always)]
    unsafe fn mma(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
        unsafe { mma_m16n8k16_f32_bf16(c, a, b) }
    }
}

impl Core for Half {
    #[inline(always)]
    fn round(v: f32) -> u16 {
        (v as f16).to_bits()
    }

    #[inline(always)]
    fn widen(bits: u16) -> f32 {
        f16::from_bits(bits) as f32
    }

    #[inline(always)]
    unsafe fn mma(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
        unsafe { mma_m16n8k16_f32_f16(c, a, b) }
    }
}

pub trait Format {
    type Core: Core;
    const PER_WORD: u32;
    const SCALED: bool;
    const PACKING: u32;

    fn value(word: u64, i: u32) -> f32;
    unsafe fn scale(scales: *const u8, group: usize) -> f32;

    #[inline(always)]
    fn pack(v: f32) -> u16 {
        if Self::SCALED {
            (v.to_bits() >> 16) as u16
        } else {
            Self::Core::round(v)
        }
    }
}

pub struct Bf16;
pub struct F16;
pub struct Int8;
pub struct MxFp8;
pub struct MxFp4;
pub struct Ternary;

impl Format for Bf16 {
    type Core = Brain;
    const PER_WORD: u32 = 4;
    const SCALED: bool = false;
    const PACKING: u32 = 1;

    #[inline(always)]
    fn value(word: u64, i: u32) -> f32 {
        Brain::widen((word >> (16 * i)) as u16)
    }

    #[inline(always)]
    unsafe fn scale(_: *const u8, _: usize) -> f32 {
        1.0
    }
}

impl Format for F16 {
    type Core = Half;
    const PER_WORD: u32 = 4;
    const SCALED: bool = false;
    const PACKING: u32 = 1;

    #[inline(always)]
    fn value(word: u64, i: u32) -> f32 {
        Half::widen((word >> (16 * i)) as u16)
    }

    #[inline(always)]
    unsafe fn scale(_: *const u8, _: usize) -> f32 {
        1.0
    }
}

impl Format for Int8 {
    type Core = Brain;
    const PER_WORD: u32 = 8;
    const SCALED: bool = true;
    const PACKING: u32 = 2;

    #[inline(always)]
    fn value(word: u64, i: u32) -> f32 {
        (word >> (8 * i)) as u8 as i8 as f32
    }

    #[inline(always)]
    unsafe fn scale(scales: *const u8, group: usize) -> f32 {
        unsafe { Half::widen((scales as *const u16).add(group).read()) }
    }
}

impl Format for MxFp8 {
    type Core = Brain;
    const PER_WORD: u32 = 8;
    const SCALED: bool = true;
    const PACKING: u32 = 2;

    #[inline(always)]
    fn value(word: u64, i: u32) -> f32 {
        const FROM_E4M3: f32 = f32::from_bits((127 + 120) << 23);
        let code = (word >> (8 * i)) as u32;
        let size = f32::from_bits((code & 0x7f) << 20) * FROM_E4M3;
        f32::from_bits(size.to_bits() | (code & 0x80) << 24)
    }

    #[inline(always)]
    unsafe fn scale(scales: *const u8, group: usize) -> f32 {
        unsafe { f32::from_bits((scales.add(group).read() as u32) << 23) }
    }
}

impl Format for MxFp4 {
    type Core = Brain;
    const PER_WORD: u32 = 16;
    const SCALED: bool = true;
    const PACKING: u32 = 4;

    #[inline(always)]
    fn value(word: u64, i: u32) -> f32 {
        let code = (word >> (4 * i)) as u32;
        let magnitude = code & 7;
        let bits = if magnitude < 2 {
            magnitude * 0x3f00_0000
        } else {
            (magnitude + 252) << 22
        };
        f32::from_bits(bits | (code & 8) << 28)
    }

    #[inline(always)]
    unsafe fn scale(scales: *const u8, group: usize) -> f32 {
        let exponent = unsafe { scales.add(group).read() };
        match exponent {
            0 => f32::from_bits(1 << 22),
            255 => f32::NAN,
            _ => f32::from_bits((exponent as u32) << 23),
        }
    }
}

impl Format for Ternary {
    type Core = Brain;
    const PER_WORD: u32 = 32;
    const SCALED: bool = true;
    const PACKING: u32 = 8;

    #[inline(always)]
    fn value(word: u64, i: u32) -> f32 {
        ((word >> (2 * i)) as u32 & 3) as f32 - 1.0
    }

    #[inline(always)]
    unsafe fn scale(scales: *const u8, group: usize) -> f32 {
        unsafe { Int8::scale(scales, group >> 2) }
    }
}

pub const E4M3_MAX: f32 = 448.0;

#[inline(always)]
pub fn code_e4m3(v: f32) -> (u8, f32) {
    const SMALLEST_NORMAL: f32 = 0.015625;
    const WHOLE: f32 = 12_582_912.0;
    let size = v.abs().min(E4M3_MAX);
    let bits = size.to_bits();
    let normal = (bits + 0x7_ffff + (bits >> 20 & 1)) >> 20;
    let small = size * 512.0 + WHOLE;
    let (code, size) = if size < SMALLEST_NORMAL {
        (small.to_bits() & 15, (small - WHOLE) * (1.0 / 512.0))
    } else {
        (normal - (120 << 3), f32::from_bits(normal << 20))
    };
    let sign = v.to_bits() >> 31;
    (
        (code | sign << 7) as u8,
        f32::from_bits(size.to_bits() | sign << 31),
    )
}

#[inline(always)]
pub fn widen_half_bytes(four: u32) -> u32 {
    let sizes = prmt(0x3c38_3000, 0x4c48_4440, four & 0x7777);
    sizes | prmt(0x0000_8000, 0, four >> 3 & 0x1111)
}

#[inline(always)]
pub fn power_scale(top: f32) -> f32 {
    let bits = (top * (1.0 / E4M3_MAX)).to_bits();
    f32::from_bits((bits + 0x7f_ffff) & 0x7f80_0000)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_values_stay_and_others_round_to_the_nearest() {
        let rounded = |v: f32| code_e4m3(v).1;
        let values: Vec<f32> = (0..0x7fu64).map(|code| MxFp8::value(code, 0)).collect();
        for &v in &values {
            assert_eq!((rounded(v), rounded(-v)), (v, -v));
        }
        for i in 0..100_000 {
            let v = i as f32 * 0.0045;
            let nearest = values
                .iter()
                .fold(f32::MAX, |best, c| best.min((c - v).abs()));
            assert_eq!((rounded(v) - v).abs(), nearest, "{v}");
        }
    }

    #[test]
    fn codes_are_the_rounded_values() {
        for i in 0..100_000 {
            let v = (i as f32 - 50_000.0) * 0.009;
            let (code, value) = code_e4m3(v);
            assert_eq!(value, MxFp8::value(code as u64, 0), "{v}");
        }
    }

    #[test]
    fn power_scale_is_the_next_power_of_two() {
        assert_eq!(
            (power_scale(0.0), power_scale(448.0), power_scale(449.0)),
            (0.0, 1.0, 2.0)
        );
    }

    #[test]
    fn exact_formats_pack_without_rounding() {
        for code in (0..=255u64).filter(|c| c & 0x7f != 0x7f) {
            for exponent in [40u32, 100, 127, 150] {
                let v = MxFp8::value(code, 0) * f32::from_bits(exponent << 23);
                assert_eq!(MxFp8::pack(v), Brain::round(v));
            }
        }
    }
}
