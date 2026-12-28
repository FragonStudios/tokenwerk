use super::{Matrix, Storage, bf16};
use crate::threads::in_parallel;

fn decode_block(src: &[u8], dst: &mut [u8]) {
    let mut out = 0;
    for (stage, digits) in [(&src[..16], 5), (&src[16..24], 5), (&src[24..26], 4)] {
        let mut power = 1u8;
        for _ in 0..digits {
            for &byte in stage {
                let trit = ((byte.wrapping_mul(power) as u16 * 3) >> 8) as u8;
                dst[out / 4] |= trit << (2 * (out % 4));
                out += 1;
            }
            power *= 3;
        }
    }
}

impl Matrix {
    pub fn ternary(rows: usize, cols: usize, data: &[u8]) -> Result<Self, String> {
        if !cols.is_multiple_of(128) || data.len() != rows * (cols / 128) * 28 {
            return Err("invalid PTQ1_0 shape".into());
        }
        let n = data.len() / 28;
        let chunks = in_parallel(n, |range| {
            let mut codes = vec![0u8; range.len() * 32];
            let mut scales = Vec::with_capacity(range.len() * 2);
            for (block, dst) in range.zip(codes.chunks_exact_mut(32)) {
                let src = &data[block * 28..][..28];
                decode_block(src, dst);
                scales.extend_from_slice(&src[26..]);
            }
            (codes, scales)
        });
        let mut codes = Vec::with_capacity(n * 32);
        let mut scales = Vec::with_capacity(n * 2);
        for (c, s) in chunks {
            codes.extend_from_slice(&c);
            scales.extend_from_slice(&s);
        }
        Ok(Self {
            storage: Storage::Ternary,
            rows,
            cols,
            codes,
            scales,
        })
    }

    pub fn q4(rows: usize, cols: usize, data: &[u8]) -> Result<Self, String> {
        if !cols.is_multiple_of(32) || data.len() != rows * (cols / 32) * 18 {
            return Err("invalid Q4_0 shape".into());
        }
        let mut codes = Vec::with_capacity(rows * cols * 2);
        for block in data.chunks_exact(18) {
            let scale = f16::from_le_bytes([block[0], block[1]]) as f32;
            for shift in [0, 4] {
                for &q in &block[2..] {
                    let value = ((q >> shift) & 15) as f32 - 8.;
                    codes.extend_from_slice(&bf16(scale * value).to_le_bytes());
                }
            }
        }
        Ok(Self {
            storage: Storage::Bf16,
            rows,
            cols,
            codes,
            scales: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptq_preserves_each_trit_and_both_scales() {
        let mut blocks = vec![0u8; 56];
        let mut expected = Vec::new();
        for (i, block) in blocks.chunks_exact_mut(28).enumerate() {
            let mut offset = 0;
            for (width, digits) in [(16, 5), (8, 5), (2, 4)] {
                let mut values = Vec::new();
                for lane in 0..width {
                    let q = (71 * lane + offset + 29 * i) % 3usize.pow(digits);
                    values.push(q);
                    block[offset + lane] = (q * 256).div_ceil(3usize.pow(digits)) as u8;
                }
                for digit in (0..digits).rev() {
                    expected.extend(values.iter().map(|q| (q / 3usize.pow(digit) % 3) as u8));
                }
                offset += width;
            }
            block[26..].copy_from_slice(&((i + 1) as f16).to_le_bytes());
        }
        let m = Matrix::ternary(2, 128, &blocks).unwrap();
        assert_eq!(m.scales, [0, 60, 0, 64]);
        for (i, code) in expected.into_iter().enumerate() {
            assert_eq!((m.codes[i / 4] >> (i % 4 * 2)) & 3, code, "trit {i}");
        }
        assert!(Matrix::ternary(4, 64, &blocks).is_err());
        assert!(Matrix::ternary(2, 128, &blocks[1..]).is_err());
    }

    #[test]
    fn q4_half_rows_use_the_signed_scale() {
        let mut data = (-0.5f16).to_le_bytes().to_vec();
        data.extend((0..16u8).map(|n| n | ((15 - n) << 4)));
        let m = Matrix::q4(1, 32, &data).unwrap();
        for (word, n) in m.codes.chunks_exact(2).zip((0..16).chain((0..16).rev())) {
            let v = f32::from_bits((u16::from_le_bytes([word[0], word[1]]) as u32) << 16);
            assert_eq!(v, (8 - n) as f32 / 2.);
        }
        assert!(Matrix::q4(2, 16, &data).is_err());
    }
}
