use crate::format::SCALE_GROUP;
use crate::threads::in_parallel;

pub mod mxfp4;
mod quantized;

pub fn bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    Bf16,
    F16,
    Int8,
    MxFp8,
    MxFp4,
    Ternary,
}

impl Storage {
    pub fn packing(self) -> u32 {
        match self {
            Storage::Bf16 | Storage::F16 => 1,
            Storage::Int8 | Storage::MxFp8 => 2,
            Storage::MxFp4 => 4,
            Storage::Ternary => 8,
        }
    }
}

#[derive(Clone)]
pub struct Matrix {
    pub storage: Storage,
    pub rows: usize,
    pub cols: usize,
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
}

impl Matrix {
    pub fn stack(parts: Vec<Matrix>) -> Result<Matrix, String> {
        let mut parts = parts.into_iter();
        let mut all = parts.next().ok_or("no matrix to stack")?;
        for part in parts {
            if part.storage != all.storage || part.cols != all.cols {
                return Err(format!(
                    "cannot stack {:?} on {:?}",
                    part.storage, all.storage
                ));
            }
            all.rows += part.rows;
            all.codes.extend(part.codes);
            all.scales.extend(part.scales);
        }
        Ok(all)
    }

    pub fn from_blocks(
        storage: Storage,
        rows: usize,
        cols: usize,
        (scale_bytes, code_bytes): (usize, usize),
        blocks: &[u8],
    ) -> Matrix {
        let count = blocks.len() / (scale_bytes + code_bytes);
        let mut codes = Vec::with_capacity(count * code_bytes);
        let mut scales = Vec::with_capacity(count * scale_bytes);
        for block in blocks.chunks_exact(scale_bytes + code_bytes) {
            scales.extend_from_slice(&block[..scale_bytes]);
            codes.extend_from_slice(&block[scale_bytes..]);
        }
        Matrix {
            storage,
            rows,
            cols,
            codes,
            scales,
        }
    }

    pub fn fill_rows(mut self, multiple: usize) -> Matrix {
        let rows = self.rows.next_multiple_of(multiple);
        for bytes in [&mut self.codes, &mut self.scales] {
            bytes.resize(bytes.len() / self.rows * rows, 0);
        }
        Matrix { rows, ..self }
    }

    pub fn split_columns(&self, cols: usize) -> Vec<Matrix> {
        let parts = self.cols / cols;
        let cut = |bytes: &[u8], part: usize| -> Vec<u8> {
            let row = (bytes.len() / self.rows).max(parts);
            let width = row / parts;
            bytes
                .chunks_exact(row)
                .flat_map(|r| &r[part * width..(part + 1) * width])
                .copied()
                .collect()
        };
        let part = |i| Matrix {
            codes: cut(&self.codes, i),
            scales: cut(&self.scales, i),
            cols,
            ..*self
        };
        (0..parts).map(part).collect()
    }

    pub fn doubled(&self) -> Matrix {
        let row = |row: &[u8], codes: &mut Vec<u8>, scales: &mut Vec<u8>| {
            let widen = |b: &[u8]| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
            let mut rests: Vec<f32> = row.chunks_exact(2).map(widen).collect();
            let start = scales.len();
            scales.extend(rests.chunks_exact(SCALE_GROUP).map(shared_exponent));
            scales.extend_from_within(start..);
            for _ in 0..2 {
                for (i, v) in rests.iter_mut().enumerate() {
                    let scale = f32::from_bits((scales[start + i / SCALE_GROUP] as u32) << 23);
                    let code = to_e4m3(*v / scale);
                    *v -= from_e4m3(code) * scale;
                    codes.push(code);
                }
            }
        };
        let parts = in_parallel(self.rows, |range| {
            let (mut codes, mut scales) = (Vec::new(), Vec::new());
            let bytes = range.start * 2 * self.cols..range.end * 2 * self.cols;
            for one in self.codes[bytes].chunks_exact(2 * self.cols) {
                row(one, &mut codes, &mut scales);
            }
            (codes, scales)
        });
        let (codes, scales): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
        Matrix {
            storage: Storage::MxFp8,
            rows: self.rows,
            cols: 2 * self.cols,
            codes: codes.concat(),
            scales: scales.concat(),
        }
    }

    pub fn convert(self, target: Storage) -> Result<Matrix, String> {
        if self.storage == target {
            return Ok(self);
        }
        if self.storage != Storage::Bf16 {
            return Err(format!("cannot convert {:?} to {target:?}", self.storage));
        }
        if target == Storage::MxFp4 {
            if self.cols == 0
                || !self.cols.is_multiple_of(SCALE_GROUP)
                || self
                    .rows
                    .checked_mul(self.cols)
                    .and_then(|n| n.checked_mul(2))
                    != Some(self.codes.len())
            {
                return Err("MXFP4 needs complete rows of 32-value blocks".into());
            }
            let blocks = mxfp4::encode(&self.codes)?;
            return Ok(Matrix::from_blocks(
                target,
                self.rows,
                self.cols,
                (1, SCALE_GROUP / 2),
                &blocks,
            ));
        }
        let mut codes = Vec::with_capacity(self.rows * self.cols);
        let mut scales = Vec::new();
        for group in self.codes.chunks_exact(2 * SCALE_GROUP) {
            let mut values = [0f32; SCALE_GROUP];
            for (v, b) in values.iter_mut().zip(group.chunks_exact(2)) {
                *v = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
            }
            match target {
                Storage::Int8 => {
                    let top = values.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let scale = top / 127.0;
                    let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };
                    scales.extend((scale as f16).to_le_bytes());
                    codes.extend(values.map(|v| (v * inverse).round() as i8 as u8));
                }
                Storage::MxFp8 => {
                    let exponent = shared_exponent(&values);
                    scales.push(exponent);
                    codes.extend(
                        values.map(|v| to_e4m3(v / f32::from_bits((exponent as u32) << 23))),
                    );
                }
                _ => return Err(format!("no conversion to {target:?}")),
            }
        }
        Ok(Matrix {
            storage: target,
            codes,
            scales,
            ..self
        })
    }
}

fn shared_exponent(group: &[f32]) -> u8 {
    let top = group.iter().fold(0f32, |m, v| m.max(v.abs()));
    if top == 0.0 {
        return 1;
    }
    ((top / 448.0).log2().ceil() as i32 + 127).max(1) as u8
}

pub fn from_e4m3(code: u8) -> f32 {
    let (e, m) = ((code >> 3 & 15) as i32, (code & 7) as f32);
    let size = if e == 0 {
        m / 512.0
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    };
    if code & 0x80 != 0 { -size } else { size }
}

fn to_e4m3(v: f32) -> u8 {
    let sign = if v.is_sign_negative() { 0x80 } else { 0 };
    let size = v.abs().min(448.0);
    if size < 2f32.powi(-6) {
        return sign | (size * 512.0).round_ties_even() as u8;
    }
    let bits = size.to_bits();
    let odd = (bits >> 20) & 1;
    let rounded = (bits + (1 << 19) - 1 + odd) >> 20;
    sign | (rounded - (120 << 3)) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_codes_round_trip() {
        for code in (0..=255u8).filter(|c| c & 0x7f != 0x7f) {
            assert_eq!(to_e4m3(from_e4m3(code)), code);
        }
    }

    #[test]
    fn e4m3_rounds_to_the_nearest_code() {
        for i in 0..100_000 {
            let v = i as f32 * 0.0045;
            let best = (0..0x7fu8).map(from_e4m3).fold(f32::MAX, |b, c| {
                if (c - v).abs() < (b - v).abs() { c } else { b }
            });
            assert_eq!((from_e4m3(to_e4m3(v)) - v).abs(), (best - v).abs(), "{v}");
        }
    }

    #[test]
    fn two_e4m3_codes_hold_a_bf16_value() {
        let (rows, cols) = (4, 64);
        let bits = |i: usize| (((i * 7919 + 13) % 997) as f32 * 0.37 - 180.0).to_bits() >> 16;
        let codes = (0..rows * cols)
            .flat_map(|i| (bits(i) as u16).to_le_bytes())
            .collect();
        let m = Matrix {
            storage: Storage::Bf16,
            rows,
            cols,
            codes,
            scales: Vec::new(),
        };
        let doubled = m.doubled();
        let scale = |at: usize| f32::from_bits((doubled.scales[at / SCALE_GROUP] as u32) << 23);
        let value = |row: usize, col: usize| {
            let at = row * doubled.cols + col;
            from_e4m3(doubled.codes[at]) * scale(at)
        };
        for i in 0..rows * cols {
            let (row, col) = (i / cols, i % cols);
            let v = f32::from_bits(bits(i) << 16);
            let found = value(row, col) + value(row, col + cols);
            let least = scale(row * doubled.cols + col) / 1024.0;
            assert!((found - v).abs() <= least, "{v} became {found}");
        }
    }
}
