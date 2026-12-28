use super::{SCALE_GROUP, in_parallel};

const INPUT: usize = 2 * SCALE_GROUP;
pub const BLOCK: usize = 1 + SCALE_GROUP / 2;
const LEVELS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

#[inline(always)]
fn nearest(x: f32) -> u8 {
    (x > 0.25) as u8
        + (x >= 0.75) as u8
        + (x > 1.25) as u8
        + (x >= 1.75) as u8
        + (x > 2.5) as u8
        + (x >= 3.5) as u8
        + (x > 5.0) as u8
}

fn round(values: &[f32; SCALE_GROUP], factor: f32) -> ([u8; SCALE_GROUP / 2], f32) {
    let mut pairs = [0; SCALE_GROUP / 2];
    let mut error = 0.;
    for (i, &value) in values.iter().enumerate() {
        let scaled = value.abs() * factor;
        let id = nearest(scaled);
        let diff = scaled - LEVELS[id as usize];
        error += diff * diff;
        let sign = (value.to_bits() >> 28) as u8 & 8;
        pairs[i / 2] |= (sign | id) << ((i % 2) * 4);
    }
    (pairs, error / (factor * factor))
}

fn quantize(bytes: &[u8], packed: &mut [u8]) -> Result<(), String> {
    let mut top = 0u16;
    let mut values = [0.; SCALE_GROUP];
    for (v, pair) in values.iter_mut().zip(bytes.chunks_exact(2)) {
        let bits = u16::from_le_bytes([pair[0], pair[1]]);
        top = top.max(bits & 0x7fff);
        *v = f32::from_bits((bits as u32) << 16);
    }
    if top >= 0x7f80 {
        return Err("MXFP4 cannot encode non-finite weights".into());
    }
    let mut exponent = ((top >> 7) as u8).saturating_sub(2).max(1);
    let inverse = f32::from_bits((254 - exponent as u32) << 23);
    for v in &mut values {
        *v *= inverse;
    }
    let (mut codes, error) = round(&values, 1.);
    let peak = f32::from_bits((top as u32) << 16) * inverse;
    if exponent > 1 && peak <= 6.0 {
        let (finer, loss) = round(&values, 2.);
        if loss < error {
            codes = finer;
            exponent -= 1;
        }
    } else if exponent < 252 && peak > 7.0 {
        let (wider, loss) = round(&values, 0.5);
        if loss < error {
            codes = wider;
            exponent += 1;
        }
    }
    packed[0] = exponent;
    packed[1..].copy_from_slice(&codes);
    Ok(())
}

pub fn encode(bf16: &[u8]) -> Result<Vec<u8>, String> {
    if bf16.is_empty() || !bf16.len().is_multiple_of(INPUT) {
        return Err("incomplete MXFP4 group".into());
    }
    let groups = bf16.len() / INPUT;
    let encode_part = |range: std::ops::Range<usize>| -> Result<Vec<u8>, String> {
        let mut out = vec![0; range.len() * BLOCK];
        let input = &bf16[range.start * INPUT..range.end * INPUT];
        for (block, dst) in input.chunks_exact(INPUT).zip(out.chunks_exact_mut(BLOCK)) {
            quantize(block, dst)?;
        }
        Ok(out)
    };
    if groups < 4096 {
        return encode_part(0..groups);
    }
    let parts = in_parallel(groups, encode_part)
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    Ok(parts.concat())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
        values
            .into_iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    #[test]
    fn exact_values_use_low_nibbles_first_and_a_shared_exponent() {
        let values = LEVELS
            .into_iter()
            .chain(LEVELS.map(|v| -v))
            .cycle()
            .take(32);
        let mut bytes = bf16(values.clone());
        bytes.extend(bf16(values.map(|v| v * 0.125)));
        let result = encode(&bytes).unwrap();
        assert_eq!(result[0], 127);
        assert_eq!(result[17], 124);
        assert_eq!(
            &result[1..9],
            &[0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe]
        );
        assert_eq!(result[1..17], result[18..]);
    }

    #[test]
    fn midpoint_ties_choose_even_and_large_values_saturate() {
        for (i, v) in [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
            .into_iter()
            .enumerate()
        {
            assert_eq!(nearest(v), ((i + 1) & !1) as u8);
            assert_eq!(nearest(v - 0.001), i as u8);
            assert_eq!(nearest(v + 0.001), i as u8 + 1);
        }
        assert_eq!(nearest(64.), 7);
    }

    #[test]
    fn block_scale_accounts_for_roundoff_and_outliers() {
        let mut values = [0.25; 32];
        values[0] = 4.;
        assert_eq!(encode(&bf16(values)).unwrap()[0], 126);
        values[0] = 7.875;
        assert_eq!(encode(&bf16(values)).unwrap()[0], 128);
        assert_eq!(encode(&[0; 64]).unwrap()[0], 1);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(encode(&bf16([bad; 32])).is_err());
        }
        assert!(encode(&[0; 63]).is_err());
    }
}
