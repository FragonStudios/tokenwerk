use super::quantized::bf16;
use super::*;

fn weights(d: &Device, rows: usize, cols: usize) -> Res<(Weights, Vec<f32>)> {
    let codes = (0..rows * cols)
        .flat_map(|i| {
            let number = ((i * 37 + i / 53 * 13) % 127) as f32 - 63.;
            let row = i / cols;
            let shift = row + row / 8 + row / 32 + 2 * (row / (rows / 2));
            let gain = (1 << ((i / 32 + shift) % 4)) as f32;
            bf16(number * gain / 16384.).to_le_bytes()
        })
        .collect();
    let packed = Matrix {
        rows,
        cols,
        storage: Storage::Bf16,
        codes,
        scales: Vec::new(),
    }
    .convert(Storage::MxFp4)?;
    assert_eq!(packed.codes.len(), rows * cols / 2);
    assert_eq!(packed.scales.len(), rows * cols / 32);
    assert!(packed.scales.windows(2).any(|s| s[0] != s[1]));
    let mut expanded = Vec::with_capacity(rows * cols);
    for (group, &exponent) in packed.codes.chunks_exact(16).zip(&packed.scales) {
        let scale = 2f32.powi(i32::from(exponent) - 127);
        for &byte in group {
            for code in [byte & 15, byte >> 4] {
                let magnitude = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][(code & 7) as usize];
                expanded.push(magnitude * if code < 8 { scale } else { -scale });
            }
        }
    }
    Ok((d.upload(&packed)?, expanded))
}

#[test]
#[ignore = "requires CUDA"]
fn vectors_match_expanded_weights_across_partial_groups() -> Res<()> {
    quantized::vectors(weights)
}

#[test]
#[ignore = "requires CUDA"]
fn gemm_matches_expanded_weights_for_both_tiles_and_gate_halves() -> Res<()> {
    quantized::batches(weights)
}
