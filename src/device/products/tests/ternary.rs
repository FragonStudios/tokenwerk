use super::*;

fn weights(d: &Device, rows: usize, cols: usize) -> Res<(Weights, Vec<f32>)> {
    let mut codes = Vec::with_capacity(rows * cols / 4);
    let mut scales = Vec::with_capacity(rows * cols / 64);
    let mut expanded = Vec::with_capacity(rows * cols);
    for group in 0..rows * cols / 128 {
        let row = group * 128 / cols;
        let shift = group * 7 + row / 8 + row / 32 + 2 * (row / (rows / 2));
        let scale = (1 + shift % 15) as f32 / 2048.;
        scales.extend_from_slice(&(scale as f16).to_bits().to_le_bytes());
        for byte in 0..32 {
            let mut packed = 0u8;
            for lane in 0..4 {
                let i = group * 128 + byte * 4 + lane;
                let code = (i * 13 + i / 7 + i / 29 + row) % 3;
                expanded.push([-scale, 0., scale][code]);
                packed |= (code as u8) << (2 * lane);
            }
            codes.push(packed);
        }
    }
    let matrix = Matrix {
        rows,
        cols,
        storage: Storage::Ternary,
        codes,
        scales,
    };
    Ok((d.upload(&matrix)?, expanded))
}

#[test]
#[ignore = "requires CUDA"]
fn vectors_match_ternary_reference_across_partial_groups() -> Res<()> {
    quantized::vectors(weights)
}

#[test]
#[ignore = "requires CUDA"]
fn gemm_matches_ternary_reference_on_both_tiles_and_gate_halves() -> Res<()> {
    quantized::batches(weights)
}

#[test]
#[ignore = "requires CUDA"]
fn embeddings_and_tied_output_head_use_identical_ternary_rows() -> Res<()> {
    let (rows, cols) = (1024, 1024);
    let d = Device::open(1e-6, rows)?;
    let (table, expanded) = weights(&d, rows, cols)?;
    let tokens = [1023u32, 0, 514, 1023];
    let ids = DeviceBuffer::from_host(d.now(), &tokens)?;
    let out = d.zeroed(tokens.len() * cols)?;
    d.embed(&table, ptr(&ids), tokens.len(), ptr(&out))?;
    let got = out.to_host_vec(d.now())?;
    for (values, token) in got.chunks_exact(cols).zip(tokens) {
        let start = token as usize * cols;
        assert_eq!(values, &expanded[start..start + cols]);
    }
    let best = d.greedy(&table, ptr(&out), None)? as usize;
    let scores = d.logits.to_host_vec(d.now())?;
    let state = &expanded[(rows - 1) * cols..];
    for (i, row) in expanded.chunks_exact(cols).enumerate() {
        let dot: f32 = row.iter().zip(state).map(|(w, x)| w * x).sum();
        assert_eq!(scores[i], dot, "logit {i}");
        assert!(scores[best] >= dot);
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn inverse_embedding_and_signed_products_cancel_per_block() -> Res<()> {
    let (rows, cols) = (128, 2048);
    let d = Device::open(1e-6, rows)?;
    let (mut table, expanded) = weights(&d, rows, cols)?;
    let tokens = [4u32, 97, 0];
    let signs: Vec<_> = (0..cols)
        .map(|i| {
            if (i + i / 19 + i / 101) % 3 == 0 {
                -1
            } else {
                1
            }
        })
        .collect();
    assert!(
        d.attach_signs(&mut table, &signs[1..], tokens.len() * cols)
            .is_err()
    );
    d.attach_signs(&mut table, &signs, 128 * cols)?;
    let ids = DeviceBuffer::from_host(d.now(), &tokens)?;
    let out = d.zeroed(tokens.len() * cols)?;
    d.embed(&table, ptr(&ids), tokens.len(), ptr(&out))?;
    let actual = out.to_host_vec(d.now())?;
    for (values, token) in actual.chunks_exact(cols).zip(tokens) {
        let at = token as usize * cols;
        for &i in &[0usize, 1, 23, 1023, 1024, 1947, 2047] {
            let base = at + i / 1024 * 1024;
            let v: f32 = expanded[base..base + 1024]
                .iter()
                .enumerate()
                .map(|(j, &x)| if (j & i).count_ones() % 2 == 0 { x } else { -x })
                .sum();
            assert_eq!(values[i], v * signs[i] as f32 / 32.);
        }
    }
    d.vectors(
        tokens.len(),
        Single {
            name: "scores",
            weights: &table,
            input: ptr(&out),
            norm: None,
            mode: crate::kernels::PLAIN,
            output: ptr(&d.logits),
            finish: crate::kernels::STORE,
        },
    )?;
    let scores = d.logits.to_host_vec(d.now())?;
    let high = d.zeroed(tokens.len() * cols)?;
    let low = d.zeroed(tokens.len() * cols)?;
    unsafe {
        d.dense.split_input::<Brain>(
            d.now(),
            grid(tokens.len(), BLOCK),
            ptr(&out),
            ptr(&high),
            ptr(&low),
            cols as u32,
        )?;
    }
    let batch = d.zeroed(128 * rows)?;
    d.gemm(
        tokens.len(),
        Batch {
            name: "rotated",
            weights: &table,
            input: (ptr(&high), ptr(&low)),
            stride: cols,
            output: ptr(&batch),
            gated: (null_mut(), null_mut()),
            finish: STORE,
        },
    )?;
    let batch = batch.to_host_vec(d.now())?;
    assert_eq!(
        &batch[..tokens.len() * rows],
        &scores[..tokens.len() * rows]
    );
    for (values, token) in scores.chunks_exact(rows).zip(tokens) {
        let at = token as usize * cols;
        for (v, row) in values.iter().zip(expanded.chunks_exact(cols)) {
            let dot: f32 = row
                .iter()
                .zip(&expanded[at..at + cols])
                .map(|(a, b)| a * b)
                .sum();
            assert_eq!(*v, dot);
        }
    }
    Ok(())
}
