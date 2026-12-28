use super::*;

const WIDTHS: [usize; 3] = [1024, 5120, 17408];

pub(super) fn bf16(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

type Fixture = fn(&Device, usize, usize) -> Res<(Weights, Vec<f32>)>;

fn close(got: f32, want: f32, cols: usize, mode: u32, i: usize) {
    assert!(
        (got - want).abs() <= 0.00005 * (1. + want.abs()),
        "width {cols}, mode {mode}, index {i}: {got} vs {want}"
    );
}

pub(super) fn vectors(weights: Fixture) -> Res<()> {
    let rows = 2 * WARPS as usize;
    let d = Device::open(1e-6, rows)?;
    for cols in WIDTHS {
        let (w, expanded) = weights(&d, rows, cols)?;
        let values: Vec<_> = (0..32 * cols)
            .map(|i| ((i * 17 + i / 811) % 271) as f32 / 128. - 1.)
            .collect();
        let norm: Vec<_> = (0..cols).map(|i| (i % 29 + 1) as f32 / 32.).collect();
        let (input, gains) = (d.vector(&values)?, d.vector(&norm)?);
        for (mode, finish) in [(PLAIN, STORE), (PLAIN, ADD), (NORM, STORE), (SILU, ADD)] {
            let stride = if mode == SILU { 2 * cols } else { cols };
            let mut expected = Vec::new();
            for x in values.chunks_exact(stride).take(16) {
                let squares: f64 = x[..cols].iter().map(|&v| (v as f64).powi(2)).sum();
                let rms = (squares / cols as f64 + d.eps as f64).sqrt() as f32;
                let activated: Vec<_> = (0..cols)
                    .map(|i| match mode {
                        NORM => x[i] / rms * norm[i],
                        SILU => x[i] / (1. + (-x[i]).exp()) * x[i + cols],
                        _ => x[i],
                    })
                    .collect();
                for row in expanded.chunks_exact(cols) {
                    let dot: f64 = activated
                        .iter()
                        .zip(row)
                        .map(|(&x, &w)| (x * w) as f64)
                        .sum();
                    expected.push(dot as f32 + if finish == ADD { 0.25 } else { 0. });
                }
            }
            for n in [1, 2, 3, 4, 5, 8, 9, 16] {
                let out = d.vector(&vec![0.25; 17 * rows])?;
                d.vectors(
                    n,
                    Single {
                        name: "test",
                        weights: &w,
                        input: ptr(&input),
                        norm: (mode == NORM).then_some(&gains),
                        mode,
                        output: ptr(&out),
                        finish,
                    },
                )?;
                let got = out.to_host_vec(d.now())?;
                for i in 0..n * rows {
                    close(got[i], expected[i], cols, mode, i);
                }
                assert!(got[n * rows..].iter().all(|&y| y == 0.25));
            }
        }
    }
    Ok(())
}

pub(super) fn batches(weights: Fixture) -> Res<()> {
    let rows = 2 * TILE_ROWS as usize;
    let d = Device::open(1e-6, rows)?;
    for cols in WIDTHS {
        let (w, expanded) = weights(&d, rows, cols)?;
        let mut high = vec![0u16; 128 * cols];
        let mut low = vec![0u16; high.len()];
        let mut expected = Vec::new();
        for token in 0..128 {
            let mut active = Vec::new();
            for g in 0..cols / 32 {
                let i = g * 32 + (g * 13 + token * 7) % 32;
                let x = ((g * 31 + token * 17) % 67) as f32 / 32. - 1.;
                let rest = if (g + token) % 2 == 0 {
                    1. / 1024.
                } else {
                    -1. / 1024.
                };
                high[token * cols + i] = bf16(x);
                low[token * cols + i] = bf16(rest);
                active.push((i, x + rest));
            }
            for row in expanded.chunks_exact(cols) {
                let dot: f64 = active.iter().map(|&(i, x)| (x * row[i]) as f64).sum();
                expected.push(dot as f32);
            }
        }
        let high = DeviceBuffer::from_host(d.now(), &high)?;
        let low = DeviceBuffer::from_host(d.now(), &low)?;
        for n in [3, 33, 128] {
            for finish in [STORE, ADD, GATE] {
                let out = d.vector(&vec![0.25; 129 * rows])?;
                let a = d.zeroed(129 * rows / 2)?;
                let b = d.zeroed(129 * rows / 2)?;
                d.gemm(
                    n,
                    Batch {
                        name: "test",
                        weights: &w,
                        input: (ptr(&high), ptr(&low)),
                        stride: cols,
                        output: ptr(&out),
                        gated: (ptr(&a), ptr(&b)),
                        finish,
                    },
                )?;
                if finish == GATE {
                    let (a, b) = (a.to_host_vec(d.now())?, b.to_host_vec(d.now())?);
                    for i in 0..n * rows / 2 {
                        let start = i / (rows / 2) * rows + i % (rows / 2);
                        let gate = expected[start];
                        let want = gate / (1. + (-gate).exp()) * expected[start + rows / 2];
                        close(
                            Brain::widen(a[i]) + Brain::widen(b[i]),
                            want,
                            cols,
                            finish,
                            i,
                        );
                    }
                    assert!(
                        a[n * rows / 2..]
                            .iter()
                            .chain(&b[n * rows / 2..])
                            .all(|&v| v == 0)
                    );
                } else {
                    let got = out.to_host_vec(d.now())?;
                    let initial = if finish == ADD { 0.25 } else { 0. };
                    for i in 0..n * rows {
                        close(got[i], expected[i] + initial, cols, finish, i);
                    }
                    assert!(got[n * rows..].iter().all(|&v| v == 0.25));
                }
            }
        }
    }
    Ok(())
}
