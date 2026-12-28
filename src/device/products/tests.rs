use super::*;
use crate::format::{Brain, Core};
use crate::kernels::SILU;
use crate::matrix::Matrix;

mod mxfp4;
mod quantized;
mod ternary;

#[test]
#[ignore = "requires CUDA"]
fn vector_groups_match_individual_products_bit_for_bit() -> Res<()> {
    let rows = 2 * WARPS as usize;
    let d = Device::open(1e-6, rows)?;
    for cols in [1024, 5120, 17408] {
        let values = |len: usize| {
            (0..len)
                .map(|i| ((i * 17 % 251) as f32 - 124.) / 127.)
                .collect::<Vec<_>>()
        };
        let w = d.upload(&Matrix {
            rows,
            cols,
            storage: Storage::Bf16,
            scales: Vec::new(),
            codes: values(rows * cols)
                .into_iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect(),
        })?;
        let input = d.vector(&values(2 * cols * 16))?;
        let norm = d.vector(&values(cols))?;
        for (mode, finish) in [(PLAIN, STORE), (NORM, STORE), (SILU, ADD)] {
            let original = values(16 * rows);
            let serial = d.vector(&original)?;
            let op = |i: usize, out| Single {
                name: "test",
                weights: &w,
                input: ptr(&input).wrapping_add(i * cols * if mode == SILU { 2 } else { 1 }),
                norm: (mode == NORM).then_some(&norm),
                mode,
                output: out,
                finish,
            };
            for i in 0..16 {
                d.gemv(op(i, ptr(&serial).wrapping_add(i * rows)))?;
            }
            let reference = serial.to_host_vec(d.now())?;
            for n in [2, 3, 4, 5, 8, 9, 16] {
                let result = d.vector(&original)?;
                d.vectors(n, op(0, ptr(&result)))?;
                let got = result.to_host_vec(d.now())?;
                let end = n * rows;
                assert_eq!(
                    &got[..end],
                    &reference[..end],
                    "columns {cols} mode {mode} rows {n}"
                );
                assert_eq!(&got[end..], &original[end..]);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn wide_products_use_the_whole_row_for_normalization_and_gating() -> Res<()> {
    let rows = WARPS as usize;
    let d = Device::open(1e-6, rows)?;
    let selection = [6, 0, u32::MAX, 4, 0, 3, 7, 5];
    let lines = DeviceBuffer::from_host(d.now(), &selection)?;
    let weight = |i: usize| (((i * 19 + i / 1024 * 13) % 127) as f32 - 63.) / 16384.;
    for cols in [4096, 5120, 6144, 17408, 32768] {
        let w = d.upload(&Matrix {
            rows,
            cols,
            storage: Storage::Bf16,
            codes: (0..rows * cols)
                .flat_map(|i| ((weight(i).to_bits() >> 16) as u16).to_le_bytes())
                .collect(),
            scales: Vec::new(),
        })?;
        let x: Vec<_> = (0..2 * cols)
            .map(|i| ((i * 23 % 283) as f32 - 141.) / 127. + (i / 4096) as f32 / 4.)
            .collect();
        let norm: Vec<_> = (0..cols).map(|i| (i % 31) as f32 / 32.).collect();
        let (input, factors) = (d.vector(&x)?, d.vector(&norm)?);
        let squares: f64 = x[..cols].iter().map(|&v| (v as f64).powi(2)).sum();
        let rms = (squares / cols as f64 + d.eps as f64).sqrt() as f32;
        for (mode, finish) in [(PLAIN, STORE), (NORM, STORE), (SILU, ADD)] {
            let out = d.vector(&vec![0.5; rows])?;
            let op = Single {
                name: "test",
                weights: &w,
                input: ptr(&input),
                norm: (mode == NORM).then_some(&factors),
                mode,
                output: ptr(&out),
                finish,
            };
            if mode == NORM {
                d.gemv_lines(op, ptr(&lines), rows)?;
            } else {
                d.gemv(op)?;
            }
            for (row, got) in out.to_host_vec(d.now())?.into_iter().enumerate() {
                let id = if mode == NORM {
                    selection[row]
                } else {
                    row as u32
                };
                if id == u32::MAX {
                    assert_eq!(got, f32::MIN);
                    continue;
                }
                let term = |i: usize| {
                    let v = match mode {
                        NORM => x[i] / rms * norm[i],
                        SILU => x[i] / (1. + (-x[i]).exp()) * x[i + cols],
                        _ => x[i],
                    };
                    weight(id as usize * cols + i) as f64 * v as f64
                };
                let initial = if finish == ADD { 0.5 } else { 0. };
                let want = (0..cols).map(term).sum::<f64>() + initial;
                assert!(
                    (got as f64 - want).abs() < 0.0001,
                    "{cols} {mode} {row}: {got} vs {want}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn splitting_mixed_rows_keeps_their_scale_and_low_digits() -> Res<()> {
    let d = Device::open(1e-6, 1)?;
    let width = 6144;
    let values: Vec<_> = (0..2 * width).map(|i| (i as f32 - 2972.) / 1027.).collect();
    let x = d.vector(&values)?;
    let (a, b) = (d.zeroed(values.len())?, d.zeroed(values.len())?);
    unsafe {
        d.dense.split_input::<Brain>(
            d.now(),
            grid(2, BLOCK),
            ptr(&x),
            ptr(&a),
            ptr(&b),
            width as u32,
        )?;
    }
    let (a, b) = (a.to_host_vec(d.now())?, b.to_host_vec(d.now())?);
    for (i, &v) in values.iter().enumerate() {
        let both = Brain::widen(a[i]) + Brain::widen(b[i]);
        assert!((both - v).abs() <= 0.00002 * v.abs());
    }
    Ok(())
}
