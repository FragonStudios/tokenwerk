use crate::device::{Device, Res, grid, ptr};
use crate::format::MxFp8;
use crate::kernels::experts::{EXPERT_VALUES, INNER, LATENT};
use crate::kernels::{BLOCK, PLAIN, STORE, WARPS, limits};
use cuda_core::DeviceBuffer;
use std::time::Instant;

const BYTES: usize = 4 << 30;
const ROUNDS: usize = 12;
const USED: usize = 10;

fn median(device: &Device, launch: impl Fn(usize) -> Res<()>) -> Res<f64> {
    let mut times = Vec::new();
    for round in 0..ROUNDS {
        device.stream.synchronize()?;
        let start = Instant::now();
        launch(round)?;
        device.stream.synchronize()?;
        times.push(start.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(f64::total_cmp);
    Ok(times[ROUNDS / 2])
}

fn show(name: &str, bytes: usize, micros: f64) {
    println!(
        "  {name:<34} {micros:>8.1} us {:>7.1} GB/s",
        bytes as f64 / micros / 1e3
    );
}

pub fn print() -> Res<()> {
    let device = Device::open(1.0, 1024)?;
    let s = &device.stream;
    let gpu = limits::gpu::load(&device.context)?;
    let codes = device.zeroed::<u32>(BYTES / 4)?;
    let scales = device.zeroed::<u32>(BYTES / 64)?;
    unsafe {
        gpu.fill(s, grid(BYTES / 4 / BLOCK as usize, BLOCK), ptr(&codes))?;
        gpu.fill(s, grid(BYTES / 64 / BLOCK as usize, BLOCK), ptr(&scales))?;
    }
    let (words, scales) = (ptr(&codes) as *const u64, ptr(&scales) as *const u8);
    let out = device.zeroed::<u32>(1 << 16)?;
    let x = device.vector(&vec![1.0; USED * INNER])?;
    let (out, x) = (ptr(&out), ptr(&x));

    println!("smallest launch");
    show(
        "one block",
        0,
        median(&device, |_| unsafe {
            Ok(gpu.fill(s, grid(1, BLOCK), out)?)
        })?,
    );

    for (rows, cols) in [(18432usize, 3072usize), (4096, 3072), (3072, 4096)] {
        println!("{rows} x {cols}, one byte per value");
        let bytes = rows * cols / 32 * 33;
        let blocks = || grid(rows / WARPS as usize, BLOCK);
        let starts: Vec<u32> = (0..ROUNDS).map(|r| (r * rows * cols / 8) as u32).collect();
        let starts = DeviceBuffer::from_host(s, &starts)?;
        let at = |r: usize| unsafe { ptr(&starts).add(r) };
        let (row, w) = (rows as u32, cols as u32 / 8);
        show(
            "only read, 8 loads at once",
            bytes,
            median(&device, |r| unsafe {
                Ok(gpu.read_rows::<8>(s, blocks(), words, scales, at(r), out, row, w, 4)?)
            })?,
        );
        show(
            "gemv",
            bytes,
            median(&device, |r| unsafe {
                let (codes, scales) = (
                    words.add(r * rows * cols / 8),
                    scales.add(r * rows * cols / 32),
                );
                let (none, cols, y) = (std::ptr::null(), cols as u32, out as *mut f32);
                Ok(device.dense.gemv::<MxFp8, false, 1>(
                    s,
                    blocks(),
                    codes,
                    scales,
                    x,
                    none,
                    y,
                    cols,
                    PLAIN,
                    STORE,
                    1.0,
                    std::ptr::null(),
                    1,
                )?)
            })?,
        );
    }

    println!("8 MB, read 32 times");
    let (rows, words_per_row) = (2048usize, 512usize);
    let same = DeviceBuffer::from_host(s, &[0u32; 32])?;
    let bytes = 32 * rows * words_per_row * 8 / 32 * 33;
    show(
        "from the shared cache",
        bytes,
        median(&device, |_| unsafe {
            let (rows, w) = (rows as u32, words_per_row as u32);
            let blocks = grid(32 * rows as usize / WARPS as usize, BLOCK);
            Ok(gpu.read_rows::<8>(s, blocks, words, scales, ptr(&same), out, rows, w, 4)?)
        })?,
    );

    println!("products on the tensor cores, everything in registers");
    const TURNS: u32 = 4096;
    let blocks = 48 * 4;
    let warps = blocks * WARPS as usize * limits::CHAINS * TURNS as usize;
    let sums = out as *mut f32;
    for (name, kind, each) in [
        ("BF16 by BF16", limits::WHOLE, 16 * 8 * 16),
        ("FP8 by FP8", limits::CODES, 16 * 8 * 32),
        ("FP8 by FP8, scales inside", limits::SCALED, 16 * 8 * 32),
        ("FP4 by FP8, scales inside", limits::HALVES, 16 * 8 * 32),
    ] {
        let micros = median(&device, |_| unsafe {
            let blocks = grid(blocks, BLOCK);
            Ok(match kind {
                limits::WHOLE => gpu.products::<{ limits::WHOLE }>(s, blocks, sums, TURNS)?,
                limits::CODES => gpu.products::<{ limits::CODES }>(s, blocks, sums, TURNS)?,
                limits::SCALED => gpu.products::<{ limits::SCALED }>(s, blocks, sums, TURNS)?,
                _ => gpu.products::<{ limits::HALVES }>(s, blocks, sums, TURNS)?,
            })
        })?;
        println!(
            "  {name:<34} {micros:>8.1} us {:>7.1} T products/s",
            (warps * each) as f64 / micros / 1e6
        );
    }

    let all = BYTES * 2 / EXPERT_VALUES;
    let half = (LATENT * INNER / 16) as u32;
    let mut state = 1u64;
    let mut any_expert = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as u32 % all as u32
    };
    let up: Vec<u32> = (0..ROUNDS * USED)
        .map(|_| any_expert() * 2 * half)
        .collect();
    let down: Vec<u32> = up.iter().map(|start| start + half).collect();
    let (up, down) = (
        DeviceBuffer::from_host(s, &up)?,
        DeviceBuffer::from_host(s, &down)?,
    );
    let at = |b: &DeviceBuffer<u32>, r: usize| unsafe { ptr(b).add(r * USED) as *const u32 };
    let bytes = USED * LATENT * INNER / 32 * 17;
    for (name, starts, rows, cols) in [("up", &up, INNER, LATENT), ("down", &down, LATENT, INNER)] {
        println!("{USED} experts {name}, {rows} x {cols}, half a byte per value");
        let blocks = || grid(USED * rows / WARPS as usize, BLOCK);
        let (rows, w) = (rows as u32, cols as u32 / 16);
        show(
            "only read, 8 loads at once",
            bytes,
            median(&device, |r| unsafe {
                Ok(gpu.read_rows::<8>(
                    s,
                    blocks(),
                    words,
                    scales,
                    at(starts, r),
                    out,
                    rows,
                    w,
                    2,
                )?)
            })?,
        );
    }
    Ok(())
}
