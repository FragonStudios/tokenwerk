use super::{COORDS, DIM, HEADS, MERGED, SIDE, TEXT, WIDTH};
use crate::format::{Brain, Core};
use crate::kernels::{BLOCK, HEAD, block_sum, sigmoid};
use cuda_device::{SharedArray, kernel, launch_bounds, thread};
use cuda_host::cuda_module;

#[inline(always)]
fn normal_cdf(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.2316419 * x.abs());
    let p =
        t * (0.31938154 + t * (-0.35656378 + t * (1.7814779 + t * (-1.821256 + t * 1.3302745))));
    let tail = 0.3989423 * (-0.5 * x * x).exp() * p;
    if x < 0.0 { tail } else { 1.0 - tail }
}

#[test]
fn merger_uses_the_normal_cdf_on_both_sides_of_zero() {
    for (x, expected) in [
        (0., 0.5),
        (0.25, 0.5987063),
        (1., 0.8413448),
        (3., 0.9986501),
        (8., 1.),
    ] {
        assert!((normal_cdf(x) - expected).abs() < 3e-7);
        assert!((normal_cdf(-x) - (1. - expected)).abs() < 3e-7);
    }
}

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn positions(x: *mut f32, embeddings: *const f32, table: *const f32) {
        let row = thread::blockIdx_x() as usize;
        unsafe {
            let coords = table.add(row * COORDS);
            let (dx, dy) = (coords.add(1).read(), coords.add(2).read());
            let origin = embeddings.add(coords.read() as usize * WIDTH);
            let mut i = thread::threadIdx_x() as usize;
            while i < WIDTH {
                let a = origin.add(i);
                let b = a.add(SIDE * WIDTH);
                let top = a.read() * (1.0 - dx) + a.add(WIDTH).read() * dx;
                let bottom = b.read() * (1.0 - dx) + b.add(WIDTH).read() * dx;
                let at = x.add(row * WIDTH + i);
                at.write(at.read() + top * (1.0 - dy) + bottom * dy);
                i += BLOCK as usize;
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn layer_norm(
        x: *mut f32,
        residual_bias: *const f32,
        gain: *const f32,
        bias: *const f32,
        high: *mut u16,
    ) {
        static mut SUMS: SharedArray<f32, 16> = SharedArray::UNINIT;
        let row = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        unsafe {
            let sums = SharedArray::as_raw_mut_ptr(&raw mut SUMS);
            let x = x.add(row * WIDTH);
            let mut i = lane;
            let mut sum = 0.0;
            while i < WIDTH {
                let v = x.add(i).read() + residual_bias.add(i).read();
                x.add(i).write(v);
                sum += v;
                i += BLOCK as usize;
            }
            let mean = block_sum(sum, sums) / WIDTH as f32;
            let mut i = lane;
            let mut square = 0.0;
            while i < WIDTH {
                let centered = x.add(i).read() - mean;
                square += centered * centered;
                i += BLOCK as usize;
            }
            let variance = block_sum(square, sums.add(8)) / WIDTH as f32;
            let scale = 1.0 / (variance + 1e-6).sqrt();
            let mut i = lane;
            while i < WIDTH {
                let centered = x.add(i).read() - mean;
                let v = centered * scale * gain.add(i).read() + bias.add(i).read();
                high.add(row * WIDTH + i).write(Brain::round(v));
                i += BLOCK as usize;
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(128)]
    pub unsafe fn place(
        qkv: *const f32,
        bias: *const f32,
        table: *const f32,
        queries: *mut f32,
        keys: *mut u16,
        values: *mut u16,
        stride: u32,
    ) {
        let row = thread::blockIdx_y() as usize;
        let head = thread::blockIdx_x() as usize;
        let i = thread::threadIdx_x() as usize;
        let h = HEAD as usize;
        let cache = head * stride as usize * h;
        unsafe {
            if i < DIM {
                let offset = head * DIM + i;
                let p = qkv.add(row * 3 * WIDTH + offset);
                let b = bias.add(offset);
                let v = p.add(2 * WIDTH).read() + b.add(2 * WIDTH).read();
                values
                    .add(cache + row / 2 * 2 * h + 2 * i + row % 2)
                    .write(Brain::round(v));
                if i < DIM / 2 {
                    let angle = table.add(row * COORDS + 3 + i * 2);
                    let (c, s) = (angle.read(), angle.add(1).read());
                    let a = p.read() + b.read();
                    let z = p.add(DIM / 2).read() + b.add(DIM / 2).read();
                    let q = queries.add((row * HEADS + head) * h + i);
                    q.write(a * c - z * s);
                    q.add(DIM / 2).write(z * c + a * s);
                    let a = p.add(WIDTH).read() + b.add(WIDTH).read();
                    let z = p.add(WIDTH + DIM / 2).read() + b.add(WIDTH + DIM / 2).read();
                    let k = keys.add(cache + row * h + i);
                    k.write(Brain::round(a * c - z * s));
                    k.add(DIM / 2).write(Brain::round(z * c + a * s));
                }
            }
        }
    }

    #[kernel(unchecked_indexing)]
    pub unsafe fn compact_heads(high: *const u16, compact: *mut u16) {
        let i = (thread::blockIdx_x() * BLOCK + thread::threadIdx_x()) as usize;
        unsafe {
            let at = i / DIM * HEAD as usize + i % DIM;
            compact.add(i).write(high.add(at).read());
        }
    }

    #[kernel(unchecked_indexing)]
    pub unsafe fn activate(x: *const f32, bias: *const f32, high: *mut u16, width: u32) {
        let i = (thread::blockIdx_x() * BLOCK + thread::threadIdx_x()) as usize;
        unsafe {
            let v = x.add(i).read() + bias.add(i % width as usize).read();
            let scale = if width == MERGED as u32 {
                normal_cdf(v)
            } else {
                sigmoid(1.5957691 * v * (1.0 + 0.044715 * v * v))
            };
            high.add(i).write(Brain::round(v * scale));
        }
    }

    #[kernel(unchecked_indexing)]
    pub unsafe fn output_bias(x: *mut f32, bias: *const f32) {
        let i = (thread::blockIdx_x() * BLOCK + thread::threadIdx_x()) as usize;
        unsafe {
            x.add(i).write(x.add(i).read() + bias.add(i % TEXT).read());
        }
    }
}
