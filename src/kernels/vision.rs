use super::{BLOCK, HEAD, rms_scale, sigmoid, warp_sum};
use crate::format::{Brain, Core};
use cuda_device::{SharedArray, kernel, launch_bounds, thread};
use cuda_host::cuda_module;

pub const WIDTH: usize = 2048;
pub const PATCH: usize = 14;

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn patches(rgb: *const f32, cols: u32, weights: *const f32, x: *mut f32) {
        const AREA: usize = PATCH * PATCH;
        let row = thread::blockIdx_y() as usize;
        let cols = cols as usize;
        let lane = thread::threadIdx_x() as usize;
        let channel = thread::blockIdx_x() as usize * 8 + lane / 32;
        let mut i = lane % 32;
        let mut sum = 0.0;
        unsafe {
            while i < 3 * AREA {
                let px = row % cols * PATCH + i % PATCH;
                let py = row / cols * PATCH + i % AREA / PATCH;
                let v = rgb.add((py * cols * PATCH + px) * 3 + i / AREA).read();
                sum += v * weights.add(channel * 3 * AREA + i).read();
                i += 32;
            }
            let y = warp_sum(sum);
            if lane % 32 == 0 {
                x.add(row * WIDTH + channel).write(y);
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn normalize_patches(x: *mut f32, norm: *const f32, cols: u32, merged: *mut u16) {
        static mut S: SharedArray<f32, 8> = SharedArray::UNINIT;
        let row = thread::blockIdx_x() as usize;
        let cols = cols as usize;
        unsafe {
            let x = x.add(row * WIDTH);
            let scale = rms_scale(
                x,
                WIDTH as u32,
                1e-5,
                SharedArray::as_raw_mut_ptr(&raw mut S),
            );
            let mut i = thread::threadIdx_x() as usize;
            while i < WIDTH {
                let v = x.add(i).read() * scale * norm.add(i).read();
                if cols == 0 {
                    x.add(i).write(v);
                } else {
                    let cell = (row / cols / 2) * (cols / 2) + (row % cols) / 2;
                    let quadrant = (row / cols % 2) * 2 + row % 2;
                    merged
                        .add((cell * WIDTH + i) * 4 + quadrant)
                        .write(Brain::round(v));
                }
                i += BLOCK as usize;
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(128)]
    pub unsafe fn rotate(
        qkv: *mut f32,
        angles: *const f32,
        keys: *mut u16,
        values: *mut u16,
        stride: u32,
    ) {
        let row = thread::blockIdx_y() as usize;
        let head = thread::blockIdx_x() as usize;
        let i = thread::threadIdx_x() as usize;
        let h = HEAD as usize;
        unsafe {
            let p = qkv.add(row * 3 * WIDTH + head * h + i);
            let cache = head * stride as usize * h;
            let v = p.add(2 * WIDTH).read();
            values
                .add(cache + row / 2 * 2 * h + 2 * i + row % 2)
                .write(Brain::round(v));
            if i < h / 2 {
                let a = angles.add(row * h + i * 2);
                let (c, s) = (a.read(), a.add(1).read());
                let q = qkv.add(row * 3 * WIDTH + head * h + 2 * i);
                let k = q.add(WIDTH);
                let (u, v) = (q.read(), q.add(1).read());
                q.write(u * c - v * s);
                q.add(1).write(v * c + u * s);
                let (u, v) = (k.read(), k.add(1).read());
                let dst = keys.add(cache + row * h + 2 * i);
                dst.write(Brain::round(u * c - v * s));
                dst.add(1).write(Brain::round(v * c + u * s));
            }
        }
    }

    #[kernel(unchecked_indexing)]
    pub unsafe fn adapter(x: *const f32, out: *mut u16, gelu: u32) {
        let i = (thread::blockIdx_x() * BLOCK + thread::threadIdx_x()) as usize;
        unsafe {
            let v = x.add(i).read();
            let y = if gelu != 0 {
                v * sigmoid(1.5957691 * v * (1.0 + 0.044715 * v * v))
            } else {
                v
            };
            out.add(i).write(Brain::round(y));
        }
    }
}
