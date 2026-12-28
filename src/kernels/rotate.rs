use super::{BLOCK, NORM, SILU, WARPS, input, rms_scale};
use crate::format::{Brain, Core};
use cuda_device::{SharedArray, kernel, thread};
use cuda_host::cuda_module;

pub const WIDTH: usize = 1024;

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    pub unsafe fn hadamard<const SPLIT: bool, const INVERSE: bool>(
        x: *const f32,
        high: *const u16,
        low: *const u16,
        result: *mut f32,
        signs: *const f32,
        norm: *const f32,
        cols: u32,
        stride: u32,
        count: u32,
        mode: u32,
        eps: f32,
    ) {
        static mut X: SharedArray<f32, WIDTH> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<f32, { WARPS as usize }> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let width = cols as usize;
        let start = thread::blockIdx_x() as usize * WIDTH;
        let row = start / width;
        let offset = start % width;
        unsafe {
            let data = SharedArray::as_raw_mut_ptr(&raw mut X);
            let src = if SPLIT {
                x
            } else {
                x.add(row * width * if mode == SILU { 2 } else { 1 })
            };
            let scale = if !SPLIT && mode == NORM {
                rms_scale(src, cols, eps, SharedArray::as_raw_mut_ptr(&raw mut SUMS))
            } else {
                1.0
            };
            let mut i = tid;
            while i < WIDTH {
                let col = offset + i;
                let v = if SPLIT {
                    let at = row * stride as usize + col;
                    Brain::widen(high.add(at).read()) + Brain::widen(low.add(at).read())
                } else {
                    input(src, norm, col as u32, cols, mode, scale)
                };
                data.add(i).write(if INVERSE {
                    v
                } else {
                    v * signs.add(col).read()
                });
                i += BLOCK as usize;
            }
            let mut half = 1usize;
            while half < WIDTH {
                thread::sync_threads();
                let mut j = tid;
                while j < WIDTH / 2 {
                    let a = data.add(2 * j - (j & (half - 1)));
                    let b = a.add(half);
                    let (u, v) = (a.read(), b.read());
                    a.write(u + v);
                    b.write(u - v);
                    j += BLOCK as usize;
                }
                half *= 2;
            }
            thread::sync_threads();
            i = tid;
            while i < WIDTH {
                let v = data.add(i).read() * (1.0 / 32.0);
                let at = start + i;
                if SPLIT {
                    let (a, b) = Brain::split(v);
                    let out = result.cast::<u16>().add(at);
                    out.write(a);
                    out.add(count as usize * width).write(b);
                } else {
                    result.add(at).write(if INVERSE {
                        v * signs.add(offset + i).read()
                    } else {
                        v
                    });
                }
                i += BLOCK as usize;
            }
        }
    }
}
