use super::{BLOCK, WARPS};
use cuda_device::wmma::{
    mma_m16n8k16_f32_bf16, mma_m16n8k32_fp8_f32_e4m3_e4m3, mma_m16n8k32_mxf8f6f4_f32_e2m1_e4m3,
    mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3,
};
use cuda_device::{kernel, launch_bounds, thread};
use cuda_host::cuda_module;

pub const CHAINS: usize = 8;
pub const WHOLE: u32 = 0;
pub const CODES: u32 = 1;
pub const SCALED: u32 = 2;
pub const HALVES: u32 = 3;

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn products<const KIND: u32>(out: *mut f32, rounds: u32) {
        let tid = thread::threadIdx_x();
        let (a, b) = ([0x3838_3838 ^ tid & 7; 4], [0x3838_3838 ^ tid & 3; 2]);
        let mut c = [[0.0f32; 4]; CHAINS];
        let mut round = 0;
        while round < rounds {
            #[unroll]
            for k in 0..CHAINS {
                let scale = 0x7f7f_7f7f;
                c[k] = unsafe {
                    if KIND == WHOLE {
                        mma_m16n8k16_f32_bf16(c[k], a, b)
                    } else if KIND == CODES {
                        mma_m16n8k32_fp8_f32_e4m3_e4m3(c[k], a, b)
                    } else if KIND == SCALED {
                        mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3(c[k], a, b, scale, 0, 0, scale, 0, 0)
                    } else {
                        mma_m16n8k32_mxf8f6f4_f32_e2m1_e4m3(c[k], a, b, scale, 0, 0, scale, 0, 0)
                    }
                };
            }
            round += 1;
        }
        let mut sum = 0.0f32;
        #[unroll]
        for k in 0..CHAINS {
            sum += c[k][0] + c[k][1] + c[k][2] + c[k][3];
        }
        unsafe {
            out.add((thread::blockIdx_x() * BLOCK + tid) as usize)
                .write(sum)
        };
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn fill(out: *mut u32) {
        let at = thread::blockIdx_x() as usize * BLOCK as usize + thread::threadIdx_x() as usize;
        let mut v = (at as u32).wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995;
        v ^= v >> 15;
        v = v.wrapping_mul(0x85eb_ca6b);
        v ^= v >> 13;
        unsafe { out.add(at).write(v) };
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn read_rows<const DEPTH: usize>(
        w: *const u64,
        scales: *const u8,
        starts: *const u32,
        out: *mut u32,
        rows: u32,
        words: u32,
        per_scale: u32,
    ) {
        let tid = thread::threadIdx_x();
        let line = thread::blockIdx_x() * WARPS + tid / 32;
        unsafe {
            let start = starts.add((line / rows) as usize).read();
            let first = (start + line % rows * words) as usize;
            let mut sum = 0u32;
            let mut at = tid % 32;
            while at < words {
                let mut read = [0u64; 16];
                let mut scale = [0u32; 16];
                #[unroll]
                for k in 0..16usize {
                    if k < DEPTH && at + k as u32 * 32 < words {
                        let place = first + at as usize + k * 32;
                        read[k] = w.add(place).read();
                        scale[k] = scales.add(place / per_scale as usize).read() as u32;
                    }
                }
                #[unroll]
                for k in 0..16usize {
                    if k < DEPTH {
                        sum ^= read[k] as u32 ^ (read[k] >> 32) as u32 ^ scale[k];
                    }
                }
                at += DEPTH as u32 * 32;
            }
            if sum == 0x1234_5678 {
                out.add(line as usize).write(sum);
            }
        }
    }
}
