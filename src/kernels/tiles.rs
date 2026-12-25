use super::packed::{LINE, PEEK, QUAD, RAISED};
use super::unpack::{Parts, Place, Reader};
use super::{ADD, BEND, Four, both, eight, four, relu2};
use cuda_device::wmma::mma_m16n8k16_f32_bf16;
use cuda_device::{DynamicSharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

pub const TILE: usize = 16;
#[cuda_module]
pub mod gpu {
    use super::*;

    #[inline(always)]
    fn upper(v: f32) -> f32 {
        f32::from_bits(v.to_bits() & 0xffff_0000)
    }

    #[inline(always)]
    unsafe fn stage<const T: usize>(
        x: *const f32,
        stride: u32,
        tokens: u32,
        (parts, total): (usize, usize),
        (first, share): (usize, usize),
        held: *mut u8,
    ) {
        let places = parts * share * 4;
        let mut i = thread::threadIdx_x() as usize;
        unsafe {
            while i < places * T {
                let (token, place) = (i / places, i % places);
                let (tile, own) = (place / 4, place % 4);
                let mut all = [0.0f32; 4];
                if token < tokens as usize {
                    let from = tile / share * total + first + tile % share;
                    let from = x.add(token * stride as usize + from * TILE + own * 2);
                    four!(k {
                        all[k] = from.add(k / 2 * 8 + k % 2).read();
                    });
                }
                (held as *mut Four)
                    .add((tile * T + token) * 4 + own)
                    .write(Four(all));
                i += thread::blockDim_x() as usize;
            }
        }
    }

    #[inline(always)]
    unsafe fn finish_tile(y: *mut f32, rows: u32, tokens: u32, finish: u32, sum: [f32; 4]) {
        let lane = warp::lane_id() as usize;
        four!(part {
            let token = lane % 4 * 2 + part % 2;
            if token < tokens as usize {
                unsafe {
                    let p = y.add(token * rows as usize + lane / 4 + part / 2 * 8);
                    p.write(if finish == ADD {
                        p.read() + sum[part]
                    } else if finish == BEND {
                        relu2(sum[part])
                    } else {
                        sum[part]
                    });
                }
            }
        });
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(1024)]
    pub unsafe fn multiply_tiles<const T: usize, const SPLIT: bool, const WIDE: bool>(
        fixed: *const u32,
        words: *const u32,
        starts: *const u32,
        tops: *const u8,
        shifts: *const u64,
        scales: *const u8,
        table: *const u32,
        x: *const f32,
        stride: u32,
        y: *mut f32,
        rows: u32,
        cols: u32,
        tokens: u32,
        finish: u32,
        common: u32,
        parts: u32,
        sweeps: u32,
    ) {
        let tid = thread::threadIdx_x();
        let lane = tid % 32;
        let at_lane = lane as usize;
        let warps = thread::blockDim_x() / 32;
        let shared = DynamicSharedArray::<u8, 16>::get_raw();
        unsafe {
            let parts = if SPLIT { parts } else { 1 };
            let streams = rows / TILE as u32 * parts;
            let vector = shared.add(PEEK);
            if tid < PEEK as u32 / 4 {
                (shared as *mut u32)
                    .add(tid as usize)
                    .write(table.add(tid as usize).read());
            }
            let groups = cols as usize / LINE;
            let total = cols as usize / TILE / parts as usize;
            let share = total / sweeps as usize;
            let place = thread::blockIdx_x() * warps + tid / 32;
            let is_used = place < streams;
            let stream = if is_used { place } else { 0 };
            let row = (stream / parts) as usize * TILE;
            let part = (stream % parts) as usize;
            let mut sum = [0.0f32; 4];
            let own_row = at_lane / 4;
            let own_tops = tops.add(stream as usize * TILE + own_row);
            let tops = [own_tops.read() as u32, own_tops.add(8).read() as u32];
            let raw = scales.add(row * groups + part * total / 2);
            let held = |step: usize, lane: usize| {
                let at = (part * share + step % share) * 4 * T + lane;
                (vector as *const Four).add(at).read().0
            };
            let packed = Parts {
                fixed,
                words,
                starts,
                shifts,
                common,
            };
            let at = Place {
                stream,
                streams,
                before: 0,
                width: streams,
                steps: total,
            };
            let mut reader = Reader::<WIDE>::open(packed, at);
            let mut step = 0;
            while step < total {
                if step % share == 0 {
                    let split = (parts as usize, total);
                    thread::sync_threads();
                    stage::<T>(x, stride, tokens, split, (step, share), vector);
                    thread::sync_threads();
                }
                reader.burst_ahead(step);
                let group = step / 2;
                let size = |half: usize| {
                    let row = own_row + 8 * half;
                    let scale = if tops[half] == 0 {
                        raw.add(row * groups + group).read() as u32
                    } else {
                        let at = (group % 2 * TILE + row) as u32;
                        tops[half] - ((reader.size >> (2 * at)) as u32 & 3)
                    };
                    f32::from_bits((scale + RAISED) << 23)
                };
                let size = [size(0), size(1)];
                let mut pack = [0u32; 4];
                #[unroll]
                for quad in 0..2usize {
                    let raw = reader.quad(quad * QUAD, shared);
                    let own = [
                        raw[0] * size[0],
                        raw[1] * size[0],
                        raw[2] * size[1],
                        raw[3] * size[1],
                    ];
                    pack[2 * quad] = both(own[0], own[1]);
                    pack[2 * quad + 1] = both(own[2], own[3]);
                }
                reader.turn_page();
                let mut x = [0.0f32; 4];
                if at_lane < 4 * T {
                    x = held(step, at_lane);
                }
                #[unroll]
                for digit in 0..3 {
                    let pair = [both(x[0], x[1]), both(x[2], x[3])];
                    let part = mma_m16n8k16_f32_bf16([0.0; 4], pack, pair);
                    four!(k {
                        sum[k] += part[k];
                        if digit < 2 {
                            x[k] -= upper(x[k]);
                        }
                    });
                }
                step += 1;
            }
            if !SPLIT && is_used {
                finish_tile(y.add(row), rows, tokens, finish, sum);
            }
            if SPLIT {
                let sums = vector as *mut Four;
                thread::sync_threads();
                sums.add(tid as usize)
                    .write(Four(if is_used { sum } else { [0.0; 4] }));
                thread::sync_threads();
                if place % parts == 0 && is_used {
                    let mut other = 1;
                    while other < parts {
                        let more = sums.add((tid + other * 32) as usize).read().0;
                        four!(k {
                            sum[k] += more[k];
                        });
                        other += 1;
                    }
                    finish_tile(y.add(row), rows, tokens, finish, sum);
                }
            }
        }
    }
}
