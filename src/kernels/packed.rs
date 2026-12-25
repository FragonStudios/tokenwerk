use super::unpack::{Parts, Place, Reader};
use super::{ADD, BEND, ROUND, eight, four, held, hold, relu2, warp_sum};
use cuda_device::{DynamicSharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

pub const LINE: usize = 32;
pub const CHUNK: usize = 256;
pub const PEEK: usize = 128;
pub const QUAD: usize = 4;
pub const BURST: usize = 4;
pub const SMS: usize = 48;
pub const RAISED: u32 = 120;

#[cuda_module]
pub mod gpu {
    use super::*;

    #[inline(always)]
    unsafe fn stage<const T: usize>(x: *const f32, stride: u32, cols: u32, held: *mut u8) {
        let tid = thread::threadIdx_x() as usize;
        let mut i = tid;
        unsafe {
            while i < cols as usize {
                let place = i % CHUNK;
                let place = i / CHUNK * CHUNK + place % 8 * 32 + place / 8;
                let of = |t: usize| {
                    if t < T {
                        x.add(t * stride as usize + i).read()
                    } else {
                        0.0
                    }
                };
                let all = [of(0), of(1), of(2), of(3), of(4), of(5), of(6), of(7)];
                hold::<T>(held, place, all);
                i += thread::blockDim_x() as usize;
            }
        }
    }

    #[inline(always)]
    unsafe fn finish_row<const T: usize>(
        y: *mut f32,
        rows: usize,
        row: usize,
        tokens: usize,
        finish: u32,
        sum: [f32; ROUND],
    ) {
        let lane = warp::lane_id();
        eight!(t {
            if t < T {
                let sum = warp_sum(sum[t]);
                if lane == 0 && t < tokens {
                    unsafe {
                        let p = y.add(t * rows + row);
                        p.write(if finish == ADD {
                            p.read() + sum
                        } else if finish == BEND {
                            relu2(sum)
                        } else {
                            sum
                        });
                    }
                }
            }
        });
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(1024)]
    pub unsafe fn multiply<const T: usize, const CHOSEN: bool>(
        fixed: *const u32,
        words: *const u32,
        starts: *const u32,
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
        span: u32,
        common: u32,
        chosen: *const u32,
        many: *const u32,
    ) {
        let tid = thread::threadIdx_x();
        let lane = tid % 32;
        let at_lane = lane as usize;
        let warps = thread::blockDim_x() / 32;
        let shared = DynamicSharedArray::<u8, 16>::get_raw();
        unsafe {
            let wanted = if CHOSEN { many.read() } else { rows / span };
            if CHOSEN && thread::blockIdx_x() * warps >= wanted {
                return;
            }
            let vector = shared.add(PEEK);
            if tid < PEEK as u32 / 4 {
                (shared as *mut u32)
                    .add(tid as usize)
                    .write(table.add(tid as usize).read());
            }
            stage::<T>(x, stride, cols, vector);
            let groups = cols as usize / CHUNK;
            let total = groups * span as usize;
            let streams = rows / span;
            let apart = thread::gridDim_x() * warps;
            let place_of_warp = thread::blockIdx_x() * warps + tid / 32;
            let mut turn_of_warp = place_of_warp;
            thread::sync_threads();
            while turn_of_warp < wanted {
                let stream = if CHOSEN {
                    chosen.add(turn_of_warp as usize).read()
                } else {
                    turn_of_warp
                };
                let place_of_stream = if CHOSEN {
                    stream % apart
                } else {
                    place_of_warp
                };
                let before = stream - place_of_stream;
                let width = apart.min(streams - before);
                let mut row = (stream * span) as usize;
                let first = row * groups;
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
                    before,
                    width,
                    steps: total,
                };
                let mut reader = Reader::<false>::open(packed, at);
                let mut sum = [0.0f32; ROUND];
                let (mut step, mut group) = (0, 0);
                while step < total {
                    reader.burst_ahead(step);
                    let scale = if reader.top == 0 {
                        scales.add((first + step) * 8 + at_lane / 4).read() as u32
                    } else {
                        let place = (step % BURST * 16) as u32 + lane / 4 * 2;
                        reader.top - ((reader.size >> place) as u32 & 3)
                    };
                    let scale = f32::from_bits((scale + RAISED) << 23);
                    #[unroll]
                    for quad in 0..2usize {
                        let own = reader.quad(quad * QUAD, shared);
                        four!(k {
                            let i = quad * QUAD + k;
                            let (v, x) = (own[k] * scale, held::<T>(vector, group * CHUNK + i * 32 + at_lane));
                            eight!(t {
                                if t < T {
                                    sum[t] += v * x[t];
                                }
                            });
                        });
                    }
                    reader.turn_page();
                    step += 1;
                    group += 1;
                    if group == groups {
                        finish_row::<T>(y, rows as usize, row, tokens as usize, finish, sum);
                        sum = [0.0; ROUND];
                        group = 0;
                        row += 1;
                    }
                }
                turn_of_warp += apart;
            }
        }
    }
}
