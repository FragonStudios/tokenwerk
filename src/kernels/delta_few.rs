use super::delta::{HISTORY, KEY, RING, ROUNDS, VALUE, against, lanes, unit};
use super::{ROUND, eight, four, repeat, sigmoid};
use cuda_device::{SharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

const LINE: usize = 32;
const ROWS: usize = 4;
const KEYS_AT: usize = KEY;
const VALUES_AT: usize = (1 + ROUNDS) * KEY;
const GATES_AT: usize = VALUES_AT + ROUNDS * VALUE;
const PACE_AT: usize = GATES_AT + VALUE;
const STAGED: usize = PACE_AT + 1 + ROUNDS;

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    #[launch_bounds(1024)]
    pub unsafe fn delta_few(
        input: *const f32,
        stride: u32,
        history: *mut f32,
        weights: *const f32,
        before: u32,
        channels: u32,
        rates: *const f32,
        rates_apart: u32,
        speed: *const f32,
        bias: *const f32,
        norm: *const f32,
        state: *mut f32,
        from: u32,
        out: *mut f32,
        heads: u32,
        tokens: u32,
        eps: f32,
    ) {
        static mut STAGE: SharedArray<f32, { ROUND * STAGED }> = SharedArray::UNINIT;
        static mut OPENED: SharedArray<f32, { ROUND * VALUE }> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let (lane, mut warp) = (tid % LINE, tid / LINE);
        let warps = thread::blockDim_x() as usize / LINE;
        let (heads, head) = (heads as usize, thread::blockIdx_x() as usize);
        let (stride, channels, tokens) = (stride as usize, channels as usize, tokens as usize);
        unsafe {
            let stage = SharedArray::as_raw_mut_ptr(&raw mut STAGE);
            let opened = SharedArray::as_raw_mut_ptr(&raw mut OPENED);
            let state = |warp: usize, slot: usize| {
                state.add(((slot * heads + head) * VALUE + warp * ROWS) * KEY + lane)
            };
            let mut j = tid;
            while j < tokens * STAGED {
                let (token, at) = (j / STAGED, j % STAGED);
                let v = if at < GATES_AT {
                    let i = if at < KEYS_AT {
                        head * KEY + at
                    } else if at < VALUES_AT {
                        (heads + head * ROUNDS) * KEY + at - KEYS_AT
                    } else {
                        heads * (1 + ROUNDS) * KEY + head * ROUNDS * VALUE + at - VALUES_AT
                    };
                    let place = before as usize + token;
                    let slot = |place: usize| history.add(place % RING as usize * channels + i);
                    let past = |age: usize| {
                        let at = token + age;
                        if at >= HISTORY as usize {
                            input.add((at - HISTORY as usize) * stride + i).read()
                        } else {
                            slot(place + age + (RING - HISTORY) as usize).read()
                        }
                    };
                    let v = input.add(token * stride + i).read();
                    let (a, b, c) = (past(0), past(1), past(2));
                    let w = weights.add(4 * i);
                    let sum = v * w.add(3).read();
                    let sum = sum + a * w.read();
                    let sum = sum + b * w.add(1).read();
                    let sum = sum + c * w.add(2).read();
                    slot(place).write(v);
                    sum * sigmoid(sum)
                } else if at < PACE_AT {
                    let gates = input.add(token * stride + channels);
                    gates.add(head * VALUE + at - GATES_AT).read()
                } else {
                    let rates = rates.add(token * rates_apart as usize);
                    if at == PACE_AT {
                        rates.add(head).read()
                    } else {
                        rates.add(heads + head * ROUNDS + at - PACE_AT - 1).read()
                    }
                };
                stage.add(j).write(v);
                j += thread::blockDim_x() as usize;
            }
            thread::sync_threads();
            let (speed, bias) = (speed.add(head).read(), bias.add(head).read());
            while warp < VALUE / ROWS {
                let old = state(warp, from as usize);
                let mut rows = [[0.0f32; 4]; ROWS];
                four!(r {
                    four!(c {
                        rows[r][c] = old.add(r * KEY + c * LINE).read();
                    });
                });
                let mut token = 0;
                while token < tokens {
                    let now = stage.add(token * STAGED);
                    let pace = now.add(PACE_AT).read();
                    let fade = (speed * (1.0 + (pace + bias).exp()).ln()).exp();
                    four!(r {
                        four!(c {
                            rows[r][c] *= fade;
                        });
                    });
                    repeat!(round {
                        let key = unit(lanes(now.add(KEYS_AT + round * KEY)));
                        let share = sigmoid(now.add(PACE_AT + 1 + round).read());
                        let values = now.add(VALUES_AT + round * VALUE + warp * ROWS);
                        four!(r {
                            let missing = share * (values.add(r).read() - against(rows[r], key));
                            four!(c {
                                rows[r][c] += missing * key[c];
                            });
                        });
                    } 0 1 2);
                    let query = unit(lanes(now));
                    let mut mine = 0.0f32;
                    four!(r {
                        let open = now.add(GATES_AT + warp * ROWS + r).read();
                        let v = against(rows[r], query) * (1.0 / 11.313_708_5) * open * sigmoid(open);
                        if r == lane {
                            mine = v;
                        }
                    });
                    if lane < ROWS {
                        opened.add(token * VALUE + warp * ROWS + lane).write(mine);
                    }
                    let new = state(warp, token);
                    four!(r {
                        four!(c {
                            new.add(r * KEY + c * LINE).write(rows[r][c]);
                        });
                    });
                    token += 1;
                }
                warp += warps;
            }
            thread::sync_threads();
            if tid < VALUE {
                let mut token = 0;
                while token < tokens {
                    let opened = opened.add(token * VALUE);
                    let own = opened.add(lane % 8 * 8);
                    let mut square = 0.0f32;
                    eight!(r {
                        let v = own.add(r).read();
                        square += v * v;
                    });
                    let of = |k: u32| warp::shuffle_f32(square, k);
                    let (a, b) = (of(0) + of(1), of(2) + of(3));
                    let (c, d) = (of(4) + of(5), of(6) + of(7));
                    let scale = 1.0 / ((a + b + c + d) / VALUE as f32 + eps).sqrt();
                    let at = head * VALUE + tid;
                    let v = opened.add(tid).read() * scale * norm.add(at).read();
                    out.add(token * heads * VALUE + at).write(v);
                    token += 1;
                }
            }
        }
    }
}
