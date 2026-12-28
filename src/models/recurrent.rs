use crate::device::{Device, Res, grid, ptr};
use crate::kernels::BLOCK;
use crate::kernels::recurrent::{MAX_VALUE, THREADS, gpu};
use cuda_core::DeviceBuffer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_width: usize,
    pub value_width: usize,
    pub taps: usize,
}

impl Shape {
    pub fn check(&self) -> Result<(), String> {
        if self.key_heads == 0
            || !(1..=65535).contains(&self.value_heads)
            || !self.value_heads.is_multiple_of(self.key_heads)
            || !matches!(self.key_width, 32 | 64 | 96 | 128)
            || !(1..=MAX_VALUE).contains(&self.value_width)
            || !(1..=32).contains(&self.taps)
        {
            return Err(format!("unsupported gated delta dimensions {self:?}"));
        }
        Ok(())
    }

    pub fn channels(&self) -> usize {
        2 * self.key_heads * self.key_width + self.value_heads * self.value_width
    }

    fn cells(&self) -> usize {
        self.value_heads * self.value_width * self.key_width
    }

    pub fn state_bytes(&self) -> usize {
        (self.cells() + self.channels() * self.taps) * size_of::<f32>()
    }
}

pub struct State {
    shape: Shape,
    history: DeviceBuffer<f32>,
    memory: DeviceBuffer<f32>,
}

impl State {
    pub fn copy_to(&self, device: &Device, other: &State) -> Res<()> {
        if self.shape != other.shape {
            return Err("incompatible recurrent states".into());
        }
        device.copy(ptr(&self.history), ptr(&other.history), self.history.len())?;
        device.copy(ptr(&self.memory), ptr(&other.memory), self.memory.len())
    }

    pub fn clear(&self, device: &Device) -> Res<()> {
        device.clear(ptr(&self.history), self.history.len())?;
        device.clear(ptr(&self.memory), self.memory.len())
    }

    pub fn new(device: &Device, shape: Shape) -> Res<Self> {
        shape.check()?;
        Ok(Self {
            shape,
            history: device.zeroed(shape.channels() * shape.taps)?,
            memory: device.zeroed(shape.cells())?,
        })
    }

    pub fn step(
        &self,
        device: &Device,
        gpu: &gpu::LoadedModule,
        pos: usize,
        qkv: *const f32,
        z: *const f32,
        a: *const f32,
        b: *const f32,
        conv: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        norm: *const f32,
        eps: f32,
        out: *mut f32,
    ) -> Res<()> {
        let s = self.shape;
        let channels = s.channels();
        let history = ptr(&self.history);
        let reset = u32::from(pos == 0);
        let stream = device.now();
        device.timed("causal_silu", 12 * channels * s.taps, || unsafe {
            Ok(gpu.causal_silu(
                stream,
                grid(channels.div_ceil(BLOCK as usize), BLOCK),
                qkv,
                conv,
                history,
                channels as u32,
                s.taps as u32,
                reset,
            )?)
        })?;
        device.timed("gated_delta", 8 * self.memory.len(), || unsafe {
            Ok(gpu.gated_delta(
                stream,
                grid(s.value_heads, THREADS),
                history.add((s.taps - 1) * channels),
                z,
                a,
                b,
                a_log,
                dt_bias,
                norm,
                ptr(&self.memory),
                out,
                s.key_heads as u32,
                (s.value_heads / s.key_heads) as u32,
                s.key_width as u32,
                s.value_width as u32,
                eps,
                reset,
            )?)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN: Shape = Shape {
        key_heads: 16,
        value_heads: 48,
        key_width: 128,
        value_width: 128,
        taps: 4,
    };
    const EPS: f32 = 1.0e-5;

    #[test]
    fn dimensions_bound_every_state_access() {
        QWEN.check().unwrap();
        assert_eq!(QWEN.channels(), 10240);
        assert_eq!(QWEN.state_bytes(), 4 * (48 * 128 * 128 + 4 * 10240));
        for bad in [
            Shape {
                key_heads: 0,
                ..QWEN
            },
            Shape {
                value_heads: 47,
                ..QWEN
            },
            Shape {
                value_heads: usize::MAX,
                ..QWEN
            },
            Shape {
                key_width: 40,
                ..QWEN
            },
            Shape {
                key_width: 160,
                ..QWEN
            },
            Shape {
                value_width: 0,
                ..QWEN
            },
            Shape {
                value_width: 257,
                ..QWEN
            },
            Shape { taps: 0, ..QWEN },
            Shape { taps: 33, ..QWEN },
        ] {
            assert!(bad.check().is_err());
        }
    }

    struct Weights {
        conv: Vec<f32>,
        speed: Vec<f32>,
        bias: Vec<f32>,
        norm: Vec<f32>,
    }

    struct Projection {
        qkv: Vec<f32>,
        z: Vec<f32>,
        a: Vec<f32>,
        b: Vec<f32>,
    }

    fn reference(s: Shape, w: &Weights, inputs: &[Projection], state: &mut [f64]) -> Vec<f64> {
        let x = inputs.last().unwrap();
        let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
        let mixed: Vec<_> = w
            .conv
            .chunks_exact(s.taps)
            .enumerate()
            .map(|(i, kernel)| {
                let value: f64 = inputs
                    .iter()
                    .rev()
                    .zip(kernel.iter().rev())
                    .map(|(token, &weight)| token.qkv[i] as f64 * weight as f64)
                    .sum();
                value * sig(value)
            })
            .collect();
        let (q, rest) = mixed.split_at(s.key_heads * s.key_width);
        let (k, v) = rest.split_at(q.len());
        let mut result = vec![0.0; v.len()];
        for h in 0..s.value_heads {
            let start = (h * s.key_heads / s.value_heads) * s.key_width;
            let unit = |input: &[f64]| {
                let row = &input[start..start + s.key_width];
                let length = (row.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
                row.iter().map(|v| v / length).collect::<Vec<_>>()
            };
            let (qh, kh) = (unit(q), unit(k));
            let dt = (x.a[h] as f64 + w.bias[h] as f64).exp().ln_1p();
            let decay = (-(w.speed[h] as f64).exp() * dt).exp();
            let beta = sig(x.b[h] as f64);
            let block = &mut result[h * s.value_width..(h + 1) * s.value_width];
            for (j, out) in block.iter_mut().enumerate() {
                let at = h * s.value_width + j;
                let row = &mut state[at * s.key_width..(at + 1) * s.key_width];
                let old = row.iter().zip(&kh).map(|(cell, k)| cell * k).sum::<f64>() * decay;
                let residual = beta * (v[at] - old);
                for i in 0..s.key_width {
                    row[i] = decay * row[i] + residual * kh[i];
                    *out += qh[i] * row[i];
                }
                *out /= (s.key_width as f64).sqrt();
            }
            let rms = (block.iter().map(|x| x * x).sum::<f64>() / s.value_width as f64
                + EPS as f64)
                .sqrt();
            for (j, y) in block.iter_mut().enumerate() {
                let z = x.z[h * s.value_width + j] as f64;
                *y *= w.norm[j] as f64 * z * sig(z) / rms;
            }
        }
        result
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn grouped_delta_matches_scalar_steps_and_resets() -> Res<()> {
        let d = Device::open(EPS, 1)?;
        let gpu = gpu::load(&d.context)?;
        let mut seed = 43u32;
        let mut data = |len: usize| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed as i32 as f32) / 2147483648.0
                })
                .collect()
        };
        for s in [
            Shape {
                key_heads: 2,
                value_heads: 2,
                key_width: 32,
                value_width: 17,
                taps: 1,
            },
            Shape {
                key_heads: 3,
                value_heads: 6,
                key_width: 64,
                value_width: 64,
                taps: 3,
            },
            Shape {
                key_heads: 1,
                value_heads: 4,
                key_width: 96,
                value_width: 256,
                taps: 7,
            },
            QWEN,
        ] {
            let w = Weights {
                conv: data(s.channels() * s.taps),
                speed: data(s.value_heads),
                bias: data(s.value_heads),
                norm: data(s.value_width),
            };
            let conv = d.vector(&w.conv)?;
            let speed = d.vector(&w.speed)?;
            let bias = d.vector(&w.bias)?;
            let norm = d.vector(&w.norm)?;
            let state = State::new(&d, s)?;
            let len = s.value_heads * s.value_width;
            let out = d.zeroed(len)?;
            for count in [s.taps + 2, 2] {
                let mut memory = vec![0.0; s.cells()];
                let mut inputs = Vec::new();
                for pos in 0..count {
                    let p = Projection {
                        qkv: data(s.channels()),
                        z: data(len),
                        a: data(s.value_heads),
                        b: data(s.value_heads),
                    };
                    let qkv = d.vector(&p.qkv)?;
                    let z = d.vector(&p.z)?;
                    let a = d.vector(&p.a)?;
                    let b = d.vector(&p.b)?;
                    state.step(
                        &d,
                        &gpu,
                        pos,
                        ptr(&qkv),
                        ptr(&z),
                        ptr(&a),
                        ptr(&b),
                        ptr(&conv),
                        ptr(&speed),
                        ptr(&bias),
                        ptr(&norm),
                        EPS,
                        ptr(&out),
                    )?;
                    inputs.push(p);
                    let expected = reference(s, &w, &inputs, &mut memory);
                    let compare = |actual: Vec<f32>, expected: &[f64]| {
                        assert_eq!(actual.len(), expected.len());
                        for (i, (&x, &y)) in actual.iter().zip(expected).enumerate() {
                            assert!(
                                (x as f64 - y).abs() <= 2e-5 + 2e-4 * y.abs(),
                                "{s:?} step {pos}, element {i}: {x} != {y}"
                            );
                        }
                    };
                    compare(out.to_host_vec(d.now())?, &expected);
                    compare(state.memory.to_host_vec(d.now())?, &memory);
                }
            }
            state.clear(&d)?;
            for buffer in [&state.memory, &state.history] {
                assert!(buffer.to_host_vec(d.now())?.iter().all(|&x| x == 0.0));
            }
        }
        Ok(())
    }
}
