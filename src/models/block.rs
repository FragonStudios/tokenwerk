use crate::device::{Batch, Device, Res, Single, Weights, grid, ptr};
use crate::format::{Brain, Half};
use crate::kernels::{ADD, BLOCK, GATE, NORM, PLAIN, SILU, STORE};
use cuda_core::DeviceBuffer;

pub struct Reading<const LIMIT: usize>(pub usize);

impl<const LIMIT: usize> Reading<LIMIT> {
    pub fn knobs(&self) -> Vec<super::Knob> {
        vec![super::Knob {
            name: "read_tokens",
            read: Some(3 * LIMIT),
            values: vec![LIMIT, LIMIT / 2, LIMIT / 4, LIMIT / 8],
            now: self.0,
        }]
    }

    pub fn turn(&mut self, knob: &str, value: usize) -> Res<()> {
        if knob != "read_tokens" || !(1..=LIMIT).contains(&value) {
            return Err(format!("{knob} cannot be {value}").into());
        }
        self.0 = value;
        Ok(())
    }
}

pub struct Block {
    pub input_norm: DeviceBuffer<f32>,
    pub qkv: Weights,
    pub output: Weights,
    pub ffn_norm: DeviceBuffer<f32>,
    pub gate_up: Weights,
    pub down: Weights,
}

pub struct Work {
    pub hidden: DeviceBuffer<f32>,
    pub wide: DeviceBuffer<f32>,
    pub mixed: DeviceBuffer<f32>,
    pub high: DeviceBuffer<u16>,
    pub low: DeviceBuffer<u16>,
    gated_high: DeviceBuffer<u16>,
    gated_low: DeviceBuffer<u16>,
    half_core: bool,
}

pub fn rope_table(context: usize, theta: f64, width: usize) -> Vec<f32> {
    rotary_table(context, theta, width, |position, _| position)
}

pub fn rotary_table(
    context: usize,
    theta: f64,
    width: usize,
    coordinate: impl Fn(usize, usize) -> usize,
) -> Vec<f32> {
    let mut table = vec![0f32; context * width];
    let rates: Vec<_> = (0..width / 2)
        .map(|i| theta.powf(-2.0 * i as f64 / width as f64))
        .collect();
    for (position, row) in table.chunks_exact_mut(width).enumerate() {
        for i in 0..width / 2 {
            let angle = coordinate(position, i) as f64 * rates[i];
            row[i] = angle.cos() as f32;
            row[width / 2 + i] = angle.sin() as f32;
        }
    }
    table
}

impl Work {
    pub fn new(
        device: &Device,
        chunk: usize,
        hidden: usize,
        ffn: usize,
        projected: usize,
        mixed: usize,
        half_core: bool,
    ) -> Res<Self> {
        let widest = hidden.max(mixed);
        Ok(Self {
            hidden: device.zeroed(chunk * hidden)?,
            wide: device.zeroed((2 * ffn).max(chunk * projected))?,
            mixed: device.zeroed(chunk * mixed)?,
            high: device.zeroed(chunk * widest)?,
            low: device.zeroed(chunk * widest)?,
            gated_high: device.zeroed(chunk * ffn)?,
            gated_low: device.zeroed(chunk * ffn)?,
            half_core,
        })
    }

    pub fn apply(
        &self,
        device: &Device,
        layer: &Block,
        tokens: usize,
        mix: impl FnOnce() -> Res<()>,
    ) -> Res<()> {
        if tokens == 1 {
            self.vectors(device, layer, 1, mix)
        } else {
            self.batch(device, layer, tokens, mix)
        }
    }

    fn normalize(&self, device: &Device, tokens: usize, norm: &DeviceBuffer<f32>) -> Res<()> {
        let (high, low, hidden) = (ptr(&self.high), ptr(&self.low), ptr(&self.hidden));
        let (s, g, cols, eps) = (&device.stream, &device.dense, norm.len() as u32, device.eps);
        device.timed("normalize", 8 * tokens * norm.len(), || unsafe {
            let blocks = grid(tokens, BLOCK);
            Ok(if self.half_core {
                g.normalize::<Half>(s, blocks, hidden, ptr(norm), high, low, cols, eps)?
            } else {
                g.normalize::<Brain>(s, blocks, hidden, ptr(norm), high, low, cols, eps)?
            })
        })
    }

    pub fn vectors(
        &self,
        device: &Device,
        layer: &Block,
        tokens: usize,
        mix: impl FnOnce() -> Res<()>,
    ) -> Res<()> {
        if tokens > self.wide.len() / layer.gate_up.rows
            || tokens > self.wide.len() / layer.qkv.rows
        {
            return Err("decoder vector batch exceeds workspace".into());
        }
        let (hidden, wide) = (ptr(&self.hidden), ptr(&self.wide));
        let project = |name, weights: &Weights, norm: &DeviceBuffer<f32>| {
            device.vectors(
                tokens,
                Single {
                    name,
                    weights,
                    input: hidden,
                    norm: Some(norm),
                    mode: NORM,
                    output: wide,
                    finish: STORE,
                },
            )
        };
        let add = |name, weights: &Weights, input, mode| {
            device.vectors(
                tokens,
                Single {
                    name,
                    weights,
                    input,
                    norm: None,
                    mode,
                    output: hidden,
                    finish: ADD,
                },
            )
        };
        project("qkv", &layer.qkv, &layer.input_norm)?;
        mix()?;
        add("output", &layer.output, ptr(&self.mixed), PLAIN)?;
        project("gate_up", &layer.gate_up, &layer.ffn_norm)?;
        add("down", &layer.down, wide, SILU)
    }

    fn batch(
        &self,
        device: &Device,
        layer: &Block,
        tokens: usize,
        mix: impl FnOnce() -> Res<()>,
    ) -> Res<()> {
        let (hidden, wide) = (ptr(&self.hidden), ptr(&self.wide));
        let input = (ptr(&self.high) as *const u16, ptr(&self.low) as *const u16);
        let gated = (
            ptr(&self.gated_high) as *const u16,
            ptr(&self.gated_low) as *const u16,
        );
        let out = (ptr(&self.gated_high), ptr(&self.gated_low));
        let project = |name, weights: &Weights, input, output, finish| {
            device.gemm(
                tokens,
                Batch {
                    name,
                    weights,
                    input,
                    stride: weights.cols,
                    gated: out,
                    output,
                    finish,
                },
            )
        };
        self.normalize(device, tokens, &layer.input_norm)?;
        project("qkv", &layer.qkv, input, wide, STORE)?;
        mix()?;
        project("output", &layer.output, input, hidden, ADD)?;
        self.normalize(device, tokens, &layer.ffn_norm)?;
        project("gate_up", &layer.gate_up, input, wide, GATE)?;
        project("down", &layer.down, gated, hidden, ADD)
    }
}
