use super::qwen3::Config;
use super::{Knob, Model, check_tokens};
use crate::device::{Batch, Device, Res, Single, Weights, grid, ptr};
use crate::format::{Brain, Half};
use crate::kernels::{
    ADD, ATTEND_BLOCK, BLOCK, GATE, GROUP, HEAD, MAX_KEYS, MAX_PARTS, NORM, PLAIN, SILU, STORE,
    attention,
};
use crate::matrix::{Matrix, Storage};
use crate::rounds::Copying;
use crate::source::Source;
use cuda_core::{DeviceBuffer, LaunchConfig};

const CHUNK: usize = 1024;
const READ_TOKENS: &str = "read_tokens";
const MOST_COPIED: usize = 7;
const COPYING: Copying = Copying {
    sure: 0.97,
    alone: 4,
    agreed: 0,
    most: MOST_COPIED,
};

struct Layer {
    input_norm: DeviceBuffer<f32>,
    qkv: Weights,
    query_norm: DeviceBuffer<f32>,
    key_norm: DeviceBuffer<f32>,
    output: Weights,
    ffn_norm: DeviceBuffer<f32>,
    gate_up: Weights,
    down: Weights,
    keys: DeviceBuffer<u16>,
    values: DeviceBuffer<u16>,
}

pub struct Decoder {
    cfg: Config,
    context: usize,
    chunk: usize,
    device: Device,
    attention: attention::gpu::LoadedModule,
    half_core: bool,
    embed: Weights,
    norm: DeviceBuffer<f32>,
    layers: Vec<Layer>,
    rope: DeviceBuffer<f32>,
    ids: DeviceBuffer<u32>,
    hidden: DeviceBuffer<f32>,
    wide: DeviceBuffer<f32>,
    mixed: DeviceBuffer<f32>,
    pieces: DeviceBuffer<f32>,
    weights: DeviceBuffer<f32>,
    high: DeviceBuffer<u16>,
    low: DeviceBuffer<u16>,
    gated_high: DeviceBuffer<u16>,
    gated_low: DeviceBuffer<u16>,
}

fn rope_table(context: usize, theta: f64) -> Vec<f32> {
    let width = HEAD as usize;
    let mut table = vec![0f32; context * width];
    for (position, row) in table.chunks_exact_mut(width).enumerate() {
        for i in 0..width / 2 {
            let angle = position as f64 * theta.powf(-2.0 * i as f64 / width as f64);
            row[i] = angle.cos() as f32;
            row[width / 2 + i] = angle.sin() as f32;
        }
    }
    table
}

fn copying_with(mut storages: impl Iterator<Item = Storage>) -> Copying {
    match storages.all(|storage| storage == Storage::Bf16) {
        true => COPYING,
        false => Copying::OFF,
    }
}

impl Decoder {
    pub fn load(
        cfg: Config,
        source: &dyn Source,
        target: Option<Storage>,
        context: usize,
    ) -> Res<Self> {
        if context == 0 || context > MAX_KEYS || context % GROUP as usize != 0 {
            return Err(format!("context up to {MAX_KEYS}, a multiple of {GROUP}").into());
        }
        let device = Device::open(cfg.eps, cfg.vocab)?;
        let mut half_core = None;
        let mut matrix = |parts: &[(String, usize)], cols: usize| -> Res<Weights> {
            let read = |(name, rows): &(String, usize)| {
                let m = source.matrix(name, *rows, cols)?;
                match target {
                    Some(target) => m.convert(target),
                    None => Ok(m),
                }
            };
            let m = Matrix::stack(parts.iter().map(read).collect::<Result<_, String>>()?)?;
            if *half_core.get_or_insert(m.storage == Storage::F16) != (m.storage == Storage::F16) {
                return Err("F16 matrices mixed with other formats are not supported".into());
            }
            device.upload(&m)
        };
        let vector = |name: String, len: usize| device.vector(&source.vector(&name, len)?);
        let (names, hidden, head, ffn) = (cfg.names, cfg.hidden, cfg.head, cfg.ffn);
        let (query_dim, kv_dim) = (cfg.heads * head, cfg.kv_heads * head);
        let embed = matrix(&[(names.embed.into(), cfg.vocab)], hidden)?;
        let norm = vector(names.norm.into(), hidden)?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let name = |part: &str| format!("{}.{i}.{part}.weight", names.layer);
            let qkv = [
                (name(names.query), query_dim),
                (name(names.key), kv_dim),
                (name(names.value), kv_dim),
            ];
            layers.push(Layer {
                input_norm: vector(name(names.input_norm), hidden)?,
                qkv: matrix(&qkv, hidden)?,
                query_norm: vector(name(names.query_norm), head)?,
                key_norm: vector(name(names.key_norm), head)?,
                output: matrix(&[(name(names.output), hidden)], query_dim)?,
                ffn_norm: vector(name(names.ffn_norm), hidden)?,
                gate_up: matrix(&[(name(names.gate), ffn), (name(names.up), ffn)], hidden)?,
                down: matrix(&[(name(names.down), hidden)], ffn)?,
                keys: device.zeroed(context * kv_dim)?,
                values: device.zeroed(context * kv_dim)?,
            });
        }
        let widest_input = hidden.max(query_dim);
        Ok(Self {
            context,
            chunk: CHUNK,
            attention: attention::gpu::load(&device.context)?,
            half_core: half_core == Some(true),
            embed,
            norm,
            layers,
            rope: device.vector(&rope_table(context, cfg.theta))?,
            ids: device.zeroed(CHUNK)?,
            hidden: device.zeroed(CHUNK * hidden)?,
            wide: device.zeroed((2 * ffn).max(CHUNK * (query_dim + 2 * kv_dim)))?,
            mixed: device.zeroed(query_dim)?,
            pieces: device.zeroed(MAX_PARTS * query_dim)?,
            weights: device.zeroed(MAX_PARTS * cfg.heads)?,
            high: device.zeroed(CHUNK * widest_input)?,
            low: device.zeroed(CHUNK * widest_input)?,
            gated_high: device.zeroed(CHUNK * ffn)?,
            gated_low: device.zeroed(CHUNK * ffn)?,
            cfg,
            device,
        })
    }

    fn normalize(&self, tokens: usize, norm: &DeviceBuffer<f32>) -> Res<()> {
        let (high, low, hidden) = (ptr(&self.high), ptr(&self.low), ptr(&self.hidden));
        let (s, g, cols, eps) = (
            &self.device.stream,
            &self.device.dense,
            self.cfg.hidden as u32,
            self.cfg.eps,
        );
        self.device
            .timed("normalize", 8 * tokens * self.cfg.hidden, || unsafe {
                let blocks = grid(tokens, BLOCK);
                Ok(if self.half_core {
                    g.normalize::<Half>(s, blocks, hidden, ptr(norm), high, low, cols, eps)?
                } else {
                    g.normalize::<Brain>(s, blocks, hidden, ptr(norm), high, low, cols, eps)?
                })
            })
    }

    fn attention(&self, layer: &Layer, tokens: usize, pos: usize) -> Res<()> {
        let (s, g, c) = (&self.device.stream, &self.attention, &self.cfg);
        let (heads, kv_heads) = (c.heads as u32, c.kv_heads as u32);
        let (before, context) = (pos as u32, self.context as u32);
        let (keys, values) = (ptr(&layer.keys), ptr(&layer.values));
        let (qkv, mixed) = (ptr(&self.wide), ptr(&self.mixed));
        let parts = if tokens == 1 {
            (pos / 32).clamp(1, MAX_PARTS)
        } else {
            1
        };
        let (columns, units) = if tokens == 1 {
            (kv_heads, parts)
        } else {
            (heads, tokens.div_ceil(GROUP as usize))
        };
        let blocks = LaunchConfig {
            grid_dim: (columns, (units as u32).div_ceil(ATTEND_BLOCK / 32), 1),
            block_dim: (ATTEND_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let target = if parts > 1 { ptr(&self.pieces) } else { mixed };
        let (high, low) = (ptr(&self.high), ptr(&self.low));
        let weights = ptr(&self.weights);
        let place = grid(tokens * (c.heads + c.kv_heads), HEAD);
        let read = 4 * c.kv_heads * HEAD as usize * (pos + tokens.div_ceil(2)) * tokens;
        unsafe {
            let rope = ptr(&self.rope).add(pos * HEAD as usize);
            let (query_norm, key_norm) = (ptr(&layer.query_norm), ptr(&layer.key_norm));
            self.device.timed("place_heads", tokens, || {
                Ok(g.place_heads(
                    s, place, qkv, query_norm, key_norm, rope, keys, values, before, context,
                    heads, kv_heads, c.eps,
                )?)
            })?;
            self.device.timed("attend", read, || {
                let (keys, values) = (keys as *const u32, values as *const u32);
                let (tokens, parts) = (tokens as u32, parts as u32);
                Ok(if self.half_core {
                    g.attend::<Half>(
                        s, blocks, qkv, keys, values, target, high, low, weights, tokens, before,
                        context, heads, kv_heads, parts,
                    )?
                } else {
                    g.attend::<Brain>(
                        s, blocks, qkv, keys, values, target, high, low, weights, tokens, before,
                        context, heads, kv_heads, parts,
                    )?
                })
            })?;
            if parts > 1 {
                self.device.timed("merge_parts", parts, || {
                    Ok(g.merge_parts(
                        s,
                        grid(c.heads, HEAD),
                        target,
                        weights,
                        mixed,
                        heads,
                        parts as u32,
                    )?)
                })?;
            }
        }
        Ok(())
    }

    fn layer_single(&self, layer: &Layer, pos: usize) -> Res<()> {
        let (hidden, wide) = (ptr(&self.hidden), ptr(&self.wide));
        self.device.gemv(Single {
            name: "qkv",
            weights: &layer.qkv,
            input: hidden,
            norm: Some(&layer.input_norm),
            mode: NORM,
            output: wide,
            finish: STORE,
        })?;
        self.attention(layer, 1, pos)?;
        self.device.gemv(Single {
            name: "output",
            weights: &layer.output,
            input: ptr(&self.mixed),
            norm: None,
            mode: PLAIN,
            output: hidden,
            finish: ADD,
        })?;
        self.device.gemv(Single {
            name: "gate_up",
            weights: &layer.gate_up,
            input: hidden,
            norm: Some(&layer.ffn_norm),
            mode: NORM,
            output: wide,
            finish: STORE,
        })?;
        self.device.gemv(Single {
            name: "down",
            weights: &layer.down,
            input: wide,
            norm: None,
            mode: SILU,
            output: hidden,
            finish: ADD,
        })
    }

    fn layer_batch(&self, layer: &Layer, tokens: usize, pos: usize) -> Res<()> {
        let (hidden, wide) = (ptr(&self.hidden), ptr(&self.wide));
        let input = (ptr(&self.high) as *const u16, ptr(&self.low) as *const u16);
        let gated = (
            ptr(&self.gated_high) as *const u16,
            ptr(&self.gated_low) as *const u16,
        );
        let out = (ptr(&self.gated_high), ptr(&self.gated_low));
        self.normalize(tokens, &layer.input_norm)?;
        self.device.gemm(
            tokens,
            Batch {
                name: "qkv",
                weights: &layer.qkv,
                input,
                stride: layer.qkv.cols,
                gated: out,
                output: wide,
                finish: STORE,
            },
        )?;
        self.attention(layer, tokens, pos)?;
        self.device.gemm(
            tokens,
            Batch {
                name: "output",
                weights: &layer.output,
                input,
                stride: layer.output.cols,
                gated: out,
                output: hidden,
                finish: ADD,
            },
        )?;
        self.normalize(tokens, &layer.ffn_norm)?;
        self.device.gemm(
            tokens,
            Batch {
                name: "gate_up",
                weights: &layer.gate_up,
                input,
                stride: layer.gate_up.cols,
                gated: out,
                output: wide,
                finish: GATE,
            },
        )?;
        self.device.gemm(
            tokens,
            Batch {
                name: "down",
                weights: &layer.down,
                input: gated,
                stride: layer.down.cols,
                gated: out,
                output: hidden,
                finish: ADD,
            },
        )
    }
}

impl Model for Decoder {
    fn device(&mut self) -> &mut Device {
        &mut self.device
    }

    fn chunk(&self) -> usize {
        self.chunk
    }

    fn knobs(&self) -> Vec<Knob> {
        vec![Knob {
            name: READ_TOKENS,
            read: Some(3 * CHUNK),
            values: vec![CHUNK, CHUNK / 2, CHUNK / 4, CHUNK / 8],
            now: self.chunk,
        }]
    }

    fn turn(&mut self, knob: &str, value: usize) -> Res<()> {
        if knob != READ_TOKENS || !(1..=CHUNK).contains(&value) {
            return Err(format!("{knob} cannot be {value}").into());
        }
        self.chunk = value;
        Ok(())
    }

    fn copying(&self) -> Copying {
        let layers = self.layers.iter();
        let all = layers.flat_map(|l| [&l.qkv, &l.output, &l.gate_up, &l.down]);
        copying_with(all.chain([&self.embed]).map(|w| w.storage))
    }

    fn most_guesses(&self, pos: usize) -> usize {
        MOST_COPIED.min(self.context - pos - 1)
    }

    fn forward(&mut self, tokens: &[u32], pos: usize) -> Res<()> {
        check_tokens(tokens, pos, CHUNK, self.context, self.cfg.vocab)?;
        let count = tokens.len();
        let mut ids = [0u32; CHUNK];
        ids[..count].copy_from_slice(tokens);
        self.ids.copy_from_host(&self.device.stream, &ids)?;
        self.device
            .embed(&self.embed, ptr(&self.ids), count, ptr(&self.hidden))?;
        for layer in &self.layers {
            if count == 1 {
                self.layer_single(layer, pos)?;
            } else {
                self.layer_batch(layer, count, pos)?;
            }
        }
        Ok(())
    }

    fn greedy_after(&mut self, count: usize) -> Res<u32> {
        let last = unsafe { ptr(&self.hidden).add((count - 1) * self.cfg.hidden) };
        self.device.greedy(&self.embed, last, Some(&self.norm))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_layer_in_another_format_turns_copying_off() {
        let with = |storages: &[Storage]| copying_with(storages.iter().copied());
        assert_eq!(with(&[Storage::Bf16; 5]), COPYING);
        for other in [Storage::F16, Storage::Int8, Storage::MxFp8] {
            assert_eq!(with(&[Storage::Bf16, other, Storage::Bf16]), Copying::OFF);
        }
    }
}
