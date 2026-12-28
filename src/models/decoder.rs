use super::block::{Block, Reading, Work, rope_table};
use super::qwen3::Config;
use super::{Knob, Model, check_tokens};
use crate::device::{Device, Res, Weights, grid, ptr};
use crate::format::{Brain, Half};
use crate::kernels::{ATTEND_BLOCK, GROUP, HEAD, MAX_KEYS, MAX_PARTS, attention};
use crate::matrix::{Matrix, Storage};
use crate::rounds::Copying;
use crate::source::Source;
use cuda_core::{DeviceBuffer, LaunchConfig};

const CHUNK: usize = 1024;
const MOST_COPIED: usize = 7;
const COPYING: Copying = Copying {
    sure: 0.97,
    alone: 4,
    agreed: 0,
    most: MOST_COPIED,
};

struct Layer {
    block: Block,
    query_norm: DeviceBuffer<f32>,
    key_norm: DeviceBuffer<f32>,
    keys: DeviceBuffer<u16>,
    values: DeviceBuffer<u16>,
}

pub struct Decoder {
    cfg: Config,
    context: usize,
    chunk: Reading<CHUNK>,
    device: Device,
    attention: attention::gpu::LoadedModule,
    half_core: bool,
    embed: Weights,
    norm: DeviceBuffer<f32>,
    layers: Vec<Layer>,
    rope: DeviceBuffer<f32>,
    ids: DeviceBuffer<u32>,
    work: Work,
    pieces: DeviceBuffer<f32>,
    weights: DeviceBuffer<f32>,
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
                block: Block {
                    input_norm: vector(name(names.input_norm), hidden)?,
                    qkv: matrix(&qkv, hidden)?,
                    output: matrix(&[(name(names.output), hidden)], query_dim)?,
                    ffn_norm: vector(name(names.ffn_norm), hidden)?,
                    gate_up: matrix(&[(name(names.gate), ffn), (name(names.up), ffn)], hidden)?,
                    down: matrix(&[(name(names.down), hidden)], ffn)?,
                },
                query_norm: vector(name(names.query_norm), head)?,
                key_norm: vector(name(names.key_norm), head)?,
                keys: device.zeroed(context * kv_dim)?,
                values: device.zeroed(context * kv_dim)?,
            });
        }
        Ok(Self {
            context,
            chunk: Reading(CHUNK),
            attention: attention::gpu::load(&device.context)?,
            half_core: half_core == Some(true),
            embed,
            norm,
            layers,
            rope: device.vector(&rope_table(context, cfg.theta, HEAD as usize))?,
            ids: device.zeroed(CHUNK)?,
            work: Work::new(
                &device,
                CHUNK,
                hidden,
                ffn,
                query_dim + 2 * kv_dim,
                query_dim,
                half_core == Some(true),
            )?,
            pieces: device.zeroed(MAX_PARTS * query_dim)?,
            weights: device.zeroed(MAX_PARTS * cfg.heads)?,
            cfg,
            device,
        })
    }

    fn attention(&self, layer: &Layer, tokens: usize, pos: usize) -> Res<()> {
        let (s, g, c) = (&self.device.stream, &self.attention, &self.cfg);
        let (heads, kv_heads) = (c.heads as u32, c.kv_heads as u32);
        let (before, context) = (pos as u32, self.context as u32);
        let (keys, values) = (ptr(&layer.keys), ptr(&layer.values));
        let (qkv, mixed) = (ptr(&self.work.wide), ptr(&self.work.mixed));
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
        let (high, low) = (ptr(&self.work.high), ptr(&self.work.low));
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
                    g.attend::<Half, Half, true>(
                        s,
                        blocks,
                        qkv,
                        keys,
                        values,
                        target,
                        high,
                        low,
                        weights,
                        tokens,
                        before,
                        context,
                        heads,
                        kv_heads,
                        parts,
                        (heads + 2 * kv_heads) * HEAD,
                        1.0 / (HEAD as f32).sqrt(),
                    )?
                } else {
                    g.attend::<Brain, Half, true>(
                        s,
                        blocks,
                        qkv,
                        keys,
                        values,
                        target,
                        high,
                        low,
                        weights,
                        tokens,
                        before,
                        context,
                        heads,
                        kv_heads,
                        parts,
                        (heads + 2 * kv_heads) * HEAD,
                        1.0 / (HEAD as f32).sqrt(),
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
}

impl Model for Decoder {
    fn device(&mut self) -> &mut Device {
        &mut self.device
    }

    fn chunk(&self) -> usize {
        self.chunk.0
    }

    fn knobs(&self) -> Vec<Knob> {
        self.chunk.knobs()
    }
    fn turn(&mut self, knob: &str, value: usize) -> Res<()> {
        self.chunk.turn(knob, value)
    }

    fn copying(&self) -> Copying {
        let layers = self.layers.iter();
        let all = layers.flat_map(|l| {
            [
                &l.block.qkv,
                &l.block.output,
                &l.block.gate_up,
                &l.block.down,
            ]
        });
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
            .embed(&self.embed, ptr(&self.ids), count, ptr(&self.work.hidden))?;
        for layer in &self.layers {
            self.work.apply(&self.device, &layer.block, count, || {
                self.attention(layer, count, pos)
            })?;
        }
        Ok(())
    }

    fn greedy_after(&mut self, count: usize) -> Res<u32> {
        let last = unsafe { ptr(&self.work.hidden).add((count - 1) * self.cfg.hidden) };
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
