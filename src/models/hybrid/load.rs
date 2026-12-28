use super::super::projection::{Projection, Scratch};
use super::{CHUNK, Config, Decoder, Draft, Kind, Layer, Mixer, Slot};
use crate::device::{Device, Res, Weights};
use crate::kernels::{TILE_ROWS, gated_attention, recurrent};
use crate::matrix::{Matrix, Storage};
use crate::models::block::{Block, Work, rope_table};
use crate::models::{gated_attention::Cache, recurrent::State};
use crate::source::{Kind as Dtype, Source};
use cuda_core::DeviceBuffer;

type Part = (&'static str, usize);

struct Projections {
    base: String,
    inputs: Vec<Part>,
    output: Part,
}

impl Config {
    fn projections(&self, base: &str, kind: Kind) -> Projections {
        match kind {
            Kind::LinearAttention => {
                let s = self.delta;
                let values = s.value_heads * s.value_width;
                Projections {
                    base: format!("{base}linear_attn."),
                    inputs: vec![
                        ("in_proj_qkv", s.channels()),
                        ("in_proj_z", values),
                        ("in_proj_a", s.value_heads),
                        ("in_proj_b", s.value_heads),
                    ],
                    output: ("out_proj", values),
                }
            }
            Kind::FullAttention => {
                let a = self.full;
                let (q, kv) = (a.width * a.heads, a.width * a.kv_heads);
                Projections {
                    base: format!("{base}self_attn."),
                    inputs: vec![("q_proj", 2 * q), ("k_proj", kv), ("v_proj", kv)],
                    output: ("o_proj", q),
                }
            }
        }
    }

    fn delta_vectors<T, E>(
        &self,
        vector: impl Fn(&str, &[usize]) -> Result<T, E>,
    ) -> Result<[T; 4], E> {
        let s = self.delta;
        Ok([
            vector("conv1d.weight", &[s.channels(), 1, s.taps])?,
            vector("A_log", &[s.value_heads])?,
            vector("dt_bias", &[s.value_heads])?,
            vector("norm.weight", &[s.value_width])?,
        ])
    }

    fn gate_up(&self) -> [Part; 2] {
        [("mlp.gate_proj", self.ffn), ("mlp.up_proj", self.ffn)]
    }

    pub(crate) fn check_remaining(&self, source: &dyn Source) -> Result<(), String> {
        let matrix = |base: &str, parts: &[Part], columns: usize| -> Result<(), String> {
            for &(name, rows) in parts {
                let path = format!("{base}{name}.weight");
                if source.shaped(&path, &[rows, columns])?.kind != Dtype::Bf16 {
                    return Err(format!("{path}: expected BF16"));
                }
            }
            Ok(())
        };
        let vector = |path: &str, dims: &[usize]| match source.shaped(path, dims)?.kind {
            Dtype::Bf16 | Dtype::F16 | Dtype::F32 => Ok(()),
            kind => Err(format!("{path}: a vector in {kind:?} is not supported")),
        };
        let norm =
            |base: &str, name: &str, width| vector(&format!("{base}{name}.weight"), &[width]);
        let h = self.hidden;
        let prefix = format!("{}.", self.prefix);
        matrix(&prefix, &[("embed_tokens", self.vocab)], h)?;
        matrix("", &[("lm_head", self.vocab)], h)?;
        norm(&prefix, "norm", h)?;
        let layer = |base: &str, kind: Kind| -> Result<(), String> {
            norm(base, "input_layernorm", h)?;
            norm(base, "post_attention_layernorm", h)?;
            let p = self.projections(base, kind);
            matrix(&p.base, &p.inputs, h)?;
            matrix(&p.base, &[(p.output.0, h)], p.output.1)?;
            match kind {
                Kind::LinearAttention => {
                    self.delta_vectors(|name, dims| vector(&format!("{}{name}", p.base), dims))?;
                }
                Kind::FullAttention => {
                    for name in ["q_norm", "k_norm"] {
                        norm(&p.base, name, self.full.width)?;
                    }
                }
            }
            Ok(())
        };
        for (i, &kind) in self.layers.iter().enumerate() {
            layer(&format!("{prefix}layers.{i}."), kind)?;
        }
        if self.mtp {
            for name in ["pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"] {
                norm("mtp.", name, h)?;
            }
            matrix("mtp.", &[("fc", h)], 2 * h)?;
            let base = "mtp.layers.0.";
            layer(base, Kind::FullAttention)?;
            matrix(base, &self.gate_up(), h)?;
            matrix(base, &[("mlp.down_proj", h)], self.ffn)?;
        }
        Ok(())
    }
}

struct Loader<'a> {
    cfg: &'a Config,
    ctx: usize,
    slots: usize,
    source: &'a dyn Source,
    device: &'a Device,
}

fn grouped<T: Copy>(data: &mut [T], keys: usize, values: usize, size: usize) {
    let begin = data.len() - values * size;
    let heads = &mut data[begin..];
    let before = heads.to_vec();
    let repetitions = values / keys;
    for (i, head) in heads.chunks_exact_mut(size).enumerate() {
        let from = (i % repetitions * keys + i / repetitions) * size;
        head.copy_from_slice(&before[from..from + size]);
    }
}

impl Loader<'_> {
    fn matrix(&self, parts: &[(&str, usize)], columns: usize, base: &str) -> Res<Weights> {
        self.stack(parts, columns, base, 1)
    }

    fn stack(
        &self,
        parts: &[(&str, usize)],
        columns: usize,
        base: &str,
        alignment: usize,
    ) -> Res<Weights> {
        let mut rotation = None;
        let read = |(name, rows): &(&str, usize)| {
            let path = format!("{base}{name}.weight");
            let mut matrix = self.source.matrix(&path, *rows, columns)?;
            let signs = self.source.hadamard(&path)?;
            if rotation.replace(signs).is_some_and(|prev| prev != signs) {
                return Err(format!("{path}: incompatible input rotations"));
            }
            if self.source.grouped_values()
                && base.ends_with("linear_attn.")
                && name.starts_with("in_proj_")
            {
                let s = self.cfg.delta;
                let width = if matches!(*name, "in_proj_qkv" | "in_proj_z") {
                    s.value_width
                } else {
                    1
                };
                for data in [&mut matrix.codes, &mut matrix.scales] {
                    if !data.is_empty() {
                        let size = data.len() / rows * width;
                        grouped(data, s.key_heads, s.value_heads, size);
                    }
                }
            }
            let packed = matrix.storage == Storage::MxFp4
                && name.starts_with("mlp.")
                && !base.starts_with("mtp.");
            if !matches!(matrix.storage, Storage::Bf16 | Storage::Ternary) && !packed {
                return Err(format!("{path}: expected BF16"));
            }
            Ok(matrix)
        };
        let all = parts.iter().map(read).collect::<Result<Vec<_>, String>>()?;
        let matrix = Matrix::stack(all)?.fill_rows(alignment);
        let mut weights = self.device.upload(&matrix)?;
        if let Some(signs) = rotation.flatten() {
            let max = self.cfg.hidden.max(self.cfg.ffn).max(self.cfg.mixed());
            self.device.attach_signs(&mut weights, signs, CHUNK * max)?;
        }
        Ok(weights)
    }

    fn norm(&self, base: &str, name: &str, width: usize) -> Res<DeviceBuffer<f32>> {
        let name = format!("{base}{name}.weight");
        self.source.shaped(&name, &[width])?;
        let mut values = self.source.vector(&name, width)?;
        if !self.source.native_norms() {
            for v in &mut values {
                *v += 1.0;
            }
        }
        self.device.vector(&values)
    }

    fn delta(&self, base: &str) -> Res<Mixer> {
        let s = self.cfg.delta;
        let vector = |name: &str, dims: &[usize]| -> Res<DeviceBuffer<f32>> {
            let at = format!("{base}{name}");
            self.source.shaped(&at, dims)?;
            let mut data = self.source.vector(&at, dims.iter().product())?;
            if self.source.native_norms() && name == "A_log" {
                for a in &mut data {
                    if !a.is_finite() || *a >= 0.0 {
                        return Err(format!("{at}: expected a finite negative decay").into());
                    }
                    *a = (-*a).ln();
                }
            }
            if self.source.grouped_values() && name != "norm.weight" {
                let size = if name == "conv1d.weight" {
                    s.value_width * s.taps
                } else {
                    1
                };
                grouped(&mut data, s.key_heads, s.value_heads, size);
            }
            self.device.vector(&data)
        };
        let [conv, log, bias, norm] = self.cfg.delta_vectors(vector)?;
        Ok(Mixer::Linear {
            state: (0..self.slots)
                .map(|_| State::new(self.device, s))
                .collect::<Res<_>>()?,
            trial: (0..self.slots)
                .filter(|_| self.cfg.mtp)
                .map(|_| State::new(self.device, s))
                .collect::<Res<_>>()?,
            conv,
            log,
            bias,
            norm,
        })
    }

    fn full(&self, base: &str) -> Res<Mixer> {
        let a = self.cfg.full;
        Ok(Mixer::Full {
            cache: (0..self.slots)
                .map(|_| Cache::new(self.device, a, self.ctx))
                .collect::<Res<_>>()?,
            query: self.norm(base, "q_norm", a.width)?,
            key: self.norm(base, "k_norm", a.width)?,
        })
    }

    fn layer(&self, base: &str, kind: Kind) -> Res<Layer> {
        let c = self.cfg;
        let p = c.projections(base, kind);
        let mixer = match kind {
            Kind::LinearAttention => self.delta(&p.base)?,
            Kind::FullAttention => self.full(&p.base)?,
        };
        let mut inputs = p.inputs.as_slice();
        let tail = if kind == Kind::LinearAttention
            && self
                .source
                .hadamard(&format!("{}in_proj_qkv.weight", p.base))?
                .is_some()
        {
            let tail = self.matrix(&inputs[2..], c.hidden, &p.base)?;
            inputs = &inputs[..2];
            Some(tail)
        } else {
            None
        };
        let block = Block {
            input_norm: self.norm(base, "input_layernorm", c.hidden)?,
            qkv: self.stack(inputs, c.hidden, &p.base, TILE_ROWS as usize)?,
            output: self.matrix(&[(p.output.0, c.hidden)], p.output.1, &p.base)?,
            ffn_norm: self.norm(base, "post_attention_layernorm", c.hidden)?,
            gate_up: self.matrix(&c.gate_up(), c.hidden, base)?,
            down: self.matrix(&[("mlp.down_proj", c.hidden)], c.ffn, base)?,
        };
        Ok(Layer { block, mixer, tail })
    }
    fn draft(&self) -> Res<Draft> {
        let width = self.cfg.hidden;
        let norm = |name| self.norm("mtp.", name, width);
        Ok(Draft {
            projection: Projection {
                embedding: norm("pre_fc_norm_embedding")?,
                state: norm("pre_fc_norm_hidden")?,
                weight: self.matrix(&[("fc", width)], width * 2, "mtp.")?,
            },
            layer: self.layer("mtp.layers.0.", Kind::FullAttention)?,
            norm: norm("norm")?,
            previous: self.device.zeroed(CHUNK * width)?,
        })
    }
}

impl Decoder {
    pub fn load(cfg: Config, source: &dyn Source, context: usize, slots: usize) -> Res<Self> {
        if !(1..=super::config::SLOTS).contains(&slots) {
            return Err(
                format!("hybrid decoder supports 1..={} slots", super::config::SLOTS).into(),
            );
        }
        if context == 0 || context > cfg.context {
            return Err(format!("context must be in 1..={}", cfg.context).into());
        }
        let device = Device::open(cfg.eps, cfg.vocab)?;
        let load = Loader {
            cfg: &cfg,
            source,
            ctx: context,
            slots,
            device: &device,
        };
        let prefix = format!("{}.", cfg.prefix);
        let embed = load.matrix(&[("embed_tokens", cfg.vocab)], cfg.hidden, &prefix)?;
        let head = load.matrix(&[("lm_head", cfg.vocab)], cfg.hidden, "")?;
        let norm = load.norm(&prefix, "norm", cfg.hidden)?;
        let layers = cfg
            .layers
            .iter()
            .enumerate()
            .map(|(i, &kind)| load.layer(&format!("{prefix}layers.{i}."), kind))
            .collect::<Res<Vec<_>>>()?;
        let rope = device.vector(&rope_table(context, cfg.theta, cfg.full.rotary))?;
        let work = Work::new(
            &device,
            CHUNK,
            cfg.hidden,
            cfg.ffn,
            cfg.workspace_width(),
            cfg.mixed(),
            false,
        )?;
        Ok(Self {
            attention: gated_attention::gpu::load(&device.context)?,
            delta: recurrent::gpu::load(&device.context)?,
            ids: device.zeroed(CHUNK)?,
            embed,
            head,
            norm,
            layers,
            rope,
            encoder: None,
            scratch: Scratch::new(&device, CHUNK, cfg.hidden)?,
            rows: device.zeroed(CHUNK * cfg.hidden)?,
            mtp: cfg.mtp.then(|| load.draft()).transpose()?,
            slots: (0..slots)
                .map(|_| Slot::new(&device, &cfg))
                .collect::<Res<_>>()?,
            active: 0,
            drafts: cfg.mtp,
            crowd: crate::rounds::Guessing::OFF,
            last: Default::default(),
            work,
            context,
            cfg,
            device,
            available: 0,
            chunk: super::Reading(CHUNK),
        })
    }
}

#[cfg(test)]
mod accuracy;

#[cfg(test)]
#[test]
fn grouped_keeps_query_and_key_rows_and_groups_value_copies() {
    let mut values = [7, 8, 0, 1, 3, 4, 10, 11, 13, 14, 20, 21, 23, 24];
    grouped(&mut values, 2, 6, 2);
    assert_eq!(values, [7, 8, 0, 1, 10, 11, 20, 21, 3, 4, 13, 14, 23, 24]);
}
