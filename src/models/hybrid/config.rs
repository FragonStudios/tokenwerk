use super::super::{Room, gated_attention, recurrent};
use crate::kernels::{TILE_ROWS, WARPS};
use serde::Deserialize;
use serde_json::Value;

pub const SLOTS: usize = 8;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    LinearAttention,
    FullAttention,
}

pub struct Config {
    pub hidden: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub eps: f32,
    pub theta: f64,
    pub context: usize,
    pub stops: Vec<u32>,
    pub layers: Vec<Kind>,
    pub full: gated_attention::Shape,
    pub delta: recurrent::Shape,
    pub prefix: &'static str,
    pub mtp: bool,
}

#[derive(Deserialize)]
struct Rotary {
    rope_theta: f64,
    partial_rotary_factor: f64,
    rope_type: String,
}

#[derive(Deserialize)]
struct Text {
    hidden_size: usize,
    intermediate_size: usize,
    vocab_size: usize,
    rms_norm_eps: f32,
    max_position_embeddings: usize,
    eos_token_id: u32,
    num_hidden_layers: usize,
    layer_types: Vec<Kind>,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rope_parameters: Rotary,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_conv_kernel_dim: usize,
    hidden_act: String,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    tie_word_embeddings: bool,
}

impl Config {
    pub fn from_qwen(json: &Value, generation: Option<&Value>) -> Result<Self, String> {
        let (text, prefix) = if json["model_type"] == "qwen3_5_text" {
            (json, "model")
        } else {
            (&json["text_config"], "model.language_model")
        };
        let t = Text::deserialize(text).map_err(|e| format!("qwen3_5 text config: {e}"))?;
        let mtp = match text.get("mtp_num_hidden_layers") {
            None => false,
            Some(n) if n == 0 => false,
            Some(n) if n == 1 && text["mtp_use_dedicated_embeddings"] != true => true,
            _ => return Err("expected a single MTP layer with shared embeddings".into()),
        };
        let rope = t.rope_parameters;
        let rotary = t.head_dim as f64 * rope.partial_rotary_factor;
        if t.hidden_act != "silu"
            || t.attention_bias
            || t.tie_word_embeddings
            || json["tie_word_embeddings"] == true
            || text["attn_output_gate"] == false
            || rope.rope_type != "default"
            || !(0.0..=1.0).contains(&rope.partial_rotary_factor)
            || rotary.fract() != 0.0
            || rotary < 2.0
            || t.layer_types.len() != t.num_hidden_layers
        {
            return Err("unsupported qwen3_5 layer, gating or rotary configuration".into());
        }
        let mut stops = Vec::new();
        if let Some(end) = generation.and_then(|g| g.get("eos_token_id")) {
            if let Some(id) = end.as_u64() {
                stops.push(u32::try_from(id).map_err(|_| "invalid stop token")?);
            } else {
                stops = Vec::<u32>::deserialize(end).map_err(|e| format!("stop tokens: {e}"))?;
            }
        }
        if !stops.contains(&t.eos_token_id) {
            stops.push(t.eos_token_id);
        }
        let config = Self {
            hidden: t.hidden_size,
            ffn: t.intermediate_size,
            vocab: t.vocab_size,
            eps: t.rms_norm_eps,
            theta: rope.rope_theta,
            context: t.max_position_embeddings,
            stops,
            layers: t.layer_types,
            full: gated_attention::Shape {
                heads: t.num_attention_heads,
                kv_heads: t.num_key_value_heads,
                width: t.head_dim,
                rotary: rotary as usize,
            },
            delta: recurrent::Shape {
                key_heads: t.linear_num_key_heads,
                value_heads: t.linear_num_value_heads,
                key_width: t.linear_key_head_dim,
                value_width: t.linear_value_head_dim,
                taps: t.linear_conv_kernel_dim,
            },
            prefix,
            mtp,
        };
        config.check()?;
        Ok(config)
    }

    fn check(&self) -> Result<(), String> {
        self.full.check()?;
        self.delta.check()?;
        let widths = [
            self.hidden,
            self.ffn,
            self.full.heads * self.full.width,
            self.delta.value_heads * self.delta.value_width,
        ];
        if widths
            .iter()
            .any(|&width| width == 0 || width > 32768 || !width.is_multiple_of(1024))
            || self.vocab == 0
            || self.vocab > 1 << 20
            || !self.vocab.is_multiple_of(WARPS as usize)
            || self.stops.iter().any(|&id| id as usize >= self.vocab)
            || !(1..=1 << 20).contains(&self.context)
            || !(1..=512).contains(&self.layers.len())
            || !self.eps.is_finite()
            || self.eps <= 0.0
            || !self.theta.is_finite()
            || self.theta <= 0.0
            || self.projected() > 65536
        {
            return Err("unsupported hybrid decoder dimensions, token ids or scaling".into());
        }
        Ok(())
    }

    pub fn projected(&self) -> usize {
        let d = self.delta;
        let a = self.full;
        let full = 2 * (a.heads + a.kv_heads) * a.width;
        let linear = d.channels() + d.value_heads * (d.value_width + 2);
        full.max(linear).next_multiple_of(TILE_ROWS as usize)
    }

    pub fn mixed(&self) -> usize {
        (self.delta.value_width * self.delta.value_heads).max(self.full.heads * self.full.width)
    }

    pub fn workspace_width(&self) -> usize {
        self.projected()
            .max(self.hidden)
            .max((4 * SLOTS * self.ffn).div_ceil(super::CHUNK))
    }

    pub fn room(&self, file: usize, context: usize) -> Room {
        let a = self.full;
        let full = self
            .layers
            .iter()
            .filter(|&&kind| kind == Kind::FullAttention)
            .count();
        let delta = self.layers.len() - full;
        let context = context.min(self.context);
        let kv = 4 * context * a.kv_heads * a.width;
        let pieces =
            4 * context.div_ceil(32).min(crate::kernels::MAX_PARTS) * a.heads * (a.width + 2);
        let state = delta * self.delta.state_bytes();
        let tail = usize::from(self.mtp) * self.hidden * 4;
        let slot = (full + usize::from(self.mtp)) * (kv + pieces)
            + (1 + usize::from(self.mtp)) * state
            + tail;
        let workspace = 4
            * super::CHUNK
            * (self.workspace_width()
                + self.mixed()
                + self.hidden.max(self.mixed())
                + self.ffn
                + 5 * self.hidden);
        Room {
            weights: file + 4 * context * a.rotary + workspace + (32 << 20),
            slot,
            copy: state + tail,
            most: SLOTS,
        }
    }
}
