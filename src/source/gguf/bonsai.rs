use super::{Gguf, Kind, Signs, Source, Value};
use crate::models::hybrid::Config;
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;

const BLOCK: usize = 1024;

impl Gguf {
    fn count(&self, key: &str) -> Result<usize, String> {
        let n = self.number(key)?;
        if n.fract() != 0. || !(0.0..=u32::MAX as f64).contains(&n) {
            return Err(format!("gguf: invalid count {key}"));
        }
        Ok(n as usize)
    }

    fn layers(&self) -> Result<(Vec<&'static str>, usize), String> {
        let total = self.count("qwen35.block_count")?;
        let mtp = if self.keys.contains_key("qwen35.nextn_predict_layers") {
            self.count("qwen35.nextn_predict_layers")?
        } else {
            0
        };
        let interval = self.count("qwen35.full_attention_interval")?;
        if mtp > 1 || total <= mtp || total - mtp > 512 || interval == 0 {
            return Err("gguf: invalid qwen35 layer counts".into());
        }
        let layers = (1..=total - mtp)
            .map(|i| {
                if i % interval == 0 {
                    "full_attention"
                } else {
                    "linear_attention"
                }
            })
            .collect();
        Ok((layers, mtp))
    }

    pub(super) fn hybrid_config(&self) -> Result<Config, String> {
        let (layers, mtp) = self.layers()?;
        let tokens = self.texts("tokenizer.ggml.tokens")?;
        let eos = self.count("tokenizer.ggml.eos_token_id")?;
        let mut stops = vec![eos];
        for marker in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = tokens.iter().position(|s| s == marker)
                && !stops.contains(&id)
            {
                stops.push(id);
            }
        }
        let n = |name: &str| self.count(&format!("qwen35.{name}"));
        let head = n("attention.key_length")?;
        let rotary = n("rope.dimension_count")?;
        let rank = n("ssm.time_step_rank")?;
        let inner = n("ssm.inner_size")?;
        if head == 0
            || head != n("attention.value_length")?
            || rank == 0
            || !inner.is_multiple_of(rank)
        {
            return Err("gguf: incompatible qwen35 head dimensions".into());
        }
        let cfg = json!({"model_type":"qwen3_5", "text_config":{
            "hidden_size":n("embedding_length")?, "intermediate_size":n("feed_forward_length")?,
            "num_hidden_layers":layers.len(), "layer_types":layers, "mtp_num_hidden_layers":mtp,
            "num_attention_heads":n("attention.head_count")?, "num_key_value_heads":n("attention.head_count_kv")?,
            "head_dim":head, "max_position_embeddings":n("context_length")?,
            "linear_num_key_heads":n("ssm.group_count")?, "linear_key_head_dim":n("ssm.state_size")?,
            "linear_num_value_heads":rank, "linear_value_head_dim":inner / rank,
            "linear_conv_kernel_dim":n("ssm.conv_kernel")?, "hidden_act":"silu",
            "vocab_size":tokens.len(), "eos_token_id":eos,
            "rms_norm_eps":self.number("qwen35.attention.layer_norm_rms_epsilon")?,
            "rope_parameters":{"rope_theta":self.number("qwen35.rope.freq_base")?,
                "partial_rotary_factor":rotary as f64 / head as f64, "rope_type":"default"}
        }});
        Config::from_qwen(&cfg, Some(&json!({"eos_token_id":stops})))
    }

    fn numbers(&self, name: &str) -> Result<&[f64], String> {
        match self.keys.get(name) {
            Some(Value::Numbers(values)) => Ok(values),
            _ => Err(format!("gguf: no numeric list {name}")),
        }
    }

    fn signs_by_width(&self) -> Result<HashMap<usize, Arc<[i8]>>, String> {
        let mut table = HashMap::new();
        let mut values = self.numbers("prism.hadamard.sign_values")?;
        for &n in self.numbers("prism.hadamard.sign_widths")? {
            let width = n as usize;
            if width == 0
                || width as f64 != n
                || !width.is_multiple_of(BLOCK)
                || width > values.len()
            {
                return Err(format!("gguf: invalid Hadamard sign width {n}"));
            }
            let (signs, rest) = values.split_at(width);
            if !signs.iter().all(|s| s.abs() == 1.) {
                return Err("gguf: Hadamard signs must be -1 or 1".into());
            }
            if table
                .insert(width, signs.iter().map(|&s| s as i8).collect())
                .is_some()
            {
                return Err(format!("gguf: duplicate Hadamard width {width}"));
            }
            values = rest;
        }
        if !values.is_empty() || table.is_empty() {
            return Err("gguf: inconsistent Hadamard sign table".into());
        }
        Ok(table)
    }

    fn check_hadamard(&self) -> Result<(), String> {
        if self.count("prism.hadamard.version")? != 1
            || self.count("prism.hadamard.block_size")? != BLOCK
            || self.text("prism.hadamard.transform")? != "normalized-sylvester-walsh-hadamard"
            || self.text("prism.hadamard.axis")? != "input-last-dimension"
            || self.text("prism.hadamard.sign_mode")? != "explicit"
            || self.keys.contains_key("prism.hadamard.tied_output")
                && self.count("prism.hadamard.tied_output")? != 0
            || self.keys.contains_key("prism.hadamard.gdn_v_grouped")
                && self.count("prism.hadamard.gdn_v_grouped")? > 1
        {
            return Err("gguf: unsupported Prism Hadamard parameters".into());
        }
        Ok(())
    }

    fn transforms(&self) -> Result<Signs, String> {
        let mut transforms = Signs::new();
        let packed = self
            .file
            .entries
            .values()
            .filter(|v| v.kind == Kind::Ptq1_0)
            .count();
        if packed == 0 && !self.keys.keys().any(|k| k.starts_with("prism.hadamard.")) {
            return Ok(transforms);
        }
        self.check_hadamard()?;
        let table = self.signs_by_width()?;
        let weights = self.texts("prism.hadamard.weight_names")?;
        let inverse = self.texts("prism.hadamard.inverse_weight_names")?;
        if inverse != ["token_embd.weight"] || weights.is_empty() {
            return Err("gguf: expected one inverse transform for token_embd.weight".into());
        }
        for key in weights.iter().chain(inverse) {
            let tensor = self
                .file
                .entries
                .get(key)
                .ok_or_else(|| format!("gguf: missing Hadamard weight {key}"))?;
            if tensor.shape.len() != 2 || tensor.kind != Kind::Ptq1_0 {
                return Err(format!("{key}: expected a PTQ1_0 matrix"));
            }
            let signs = table
                .get(&tensor.shape[1])
                .ok_or_else(|| format!("{key}: no matching sign width"))?;
            if transforms.insert(key.clone(), Arc::clone(signs)).is_some() {
                return Err(format!("gguf: duplicate Hadamard weight {key}"));
            }
        }
        if transforms.len() != packed {
            return Err("gguf: missing Hadamard transform for PTQ1_0 weight".into());
        }
        Ok(transforms)
    }

    pub(super) fn prepare(&mut self) -> Result<(), String> {
        let cfg = self.hybrid_config()?;
        if cfg.delta.value_heads != cfg.delta.key_heads && !self.grouped_values() {
            return Err(
                "gguf: unequal GDN head counts require prism.hadamard.gdn_v_grouped".into(),
            );
        }
        let mut transforms = self.transforms()?;
        for (key, mut entry) in std::mem::take(&mut self.file.entries) {
            let name = mapped(&key, &cfg)?;
            if key.ends_with(".ssm_conv1d.weight") {
                if entry.shape != [cfg.delta.channels(), cfg.delta.taps] {
                    return Err(format!(
                        "{key}: invalid convolution shape {:?}",
                        entry.shape
                    ));
                }
                entry.shape.insert(1, 1);
            }
            if let Some(signs) = transforms.remove(&key) {
                self.signs.insert(name.clone(), signs);
            }
            if self.file.entries.insert(name.clone(), entry).is_some() {
                return Err(format!("gguf: duplicate tensor {name}"));
            }
        }
        Ok(())
    }
}

pub(super) fn mapped(name: &str, cfg: &Config) -> Result<String, String> {
    match name {
        "token_embd.weight" => return Ok(format!("{}.embed_tokens.weight", cfg.prefix)),
        "output.weight" => return Ok("lm_head.weight".into()),
        "output_norm.weight" => return Ok(format!("{}.norm.weight", cfg.prefix)),
        _ => {}
    }
    let (layer, key) = name
        .strip_prefix("blk.")
        .and_then(|s| s.split_once('.'))
        .ok_or_else(|| format!("gguf: unknown qwen35 tensor {name}"))?;
    let i = layer
        .parse::<usize>()
        .map_err(|_| format!("gguf: invalid block {name}"))?;
    let base = if i < cfg.layers.len() {
        format!("{}.layers.{i}", cfg.prefix)
    } else if cfg.mtp && i == cfg.layers.len() {
        match key {
            "nextn.eh_proj.weight" => return Ok("mtp.fc.weight".into()),
            "nextn.enorm.weight" => return Ok("mtp.pre_fc_norm_embedding.weight".into()),
            "nextn.hnorm.weight" => return Ok("mtp.pre_fc_norm_hidden.weight".into()),
            "nextn.shared_head_norm.weight" => return Ok("mtp.norm.weight".into()),
            _ => "mtp.layers.0".into(),
        }
    } else {
        return Err(format!("gguf: unexpected block {name}"));
    };
    let part = match key {
        "attn_norm.weight" => "input_layernorm.weight",
        "post_attention_norm.weight" => "post_attention_layernorm.weight",
        "ffn_gate.weight" => "mlp.gate_proj.weight",
        "ffn_up.weight" => "mlp.up_proj.weight",
        "ffn_down.weight" => "mlp.down_proj.weight",
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "attn_q_norm.weight" => "self_attn.q_norm.weight",
        "attn_k_norm.weight" => "self_attn.k_norm.weight",
        "attn_qkv.weight" => "linear_attn.in_proj_qkv.weight",
        "attn_gate.weight" => "linear_attn.in_proj_z.weight",
        "ssm_alpha.weight" => "linear_attn.in_proj_a.weight",
        "ssm_beta.weight" => "linear_attn.in_proj_b.weight",
        "ssm_a" => "linear_attn.A_log",
        "ssm_dt.bias" => "linear_attn.dt_bias",
        "ssm_norm.weight" => "linear_attn.norm.weight",
        "ssm_conv1d.weight" => "linear_attn.conv1d.weight",
        "ssm_out.weight" => "linear_attn.out_proj.weight",
        _ => return Err(format!("gguf: unknown qwen35 tensor {name}")),
    };
    Ok(format!("{base}.{part}"))
}
