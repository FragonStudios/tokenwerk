use crate::kernels::{HEAD, MAX_COLS, WARPS};

pub struct Names {
    pub embed: &'static str,
    pub norm: &'static str,
    pub layer: &'static str,
    pub input_norm: &'static str,
    pub query: &'static str,
    pub key: &'static str,
    pub value: &'static str,
    pub query_norm: &'static str,
    pub key_norm: &'static str,
    pub output: &'static str,
    pub ffn_norm: &'static str,
    pub gate: &'static str,
    pub up: &'static str,
    pub down: &'static str,
}

pub const NAMES_HF: Names = Names {
    embed: "model.embed_tokens.weight",
    norm: "model.norm.weight",
    layer: "model.layers",
    input_norm: "input_layernorm",
    query: "self_attn.q_proj",
    key: "self_attn.k_proj",
    value: "self_attn.v_proj",
    query_norm: "self_attn.q_norm",
    key_norm: "self_attn.k_norm",
    output: "self_attn.o_proj",
    ffn_norm: "post_attention_layernorm",
    gate: "mlp.gate_proj",
    up: "mlp.up_proj",
    down: "mlp.down_proj",
};

pub const NAMES_GGUF: Names = Names {
    embed: "token_embd.weight",
    norm: "output_norm.weight",
    layer: "blk",
    input_norm: "attn_norm",
    query: "attn_q",
    key: "attn_k",
    value: "attn_v",
    query_norm: "attn_q_norm",
    key_norm: "attn_k_norm",
    output: "attn_output",
    ffn_norm: "ffn_norm",
    gate: "ffn_gate",
    up: "ffn_up",
    down: "ffn_down",
};

pub struct Config {
    pub names: &'static Names,
    pub hidden: usize,
    pub ffn: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head: usize,
    pub vocab: usize,
    pub eps: f32,
    pub theta: f64,
    pub eos: u32,
}

impl Config {
    pub fn checked(self) -> Result<Self, String> {
        let widths = [self.hidden, self.ffn, self.heads * self.head];
        if self.head != HEAD as usize
            || widths.iter().any(|&w| w % 1024 != 0 || w > MAX_COLS)
            || self.heads % self.kv_heads != 0
            || self.vocab % WARPS as usize != 0
        {
            return Err("a width the kernels do not take".into());
        }
        Ok(self)
    }
}
