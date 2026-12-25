use super::{Entry, Kind, Source, TensorFile, map};
use crate::models::Recipe;
use crate::models::qwen3::{Config, NAMES_HF};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

pub struct Checkpoint {
    dir: PathBuf,
    file: TensorFile,
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Self, String> {
        let map = map(&dir.join("model.safetensors"))?;
        let head = map.get(..8).ok_or("safetensors: no header")?;
        let len = u64::from_le_bytes(head.try_into().unwrap()) as usize;
        let base = len
            .checked_add(8)
            .filter(|&b| b <= map.len())
            .ok_or("safetensors: header past the end")?;
        let json: Value = serde_json::from_slice(&map[8..base]).map_err(|e| e.to_string())?;
        let mut tensors = HashMap::new();
        for (name, t) in json.as_object().ok_or("safetensors: header is no object")? {
            if name != "__metadata__" {
                tensors.insert(
                    name.clone(),
                    entry(t, base, map.len()).map_err(|e| format!("{name}: {e}"))?,
                );
            }
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            file: TensorFile {
                map,
                entries: tensors,
            },
        })
    }
}

fn entry(t: &Value, base: usize, end: usize) -> Result<Entry, String> {
    let kind = match t["dtype"].as_str() {
        Some("BF16") => Kind::Bf16,
        Some("F16") => Kind::F16,
        Some("F32") => Kind::F32,
        other => return Err(format!("{other:?} is not supported")),
    };
    let numbers = |v: &Value| -> Option<Vec<usize>> {
        v.as_array()?
            .iter()
            .map(|x| x.as_u64().map(|n| n as usize))
            .collect()
    };
    let shape = numbers(&t["shape"]).ok_or("bad shape")?;
    let at = numbers(&t["data_offsets"])
        .filter(|o| o.len() == 2 && o[0] <= o[1])
        .ok_or("bad offsets")?;
    let bytes = base + at[0]..base + at[1];
    if bytes.len() != kind.bytes(shape.iter().product()) || bytes.end > end {
        return Err("size does not match its shape".into());
    }
    Ok(Entry { shape, kind, bytes })
}

impl Source for Checkpoint {
    fn recipe(&self) -> Result<Recipe, String> {
        let path = self.dir.join("config.json");
        let text = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let json: Value = serde_json::from_slice(&text).map_err(|e| e.to_string())?;
        if json["model_type"] != "qwen3" || json["tie_word_embeddings"] != true {
            return Err("only Qwen3 with tied embeddings".into());
        }
        let number = |key: &str| {
            json[key]
                .as_f64()
                .ok_or_else(|| format!("config.json: {key}"))
        };
        let count = |key: &str| number(key).map(|v| v as usize);
        let config = Config {
            names: &NAMES_HF,
            hidden: count("hidden_size")?,
            ffn: count("intermediate_size")?,
            layers: count("num_hidden_layers")?,
            heads: count("num_attention_heads")?,
            kv_heads: count("num_key_value_heads")?,
            head: count("head_dim")?,
            vocab: count("vocab_size")?,
            eps: number("rms_norm_eps")? as f32,
            theta: number("rope_theta")?,
            eos: count("eos_token_id")? as u32,
        };
        Ok(Recipe::Qwen3(config.checked()?))
    }

    fn tokenizer(&self) -> Result<Tokenizer, String> {
        Tokenizer::from_file(self.dir.join("tokenizer.json")).map_err(|e| e.to_string())
    }

    fn file(&self) -> &TensorFile {
        &self.file
    }
}
