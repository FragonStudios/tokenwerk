use super::tokenizer::BytePairs;
use super::{Entry, Kind, Source, TensorFile, map};
use crate::models::Recipe;
use crate::models::qwen3::{Config, NAMES_GGUF};
use std::collections::HashMap;
use std::path::Path;
use tokenizers::Tokenizer;

const QWEN2_WORDS: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

enum Value {
    Number(f64),
    Text(String),
    Numbers(Vec<f64>),
    Texts(Vec<String>),
}

pub struct Gguf {
    keys: HashMap<String, Value>,
    file: TensorFile,
}

struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let part = self
            .data
            .get(self.at..self.at + N)
            .ok_or("gguf: header past the end")?;
        self.at += N;
        Ok(part.try_into().unwrap())
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> Result<usize, String> {
        Ok(u64::from_le_bytes(self.bytes()?) as usize)
    }

    fn text(&mut self) -> Result<String, String> {
        let len = self.u64()?;
        let end = self.at.checked_add(len).ok_or("gguf: text past the end")?;
        let part = self
            .data
            .get(self.at..end)
            .ok_or("gguf: text past the end")?;
        self.at = end;
        Ok(String::from_utf8_lossy(part).into_owned())
    }

    fn number(&mut self, kind: u32) -> Result<f64, String> {
        Ok(match kind {
            0 | 7 => self.bytes::<1>()?[0] as f64,
            1 => self.bytes::<1>()?[0] as i8 as f64,
            2 => u16::from_le_bytes(self.bytes()?) as f64,
            3 => i16::from_le_bytes(self.bytes()?) as f64,
            4 => u32::from_le_bytes(self.bytes()?) as f64,
            5 => i32::from_le_bytes(self.bytes()?) as f64,
            6 => f32::from_le_bytes(self.bytes()?) as f64,
            10 => u64::from_le_bytes(self.bytes()?) as f64,
            11 => i64::from_le_bytes(self.bytes()?) as f64,
            12 => f64::from_le_bytes(self.bytes()?),
            _ => return Err(format!("gguf: value type {kind}")),
        })
    }

    fn value(&mut self) -> Result<Value, String> {
        match self.u32()? {
            8 => Ok(Value::Text(self.text()?)),
            9 => {
                let kind = self.u32()?;
                let len = self.u64()?;
                if kind == 8 {
                    Ok(Value::Texts(
                        (0..len).map(|_| self.text()).collect::<Result<_, _>>()?,
                    ))
                } else {
                    Ok(Value::Numbers(
                        (0..len)
                            .map(|_| self.number(kind))
                            .collect::<Result<_, _>>()?,
                    ))
                }
            }
            kind => Ok(Value::Number(self.number(kind)?)),
        }
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self, String> {
        let map = map(path)?;
        let mut r = Reader { data: &map, at: 0 };
        if &r.bytes::<4>()? != b"GGUF" || r.u32()? != 3 {
            return Err("not a GGUF file of version 3".into());
        }
        let (tensor_count, key_count) = (r.u64()?, r.u64()?);
        let mut keys = HashMap::new();
        for _ in 0..key_count {
            keys.insert(r.text()?, r.value()?);
        }
        let mut found = Vec::new();
        for _ in 0..tensor_count {
            let name = r.text()?;
            let dims = r.u32()?;
            let mut shape = (0..dims).map(|_| r.u64()).collect::<Result<Vec<_>, _>>()?;
            shape.reverse();
            found.push((name, shape, r.u32()?, r.u64()?));
        }
        let align = match keys.get("general.alignment") {
            Some(Value::Number(n)) => *n as usize,
            _ => 32,
        };
        let base = r.at.next_multiple_of(align);
        let mut tensors = HashMap::new();
        for (name, shape, kind, offset) in found {
            let kind = match kind {
                0 => Kind::F32,
                1 => Kind::F16,
                8 => Kind::Q8_0,
                30 => Kind::Bf16,
                _ => return Err(format!("{name}: GGUF type {kind} is not supported yet")),
            };
            let start = base + offset;
            let bytes = start..start + kind.bytes(shape.iter().product());
            if bytes.end > map.len() {
                return Err(format!("{name}: past the end of the file"));
            }
            tensors.insert(name, Entry { shape, kind, bytes });
        }
        Ok(Self {
            keys,
            file: TensorFile {
                map,
                entries: tensors,
            },
        })
    }

    fn number(&self, key: &str) -> Result<f64, String> {
        match self.keys.get(key) {
            Some(Value::Number(n)) => Ok(*n),
            _ => Err(format!("gguf: no number {key}")),
        }
    }

    fn text(&self, key: &str) -> Result<&str, String> {
        match self.keys.get(key) {
            Some(Value::Text(t)) => Ok(t),
            _ => Err(format!("gguf: no text {key}")),
        }
    }

    fn texts(&self, key: &str) -> Result<&[String], String> {
        match self.keys.get(key) {
            Some(Value::Texts(t)) => Ok(t),
            _ => Err(format!("gguf: no list {key}")),
        }
    }
}

impl Source for Gguf {
    fn recipe(&self) -> Result<Recipe, String> {
        let architecture = self.text("general.architecture")?;
        if architecture != "qwen3" || self.file.entries.contains_key("output.weight") {
            return Err(format!("{architecture}: only qwen3 with tied embeddings"));
        }
        let number = |key: &str| self.number(&format!("qwen3.{key}"));
        let count = |key: &str| number(key).map(|v| v as usize);
        let config = Config {
            names: &NAMES_GGUF,
            hidden: count("embedding_length")?,
            ffn: count("feed_forward_length")?,
            layers: count("block_count")?,
            heads: count("attention.head_count")?,
            kv_heads: count("attention.head_count_kv")?,
            head: count("attention.key_length")?,
            vocab: self.texts("tokenizer.ggml.tokens")?.len(),
            eps: number("attention.layer_norm_rms_epsilon")? as f32,
            theta: number("rope.freq_base")?,
            eos: self.number("tokenizer.ggml.eos_token_id")? as u32,
        };
        Ok(Recipe::Qwen3(config.checked()?))
    }

    fn tokenizer(&self) -> Result<Tokenizer, String> {
        let (model, words) = (
            self.text("tokenizer.ggml.model")?,
            self.text("tokenizer.ggml.pre")?,
        );
        if model != "gpt2" || words != "qwen2" {
            return Err(format!("tokenizer {model}/{words} is not supported yet"));
        }
        let tokens = self.texts("tokenizer.ggml.tokens")?;
        let kinds = match self.keys.get("tokenizer.ggml.token_type") {
            Some(Value::Numbers(kinds)) => kinds.as_slice(),
            _ => &[],
        };
        BytePairs {
            tokens,
            kinds,
            merges: self.texts("tokenizer.ggml.merges")?,
            words: QWEN2_WORDS,
            normalize: true,
        }
        .build()
    }

    fn file(&self) -> &TensorFile {
        &self.file
    }
}
