mod bonsai;
mod companions;
#[cfg(test)]
mod tests;

use super::{Entry, Kind, Source, TensorFile, map};
use crate::models::Recipe;
use crate::models::qwen3::{Config, NAMES_GGUF};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use tokenizers::Tokenizer;

type Signs = HashMap<String, Arc<[i8]>>;

enum Value {
    Number(f64),
    Text(String),
    Numbers(Vec<f64>),
    Texts(Vec<String>),
}

pub struct Gguf {
    keys: HashMap<String, Value>,
    file: TensorFile,
    signs: Signs,
    vision_error: Option<String>,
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
        let mut gguf = Self::read(path)?;
        if gguf.text("general.architecture")? == "qwen35" {
            gguf.prepare()?;
            gguf.vision_error = companions::attach(&mut gguf, path).err();
        }
        Ok(gguf)
    }

    fn read(path: &Path) -> Result<Self, String> {
        let map = map(path)?;
        let mut r = Reader { data: &map, at: 0 };
        if &r.bytes::<4>()? != b"GGUF" || r.u32()? != 3 {
            return Err("not a GGUF file of version 3".into());
        }
        let (tensor_count, key_count) = (r.u64()?, r.u64()?);
        let mut keys = HashMap::new();
        for _ in 0..key_count {
            let key = r.text()?;
            if keys.insert(key, r.value()?).is_some() {
                return Err("gguf: duplicate metadata key".into());
            }
        }
        let mut found = Vec::new();
        for _ in 0..tensor_count {
            let name = r.text()?;
            let dims = r.u32()?;
            if !(1..=4).contains(&dims) {
                return Err(format!("{name}: invalid GGUF rank {dims}"));
            }
            let mut shape = (0..dims).map(|_| r.u64()).collect::<Result<Vec<_>, _>>()?;
            shape.reverse();
            found.push((name, shape, r.u32()?, r.u64()?));
        }
        let base = aligned(r.at, keys.get("general.alignment"))?;
        let mut tensors = HashMap::new();
        for (name, shape, kind, offset) in found {
            let entry =
                tensor(shape, kind, offset, base, map.len()).map_err(|e| format!("{name}: {e}"))?;
            if tensors.insert(name, entry).is_some() {
                return Err("gguf: duplicate tensor name".into());
            }
        }
        Ok(Self {
            keys,
            signs: HashMap::new(),
            vision_error: None,
            file: TensorFile {
                maps: vec![map],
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
        if architecture == "qwen35" {
            return self.hybrid_config().map(Recipe::Hybrid);
        }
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
        companions::tokenizer(self)
    }

    fn has_vision(&self) -> bool {
        companions::has_vision(self)
    }

    fn check_vision(&self) -> Result<(), String> {
        if let Some(error) = &self.vision_error {
            return Err(error.clone());
        }
        crate::models::hybrid::vision::check(self)
    }

    fn expansion(&self, images: bool) -> usize {
        self.file()
            .entries
            .values()
            .map(|e| {
                let count = e.shape.iter().product::<usize>();
                match e.kind {
                    Kind::Ptq1_0 => count / 128 * 6,
                    Kind::Q4_0 => count / 32 * 46,
                    _ if images && e.shard != 0 => count * 2,
                    _ => 0,
                }
            })
            .sum()
    }

    fn hadamard(&self, name: &str) -> Result<Option<&[i8]>, String> {
        Ok(self.signs.get(name).map(AsRef::as_ref))
    }

    fn native_norms(&self) -> bool {
        self.text("general.architecture") == Ok("qwen35")
    }

    fn grouped_values(&self) -> bool {
        self.number("prism.hadamard.gdn_v_grouped") == Ok(1.0)
    }

    fn file(&self) -> &TensorFile {
        &self.file
    }
}

fn aligned(at: usize, value: Option<&Value>) -> Result<usize, String> {
    let align = match value {
        Some(Value::Number(n)) if n.fract() == 0. && (*n as usize).is_power_of_two() => *n as usize,
        None => 32,
        _ => return Err("invalid GGUF alignment".into()),
    };
    at.checked_next_multiple_of(align)
        .ok_or_else(|| "GGUF alignment overflow".into())
}

fn tensor(
    shape: Vec<usize>,
    code: u32,
    offset: usize,
    base: usize,
    end: usize,
) -> Result<Entry, String> {
    let (kind, block) = match code {
        0 => (Kind::F32, 1),
        1 => (Kind::F16, 1),
        2 => (Kind::Q4_0, 32),
        8 => (Kind::Q8_0, 32),
        30 => (Kind::Bf16, 1),
        143 => (Kind::Ptq1_0, 128),
        _ => return Err(format!("GGUF type {code} is not supported yet")),
    };
    if shape.contains(&0) || shape.last().is_none_or(|n| !n.is_multiple_of(block)) {
        return Err(format!("invalid GGUF shape {shape:?} for {kind:?}"));
    }
    let count = shape
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .ok_or("GGUF shape overflow")?;
    let start = base.checked_add(offset).ok_or("GGUF offset overflow")?;
    let stop = (count / block)
        .checked_mul(kind.bytes(block))
        .and_then(|len| start.checked_add(len))
        .filter(|&stop| stop <= end)
        .ok_or("past the end of the file")?;
    Ok(Entry {
        shard: 0,
        shape,
        kind,
        bytes: start..stop,
    })
}
