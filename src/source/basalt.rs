use super::tokenizer::BytePairs;
use super::{Entry, Kind, PackedExperts, Source, TensorFile, map};
use crate::models::{Recipe, mistral5};
use serde_json::Value;
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use tokenizers::Tokenizer;

const MAGIC: &[u8] = b"BASALTMF";
const HEADER: usize = 64;
const SECTION: usize = 128;

pub struct Pack {
    path: std::path::PathBuf,
    keys: Value,
    sections: HashMap<String, Range<usize>>,
    file: TensorFile,
}

fn u64_at(data: &[u8], at: usize) -> usize {
    u64::from_le_bytes(data[at..at + 8].try_into().unwrap()) as usize
}

impl Pack {
    pub fn open(path: &Path) -> Result<Self, String> {
        let map = map(path)?;
        if map.len() < HEADER || &map[..8] != MAGIC || !matches!(map[8], 2 | 3) {
            return Err("not a .basalt file of version 2 or 3".into());
        }
        if map[25] != 0 {
            return Err("a .basalt pack in several files is not supported".into());
        }
        let count = u32::from_le_bytes(map[12..16].try_into().unwrap()) as usize;
        let table = map
            .get(HEADER..HEADER + count * SECTION)
            .ok_or("basalt: header past the end")?;
        let mut sections = HashMap::new();
        for entry in table.chunks_exact(SECTION) {
            let name = String::from_utf8_lossy(&entry[..64])
                .trim_end_matches('\0')
                .to_string();
            let start = u64_at(entry, 64);
            let end = start
                .checked_add(u64_at(entry, 72))
                .filter(|&end| end <= map.len());
            sections.insert(name, start..end.ok_or("basalt: section past the end")?);
        }
        let section = |name: &str| {
            sections
                .get(name)
                .cloned()
                .ok_or(format!("basalt: no section {name}"))
        };
        let mut meta: Value =
            serde_json::from_slice(&map[section("meta")?]).map_err(|e| e.to_string())?;
        let dense = section("gguf")?;
        let mut entries = HashMap::new();
        for (name, t) in meta["tensors"].as_object().ok_or("basalt: no tensors")? {
            if let Some(entry) = entry(t, &dense)? {
                entries.insert(name.clone(), entry);
            }
        }
        let keys = meta["gguf_kv"].take();
        Ok(Self {
            path: path.into(),
            keys,
            sections,
            file: TensorFile {
                maps: vec![map],
                entries,
            },
        })
    }

    fn text(&self, key: &str) -> Result<&str, String> {
        self.keys[key]
            .as_str()
            .ok_or_else(|| format!("basalt: no text {key}"))
    }

    fn texts(&self, key: &str) -> Result<Vec<String>, String> {
        let list = self.keys[key]
            .as_array()
            .ok_or_else(|| format!("basalt: no list {key}"))?;
        Ok(list
            .iter()
            .filter_map(|v| v.as_str().map(String::from))
            .collect())
    }
}

fn entry(t: &Value, section: &Range<usize>) -> Result<Option<Entry>, String> {
    let kind = match t["type"].as_str() {
        Some("F32") => Kind::F32,
        Some("BF16") => Kind::Bf16,
        Some("MXFP8") => Kind::MxFp8,
        _ => return Ok(None),
    };
    let shape = t["shape"].as_array().ok_or("basalt: bad shape")?;
    let shape: Vec<usize> = shape
        .iter()
        .rev()
        .filter_map(|v| v.as_u64().map(|n| n as usize))
        .collect();
    let offset = t["offset"].as_u64().ok_or("basalt: bad offset")? as usize;
    let start = section.start + offset;
    let bytes = start..start + kind.bytes(shape.iter().product());
    if t["bytes"].as_u64() != Some(bytes.len() as u64) || bytes.end > section.end {
        return Err("basalt: a tensor does not match its shape".into());
    }
    Ok(Some(Entry {
        shard: 0,
        shape,
        kind,
        bytes,
    }))
}

impl Source for Pack {
    fn has_vision(&self) -> bool {
        self.file.entries.contains_key("v.patch_embd")
    }
    fn check_vision(&self) -> Result<(), String> {
        for (field, expected) in [
            ("block_count", 30),
            ("embedding_length", 2048),
            ("feed_forward_length", 6144),
            ("head_count", 16),
            ("patch_size", 14),
            ("spatial_merge_size", 2),
            ("image_size", 1540),
            ("rope.freq_base", 10000),
        ] {
            let key = format!("mistral5.vision.{field}");
            if self.keys[&key].as_f64() != Some(expected as f64) {
                return Err(format!("unsupported {key}"));
            }
        }
        Ok(())
    }

    fn recipe(&self) -> Result<Recipe, String> {
        let architecture = self.text("general.architecture")?;
        if architecture != "mistral5" {
            return Err(format!("{architecture} in a .basalt file is not supported"));
        }
        let number = |key: &str| {
            self.keys[key]
                .as_f64()
                .ok_or_else(|| format!("basalt: no number {key}"))
        };
        let pattern = self.text("mistral5.layer_pattern")?;
        Ok(Recipe::Mistral5(mistral5::Config::read(number, pattern)?))
    }

    fn tokenizer(&self) -> Result<Tokenizer, String> {
        let kinds = self.keys["tokenizer.ggml.token_type"]
            .as_array()
            .ok_or("basalt: no token types")?;
        BytePairs {
            tokens: &self.texts("tokenizer.ggml.tokens")?,
            kinds: &kinds.iter().filter_map(Value::as_f64).collect::<Vec<_>>(),
            merges: &self.texts("tokenizer.ggml.merges")?,
            words: self.text("mistral5.tokenizer.pattern")?,
            normalize: false,
            user_defined: None,
        }
        .build()
    }

    fn file(&self) -> &TensorFile {
        &self.file
    }

    fn experts(&self, layer_bytes: usize) -> Result<PackedExperts, String> {
        let section = |name: &str| {
            self.sections
                .get(name)
                .ok_or(format!("basalt: no section {name}"))
        };
        let all = section("experts")?;
        let layout =
            String::from_utf8_lossy(&self.file.maps[0][section("experts.layout")?.clone()])
                .into_owned();
        let mut starts = Vec::new();
        for line in layout
            .lines()
            .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        {
            let numbers: Vec<usize> = line
                .split_whitespace()
                .filter_map(|v| v.parse().ok())
                .collect();
            let [layer, 39, 39, offset, _] = numbers[..] else {
                return Err(format!("basalt: experts are not MXFP4: {line}"));
            };
            if layer != starts.len() || all.start + offset + layer_bytes > all.end {
                return Err(format!("basalt: expert layer {layer} does not fit"));
            }
            starts.push((all.start + offset) as u64);
        }
        let file = std::fs::File::open(&self.path).map_err(|e| e.to_string())?;
        Ok(PackedExperts { file, starts })
    }
}
