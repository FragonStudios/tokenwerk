use super::{Entry, Kind, Source, TensorFile, map};
use crate::models::Recipe;
use crate::models::qwen3::{Config, NAMES_HF};
use serde_json::Value;
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

pub struct Checkpoint {
    dir: PathBuf,
    file: TensorFile,
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Self, String> {
        let index = dir.join("model.safetensors.index.json");
        let index = if index.try_exists().map_err(|e| e.to_string())? {
            #[derive(serde::Deserialize)]
            struct Index {
                weight_map: HashMap<String, String>,
            }
            let data = std::fs::read(&index).map_err(|e| format!("{}: {e}", index.display()))?;
            let parsed: Index = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
            if parsed.weight_map.is_empty() {
                return Err("empty safetensors index".into());
            }
            Some(parsed.weight_map)
        } else {
            None
        };
        let names: BTreeSet<&str> = match &index {
            Some(by_tensor) => by_tensor.values().map(String::as_str).collect(),
            None => BTreeSet::from(["model.safetensors"]),
        };
        let mut maps = Vec::new();
        let mut entries = HashMap::new();
        for name in names {
            if !name.ends_with(".safetensors") || name.contains(['/', '\\', ':']) {
                return Err(format!("invalid shard name {name}"));
            }
            let bytes = map(&dir.join(name))?;
            let shard = maps.len();
            read_header(&bytes, name, shard, index.as_ref(), &mut entries)?;
            maps.push(bytes);
        }
        if let Some(index) = index
            && let Some(key) = index.keys().find(|k| !entries.contains_key(*k))
        {
            return Err(format!("{key}: missing from {}", index[key]));
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            file: TensorFile { maps, entries },
        })
    }
}

fn read_header(
    bytes: &[u8],
    name: &str,
    shard: usize,
    index: Option<&HashMap<String, String>>,
    entries: &mut HashMap<String, Entry>,
) -> Result<(), String> {
    let header = bytes.get(..8).ok_or("safetensors: no header")?;
    let len = u64::from_le_bytes(header.try_into().unwrap()) as usize;
    let base = len
        .checked_add(8)
        .filter(|&b| b <= bytes.len())
        .ok_or("safetensors: header past the end")?;
    let json: Value = serde_json::from_slice(&bytes[8..base]).map_err(|e| e.to_string())?;
    for (key, t) in json.as_object().ok_or("safetensors: header is no object")? {
        if key == "__metadata__" {
            continue;
        }
        if index.is_some_and(|i| i.get(key).map(String::as_str) != Some(name)) {
            return Err(format!("{key}: unexpected tensor in {name}"));
        }
        let packed = json["__metadata__"]["tokenwerk"] == super::mxfp4::FORMAT;
        let tensor = entry(t, shard, base, bytes.len(), packed)
            .map_err(|e| format!("{name}: {key}: {e}"))?;
        entries.insert(key.clone(), tensor);
    }
    Ok(())
}

fn entry(t: &Value, shard: usize, base: usize, end: usize, packed: bool) -> Result<Entry, String> {
    let kind = match t["dtype"].as_str() {
        Some("BF16") => Kind::Bf16,
        Some("F16") => Kind::F16,
        Some("F32") => Kind::F32,
        Some("U8") if packed => Kind::MxFp4,
        other => return Err(format!("{other:?} is not supported")),
    };
    let numbers = |v: &Value| -> Option<Vec<usize>> {
        v.as_array()?
            .iter()
            .map(|x| x.as_u64().map(|n| n as usize))
            .collect()
    };
    let mut shape = numbers(&t["shape"]).ok_or("bad shape")?;
    let at = numbers(&t["data_offsets"])
        .filter(|o| o.len() == 2 && o[0] <= o[1])
        .ok_or("bad offsets")?;
    let size = shape.iter().try_fold(
        if kind == Kind::MxFp4 {
            1
        } else {
            kind.bytes(1)
        },
        |bytes, n| bytes.checked_mul(*n),
    );
    if at[1] > end - base || size != Some(at[1] - at[0]) {
        return Err("size does not match its shape".into());
    }
    if kind == Kind::MxFp4 {
        let [rows, groups, 17] = shape[..] else {
            return Err("expected 17-byte MXFP4 blocks".into());
        };
        if rows == 0 || groups == 0 {
            return Err("empty MXFP4 tensor".into());
        }
        shape = vec![rows, groups.checked_mul(32).ok_or("MXFP4 width overflow")?];
    }
    Ok(Entry {
        shard,
        shape,
        kind,
        bytes: base + at[0]..base + at[1],
    })
}

impl Checkpoint {
    fn config(&self) -> Result<Value, String> {
        let path = self.dir.join("config.json");
        let text = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_slice(&text).map_err(|e| e.to_string())
    }
}

impl Source for Checkpoint {
    fn has_vision(&self) -> bool {
        self.file
            .entries
            .keys()
            .any(|key| key.starts_with("model.visual."))
    }

    fn check_vision(&self) -> Result<(), String> {
        use crate::models::hybrid::vision;
        vision::check_config(&self.config()?)?;
        vision::check(self)
    }

    fn recipe(&self) -> Result<Recipe, String> {
        let json = self.config()?;
        let packed = self
            .file
            .entries
            .values()
            .filter(|e| e.kind == Kind::MxFp4)
            .count();
        if matches!(
            json["model_type"].as_str(),
            Some("qwen3_5" | "qwen3_5_text")
        ) {
            let generation = self.dir.join("generation_config.json");
            let generation = match std::fs::read(&generation) {
                Ok(bytes) => Some(
                    serde_json::from_slice::<Value>(&bytes)
                        .map_err(|e| format!("{}: {e}", generation.display()))?,
                ),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(e) => return Err(format!("{}: {e}", generation.display())),
            };
            let mut cfg = crate::models::hybrid::Config::from_qwen(&json, generation.as_ref())?;
            let has_mtp = self
                .file
                .entries
                .keys()
                .any(|name| name.starts_with("mtp."));
            if has_mtp && !cfg.mtp {
                return Err("MTP weights need a matching text configuration".into());
            }
            cfg.mtp = has_mtp;
            if packed > 0 && super::mxfp4::matrices(self, &cfg, Kind::MxFp4)?.len() != packed {
                return Err("unexpected MXFP4 matrix outside decoder MLPs".into());
            }
            return Ok(Recipe::Hybrid(cfg));
        }
        if packed > 0 {
            return Err("MXFP4 requires a hybrid decoder".into());
        }
        if json["model_type"] != "qwen3" || json["tie_word_embeddings"] != true {
            return Err(format!(
                "unsupported Safetensors architecture {} (expected Qwen3 with tied embeddings)",
                json["model_type"]
            ));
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn weights(name: &str, value: f32) -> Vec<u8> {
        let header =
            json!({ (name): {"dtype":"F32","shape":[1],"data_offsets":[0,4]} }).to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(value.to_le_bytes());
        bytes
    }

    #[test]
    fn tensors_and_the_profile_use_every_shard() {
        let dir = std::env::temp_dir().join(format!("tokenwerk-{}-shards", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let index = dir.join("model.safetensors.index.json");
        let store =
            |names: Value| std::fs::write(&index, json!({"weight_map":names}).to_string()).unwrap();
        std::fs::write(dir.join("a.safetensors"), weights("x", 1.25)).unwrap();
        std::fs::write(dir.join("b.safetensors"), weights("y", 2.5)).unwrap();
        let open = || Checkpoint::open(&dir);
        store(json!({"y":"b.safetensors","x":"a.safetensors"}));
        let found = open().unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen3_5","tie_word_embeddings":false}"#,
        )
        .unwrap();
        assert!(found.recipe().err().unwrap().contains("qwen3_5"));
        assert_eq!(found.vector("x", 1).unwrap(), [1.25]);
        assert_eq!(found.vector("y", 1).unwrap(), [2.5]);
        let sum = found.file.check_sum();
        drop(found);
        store(json!({"x":"a.safetensors","y":"b.safetensors"}));
        assert_eq!(open().unwrap().file.check_sum(), sum);
        std::fs::write(dir.join("b.safetensors"), weights("y", 3.0)).unwrap();
        assert_ne!(open().unwrap().file.check_sum(), sum);
        for bad in [
            json!({}),
            json!({"x":"a.safetensors","missing":"a.safetensors"}),
            json!({"x":"b.safetensors","y":"a.safetensors"}),
            json!({"x":"../a.safetensors"}),
            json!({"x":"missing.safetensors"}),
        ] {
            store(bad);
            assert!(open().is_err());
        }
        std::fs::remove_file(index).unwrap();
        let bytes = weights("z", 5.0);
        std::fs::write(dir.join("model.safetensors"), &bytes).unwrap();
        let single = open().unwrap();
        assert_eq!(single.file.check_sum(), crate::sums::sample(&bytes));
        assert_eq!(single.vector("z", 1).unwrap(), [5.0]);
        drop(single);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn mxfp4_requires_a_format_marker_and_complete_blocks() {
        let item = json!({"shape":[2,3,17],"dtype":"U8","data_offsets":[0,102]});
        assert!(entry(&item, 0, 96, 198, false).is_err());
        let parsed = entry(&item, 0, 96, 198, true).unwrap();
        assert_eq!(parsed.shape, [2, 96]);
        assert_eq!(parsed.kind, Kind::MxFp4);
        for shape in [
            json!([2, 51]),
            json!([2, 17, 3]),
            json!([2, usize::MAX, 17]),
        ] {
            let item = json!({"shape":shape,"dtype":"U8","data_offsets":[0,102]});
            assert!(entry(&item, 0, 96, 198, true).is_err());
        }
    }

    #[test]
    fn invalid_shard_offsets_and_dimensions_are_rejected() {
        for (shape, end) in [(1, usize::MAX), (usize::MAX, 4), (1, 3)] {
            let item = json!({"shape":[shape],"dtype":"F32","data_offsets":[0,end]});
            assert!(entry(&item, 0, 96, 100, false).is_err());
        }
    }
}
