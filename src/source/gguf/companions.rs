use super::{Entry, Gguf, Kind, Value};
use crate::source::tokenizer::BytePairs;
use memmap2::{Mmap, MmapMut};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

const QWEN2_WORDS: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN35_WORDS: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub(super) fn tokenizer(model: &Gguf) -> Result<Tokenizer, String> {
    let (words, normalize) = match (
        model.text("tokenizer.ggml.model")?,
        model.text("tokenizer.ggml.pre")?,
    ) {
        ("gpt2", "qwen2") => (QWEN2_WORDS, true),
        ("gpt2", "qwen35") => (QWEN35_WORDS, false),
        (kind, pre) => return Err(format!("tokenizer {kind}/{pre} is not supported yet")),
    };
    let tokens = model.texts("tokenizer.ggml.tokens")?;
    let kinds = match model.keys.get("tokenizer.ggml.token_type") {
        Some(Value::Numbers(kinds)) if kinds.len() == tokens.len() => kinds.as_slice(),
        None => &[],
        _ => return Err("gguf: token types do not match the vocabulary".into()),
    };
    BytePairs {
        tokens,
        kinds,
        merges: model.texts("tokenizer.ggml.merges")?,
        words,
        normalize,
        user_defined: Some(4.0),
    }
    .build()
}

pub(super) fn has_vision(model: &Gguf) -> bool {
    model.vision_error.is_some()
        || model
            .file
            .entries
            .contains_key("model.visual.patch_embed.proj.weight")
}

fn projector(path: &Path) -> Option<PathBuf> {
    let stem = path.file_stem()?.to_str()?;
    let base = stem
        .strip_suffix("-mtp")
        .unwrap_or(stem)
        .strip_suffix("-PTQ1_0")?;
    Some(path.with_file_name(format!("{base}-mmproj-Q8_0.gguf")))
}

fn interleave(first: &[u8], second: &[u8], plane: usize) -> Result<Mmap, String> {
    if first.len() != second.len() || plane == 0 || !first.len().is_multiple_of(plane) {
        return Err("incompatible temporal patch shapes".into());
    }
    let mut combined = MmapMut::map_anon(first.len().checked_mul(2).ok_or("patch size overflow")?)
        .map_err(|e| e.to_string())?;
    for ((a, b), out) in first
        .chunks_exact(plane)
        .zip(second.chunks_exact(plane))
        .zip(combined.chunks_exact_mut(2 * plane))
    {
        out[..plane].copy_from_slice(a);
        out[plane..].copy_from_slice(b);
    }
    combined.make_read_only().map_err(|e| e.to_string())
}

fn patch(image: &Gguf) -> Result<(Mmap, Kind), String> {
    let first = image.file.tensor("v.patch_embd.weight")?;
    let second = image.file.tensor("v.patch_embd.weight.1")?;
    if !matches!(first.kind, Kind::F32 | Kind::F16 | Kind::Bf16)
        || first.kind != second.kind
        || first.shape != [1152, 3, 16, 16]
        || first.shape != second.shape
    {
        return Err("unsupported Qwen vision patch weights".into());
    }
    let merged = interleave(first.bytes, second.bytes, first.kind.bytes(16 * 16))?;
    Ok((merged, first.kind))
}

fn name(key: &str) -> Option<String> {
    let (base, suffix) = key.rsplit_once('.')?;
    if !matches!(suffix, "weight" | "bias") {
        return None;
    }
    let part = match base {
        "v.patch_embd" => "patch_embed.proj".into(),
        "v.position_embd" => "pos_embed".into(),
        "v.post_ln" => "merger.norm".into(),
        "mm.0" => "merger.linear_fc1".into(),
        "mm.2" => "merger.linear_fc2".into(),
        _ => {
            let (layer, key) = base.strip_prefix("v.blk.")?.split_once('.')?;
            let component = match key {
                "ln1" => "norm1",
                "ln2" => "norm2",
                "attn_qkv" => "attn.qkv",
                "attn_out" => "attn.proj",
                "ffn_up" => "mlp.linear_fc1",
                "ffn_down" => "mlp.linear_fc2",
                _ => return None,
            };
            format!("blocks.{layer}.{component}")
        }
    };
    Some(format!("model.visual.{part}.{suffix}"))
}

pub(super) fn attach(model: &mut Gguf, path: &Path) -> Result<(), String> {
    let Some(path) = projector(path) else {
        return Ok(());
    };
    if !path.try_exists().map_err(|e| e.to_string())? {
        return Ok(());
    }
    let image = Gguf::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let normalized = |key: &str| matches!(image.keys.get(key), Some(Value::Numbers(v)) if v.as_slice() == [0.5; 3]);
    if image.text("general.architecture")? != "clip"
        || image.text("clip.projector_type")? != "qwen3vl_merger"
        || image.number("clip.vision.projection_dim")? != model.number("qwen35.embedding_length")?
        || image.number("clip.vision.attention.head_count")? != 16.
        || image.number("clip.vision.spatial_merge_size")? != 2.
        || image.number("clip.vision.patch_size")? != 16.
        || image.number("clip.vision.block_count")? != 27.
        || !normalized("clip.vision.image_mean")
        || !normalized("clip.vision.image_std")
    {
        return Err(format!(
            "{}: incompatible Qwen vision projector",
            path.display()
        ));
    }
    let (merged, kind) = patch(&image)?;
    let shard = model.file.maps.len();
    let mut entries = HashMap::new();
    for (key, mut entry) in image.file.entries {
        if key == "v.patch_embd.weight" || key == "v.patch_embd.weight.1" {
            continue;
        }
        let name = name(&key).ok_or_else(|| format!("unknown Qwen vision tensor {key}"))?;
        entry.shard += shard;
        entries.insert(name, entry);
    }
    entries.insert(
        "model.visual.patch_embed.proj.weight".into(),
        Entry {
            shard: shard + image.file.maps.len(),
            shape: vec![1152, 3, 2, 16, 16],
            kind,
            bytes: 0..merged.len(),
        },
    );
    model.file.maps.extend(image.file.maps);
    model.file.maps.push(merged);
    model.file.entries.extend(entries);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::{Source, TensorFile};

    fn empty() -> Gguf {
        Gguf {
            keys: Default::default(),
            signs: Default::default(),
            vision_error: None,
            file: TensorFile {
                maps: vec![],
                entries: Default::default(),
            },
        }
    }

    #[test]
    fn absent_and_incompatible_projectors_are_distinct() {
        let mut model = empty();
        attach(&mut model, Path::new("other.gguf")).unwrap();
        assert!(!model.has_vision());
        model.vision_error = Some("bad projector".into());
        assert!(model.has_vision());
        assert_eq!(model.check_vision().unwrap_err(), "bad projector");
    }

    #[test]
    fn only_pair_the_matching_projector_and_interleave_time_inside_each_channel() {
        for suffix in ["", "-mtp"] {
            let path = format!("models/Ternary-Bonsai-2.5-27B-PTQ1_0{suffix}.gguf");
            assert_eq!(
                projector(Path::new(&path)).unwrap(),
                Path::new("models/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf")
            );
        }
        assert!(projector(Path::new("other.gguf")).is_none());
        let combined = interleave(&[1, 2, 3, 4, 5, 6], &[7, 8, 9, 10, 11, 12], 2).unwrap();
        assert_eq!(&combined[..], &[1, 2, 7, 8, 3, 4, 9, 10, 5, 6, 11, 12]);
        assert!(interleave(&[1], &[1, 2], 1).is_err());
        assert_eq!(
            name("v.blk.12.ffn_up.weight").unwrap(),
            "model.visual.blocks.12.mlp.linear_fc1.weight"
        );
        assert_eq!(
            name("mm.2.bias").unwrap(),
            "model.visual.merger.linear_fc2.bias"
        );
    }

    #[test]
    fn qwen35_keeps_combining_marks_in_words_and_preserves_control_ids() {
        use Value::{Numbers, Text, Texts};
        let list = |words: &[&str]| Texts(words.iter().map(|s| (*s).to_owned()).collect());
        let mut model = empty();
        for (key, value) in [
            ("model", Text("gpt2".into())),
            (
                "tokens",
                list(&[
                    "q",
                    "Ì",
                    "ģ",
                    "b",
                    "qÌ",
                    "qÌģ",
                    "qÌģb",
                    "<|im_start|>",
                    "e",
                    "<tool_call>",
                ]),
            ),
            (
                "token_type",
                Numbers(vec![1., 1., 1., 1., 1., 1., 1., 3., 1., 4.]),
            ),
            ("merges", list(&["q Ì", "qÌ ģ", "qÌģ b"])),
        ] {
            model.keys.insert(format!("tokenizer.ggml.{key}"), value);
        }
        for (pre, expected) in [("qwen35", vec![6, 7]), ("qwen2", vec![0, 1, 2, 3, 7])] {
            model
                .keys
                .insert("tokenizer.ggml.pre".into(), Text(pre.into()));
            let mut tok = tokenizer(&model).unwrap();
            let prompt = "q\u{301}b<|im_start|>";
            let ids = crate::source::encode(&tok, None, prompt).unwrap();
            assert_eq!(ids, expected);
            assert_eq!(tok.decode(&ids, false).unwrap(), prompt);
            tok.set_encode_special_tokens(true);
            let tools = crate::source::encode(&tok, None, "<tool_call><|im_start|>").unwrap();
            assert_eq!(tools.first(), Some(&9));
            assert!(!tools.contains(&7));
            if pre == "qwen35" {
                assert_eq!(
                    crate::source::encode(&tok, None, "e\u{301}").unwrap(),
                    [8, 1, 2]
                );
            }
        }
        model
            .keys
            .insert("tokenizer.ggml.token_type".into(), Numbers(vec![1.]));
        assert!(tokenizer(&model).is_err());
    }
}
