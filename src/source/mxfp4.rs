use super::{Entry, Kind, Source, safetensors::Checkpoint};
use crate::matrix::mxfp4::{self, BLOCK};
use crate::models::{Recipe, hybrid::Config};
use serde_json::json;
use std::{
    collections::HashSet,
    fs,
    io::Write,
    path::{Path, PathBuf},
};

pub(super) const FORMAT: &str = "mxfp4-mlp-v1";
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(super) fn matrices(
    source: &Checkpoint,
    cfg: &Config,
    kind: Kind,
) -> std::result::Result<HashSet<String>, String> {
    let mut names = HashSet::new();
    for i in 0..cfg.layers.len() {
        for (part, shape) in [
            ("gate_proj", [cfg.ffn, cfg.hidden]),
            ("up_proj", [cfg.ffn, cfg.hidden]),
            ("down_proj", [cfg.hidden, cfg.ffn]),
        ] {
            let name = format!("{}.layers.{i}.mlp.{part}.weight", cfg.prefix);
            if source.shaped(&name, &shape)?.kind != kind {
                return Err(format!("{name}: expected {kind:?}"));
            }
            names.insert(name);
        }
    }
    Ok(names)
}

fn layout(tensors: &[(&String, &Entry)], packed: &HashSet<String>) -> Result<(Vec<u8>, usize)> {
    let mut header = json!({"__metadata__":{"tokenwerk":FORMAT}});
    let mut at = 0usize;
    for &(name, t) in tensors {
        let (dtype, shape, len) = if packed.contains(name) {
            let rows = t.shape[0];
            let groups = t.shape[1] / 32;
            ("U8", vec![rows, groups, BLOCK], rows * groups * BLOCK)
        } else {
            let dtype = match t.kind {
                Kind::Bf16 => "BF16",
                Kind::F16 => "F16",
                Kind::F32 => "F32",
                _ => return Err(format!("{name}: expected floating point weights").into()),
            };
            (dtype, t.shape.clone(), t.bytes.len())
        };
        let end = at.checked_add(len).ok_or("checkpoint too large")?;
        header[name] = json!({"dtype":dtype,"shape":shape,"data_offsets":[at,end]});
        at = end;
    }
    let mut bytes = serde_json::to_vec(&header)?;
    bytes.resize(bytes.len().next_multiple_of(8), b' ');
    Ok((bytes, at))
}

struct Pending<'a> {
    directory: &'a Path,
    created: Vec<PathBuf>,
    complete: bool,
}

impl Pending<'_> {
    fn create(&mut self, name: &str) -> std::io::Result<fs::File> {
        let path = self.directory.join(name);
        let file = fs::File::create_new(&path)?;
        self.created.push(path);
        Ok(file)
    }
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        if self.complete {
            return;
        }
        for path in &self.created {
            let _ = fs::remove_file(path);
        }
        let _ = fs::remove_dir(self.directory);
    }
}

pub fn export(input: &Path, output: &Path) -> Result<()> {
    let source = Checkpoint::open(input)?;
    let Recipe::Hybrid(cfg) = source.recipe()? else {
        return Err("expected a hybrid Safetensors checkpoint".into());
    };
    let packed = matrices(&source, &cfg, Kind::Bf16)?;
    cfg.check_remaining(&source)?;
    if source.has_vision() {
        source.check_vision()?;
    }
    let mut tensors: Vec<_> = source.file().entries.iter().collect();
    tensors.sort_by_key(|(_, e)| (e.shard, e.bytes.start));
    let (header, payload) = layout(&tensors, &packed)?;
    fs::create_dir(output)?;
    let mut pending = Pending {
        directory: output,
        created: Vec::new(),
        complete: false,
    };
    let partial = "model.safetensors.partial";
    let mut file = pending.create(partial)?;
    file.write_all(&(header.len() as u64).to_le_bytes())?;
    file.write_all(&header)?;
    let mut completed = 0;
    let mut bytes = 0;
    for (name, entry) in tensors {
        let quantize = packed.contains(name);
        let tensor = source.file().tensor(name)?;
        for chunk in tensor.bytes.chunks(32 << 20) {
            if quantize {
                let blocks = mxfp4::encode(chunk).map_err(|e| format!("{name}: {e}"))?;
                file.write_all(&blocks)?;
            } else {
                file.write_all(chunk)?;
            }
        }
        bytes += entry.bytes.len();
        if quantize {
            completed += 1;
            if completed % 12 == 0 {
                file.sync_data()?;
                eprintln!("MXFP4 {completed}/{} matrices", packed.len());
            }
        }
    }
    file.sync_all()?;
    if file.metadata()?.len() != (8 + header.len() + payload) as u64 {
        return Err("incomplete checkpoint".into());
    }
    for name in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "preprocessor_config.json",
        "processor_config.json",
        "vocab.json",
        "merges.txt",
        "LICENSE",
        "NOTICE",
    ] {
        let path = input.join(name);
        if path.try_exists()? {
            let mut dest = pending.create(name)?;
            std::io::copy(&mut fs::File::open(path)?, &mut dest)?;
            dest.sync_all()?;
        }
    }
    fs::rename(output.join(partial), output.join("model.safetensors"))?;
    pending.complete = true;
    println!("MXFP4 {completed} matrices, {bytes} to {payload} bytes of weights");
    Ok(())
}
