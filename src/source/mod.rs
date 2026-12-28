mod basalt;
mod gguf;
pub mod mxfp4;
mod safetensors;
mod tokenizer;

use crate::matrix::{Matrix, Storage};
use crate::models::Recipe;
use crate::sums;
use std::collections::HashMap;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::Path;
pub use tokenizer::encode;
use tokenizers::Tokenizer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    F32,
    F16,
    Bf16,
    Ptq1_0,
    Q4_0,
    Q8_0,
    MxFp8,
    MxFp4,
}

impl Kind {
    pub fn bytes(self, values: usize) -> usize {
        match self {
            Kind::F32 => values * 4,
            Kind::F16 | Kind::Bf16 => values * 2,
            Kind::Ptq1_0 => values / 128 * 28,
            Kind::Q4_0 => values / 32 * 18,
            Kind::Q8_0 => values / 32 * 34,
            Kind::MxFp8 => values / 128 * 132,
            Kind::MxFp4 => values / 32 * 17,
        }
    }
}

pub struct Tensor<'a> {
    pub shape: &'a [usize],
    pub kind: Kind,
    pub bytes: &'a [u8],
}

struct Entry {
    shard: usize,
    shape: Vec<usize>,
    kind: Kind,
    bytes: Range<usize>,
}

pub struct TensorFile {
    maps: Vec<memmap2::Mmap>,
    entries: HashMap<String, Entry>,
}

impl TensorFile {
    pub fn check_sum(&self) -> u64 {
        let first = sums::sample(&self.maps[0]);
        self.maps[1..].iter().fold(first, |sum, map| {
            sums::add(sum, &sums::sample(map).to_le_bytes())
        })
    }

    fn tensor(&self, name: &str) -> Result<Tensor<'_>, String> {
        let t = self
            .entries
            .get(name)
            .ok_or_else(|| format!("{name}: not in the file"))?;
        Ok(Tensor {
            shape: &t.shape,
            kind: t.kind,
            bytes: &self.maps[t.shard][t.bytes.clone()],
        })
    }
}

pub struct PackedExperts {
    file: std::fs::File,
    starts: Vec<u64>,
}

impl PackedExperts {
    pub fn read(&self, layer: usize, out: &mut [u8]) -> Result<(), String> {
        const READERS: usize = 8;
        let start = *self
            .starts
            .get(layer)
            .ok_or(format!("no expert layer {layer}"))?;
        let part = out.len().div_ceil(READERS);
        std::thread::scope(|scope| {
            let readers: Vec<_> = out
                .chunks_mut(part)
                .enumerate()
                .map(|(i, chunk)| {
                    scope.spawn(move || self.file.read_exact_at(chunk, start + (i * part) as u64))
                })
                .collect();
            readers
                .into_iter()
                .try_for_each(|r| r.join().expect("a reader panicked"))
        })
        .map_err(|e| e.to_string())
    }
}

pub trait Source {
    fn hadamard(&self, _: &str) -> Result<Option<&[i8]>, String> {
        Ok(None)
    }
    fn native_norms(&self) -> bool {
        false
    }
    fn grouped_values(&self) -> bool {
        false
    }
    fn expansion(&self, _: bool) -> usize {
        0
    }
    fn has_vision(&self) -> bool {
        false
    }
    fn check_vision(&self) -> Result<(), String> {
        Err("no vision encoder in this model".into())
    }
    fn recipe(&self) -> Result<Recipe, String>;
    fn tokenizer(&self) -> Result<Tokenizer, String>;
    fn file(&self) -> &TensorFile;

    fn experts(&self, _: usize) -> Result<PackedExperts, String> {
        Err("this file type has no packed experts".into())
    }

    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<Matrix, String> {
        let t = self.shaped(name, &[rows, cols])?;
        let storage = match t.kind {
            Kind::Ptq1_0 => return Matrix::ternary(rows, cols, t.bytes),
            Kind::Q4_0 => return Matrix::q4(rows, cols, t.bytes),
            Kind::Bf16 => Storage::Bf16,
            Kind::MxFp4 => {
                if !cols.is_multiple_of(32)
                    || t.bytes.chunks_exact(17).any(|b| !(1..=252).contains(&b[0]))
                {
                    return Err(format!("{name}: invalid MXFP4 block or exponent"));
                }
                return Ok(Matrix::from_blocks(
                    Storage::MxFp4,
                    rows,
                    cols,
                    (1, 16),
                    t.bytes,
                ));
            }
            Kind::F16 => Storage::F16,
            Kind::Q8_0 => {
                return Ok(Matrix::from_blocks(
                    Storage::Int8,
                    rows,
                    cols,
                    (2, 32),
                    t.bytes,
                ));
            }
            Kind::MxFp8 => {
                return Ok(Matrix::from_blocks(
                    Storage::MxFp8,
                    rows,
                    cols,
                    (4, 128),
                    t.bytes,
                ));
            }
            Kind::F32 => {
                return Ok(Matrix {
                    storage: Storage::Bf16,
                    rows,
                    cols,
                    codes: t
                        .bytes
                        .chunks_exact(4)
                        .flat_map(|p| {
                            crate::matrix::bf16(f32::from_le_bytes(p.try_into().unwrap()))
                                .to_le_bytes()
                        })
                        .collect(),
                    scales: Vec::new(),
                });
            }
        };
        Ok(Matrix {
            storage,
            rows,
            cols,
            codes: t.bytes.to_vec(),
            scales: Vec::new(),
        })
    }

    fn vector(&self, name: &str, len: usize) -> Result<Vec<f32>, String> {
        let t = self.file().tensor(name)?;
        if t.shape.iter().product::<usize>() != len {
            return Err(format!(
                "{name}: shape {:?}, expected {len} values",
                t.shape
            ));
        }
        let halves = || {
            t.bytes
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
        };
        Ok(match t.kind {
            Kind::F32 => t
                .bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            Kind::Bf16 => halves().map(|h| f32::from_bits((h as u32) << 16)).collect(),
            Kind::F16 => halves().map(|h| f16::from_bits(h) as f32).collect(),
            Kind::Q8_0 | Kind::MxFp8 | Kind::MxFp4 | Kind::Q4_0 | Kind::Ptq1_0 => {
                return Err(format!("{name}: a vector in {:?} is not supported", t.kind));
            }
        })
    }

    fn shaped(&self, name: &str, shape: &[usize]) -> Result<Tensor<'_>, String> {
        let t = self.file().tensor(name)?;
        if t.shape != shape {
            return Err(format!("{name}: shape {:?}, expected {shape:?}", t.shape));
        }
        Ok(t)
    }
}

pub fn size_of(path: &Path) -> std::io::Result<usize> {
    if path.is_file() {
        return Ok(path.metadata()?.len() as usize);
    }
    let sizes = std::fs::read_dir(path)?.map(|entry| Ok(entry?.metadata()?.len() as usize));
    sizes.sum()
}

pub fn open(path: &Path) -> Result<Box<dyn Source>, String> {
    Ok(match path.extension().and_then(|e| e.to_str()) {
        Some("gguf") => Box::new(gguf::Gguf::open(path)?),
        Some("basalt") => Box::new(basalt::Pack::open(path)?),
        _ => Box::new(safetensors::Checkpoint::open(path)?),
    })
}

fn map(path: &Path) -> Result<memmap2::Mmap, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    unsafe { memmap2::Mmap::map(&file) }.map_err(|e| format!("{}: {e}", path.display()))
}
