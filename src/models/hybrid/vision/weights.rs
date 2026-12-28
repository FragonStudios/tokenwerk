use super::{CHANNELS, DEPTH, FILTERS, MERGED, PIXELS, POSITION_COUNT, TEXT, WIDTH};
use crate::device::{Device, Res, Weights};
use crate::kernels::TILE_ROWS;
use crate::matrix::{Matrix, Storage, bf16};
use crate::source::{Kind, Source, Tensor};
use cuda_core::DeviceBuffer;

const TILE: usize = TILE_ROWS as usize;
pub(super) const PADDED: usize = FILTERS.next_multiple_of(TILE);

const MATRICES: usize =
    PIXELS * WIDTH + DEPTH * (4 * WIDTH * WIDTH + 2 * WIDTH * PADDED) + MERGED * (MERGED + TEXT);
const VECTORS: usize = WIDTH * (POSITION_COUNT + 3) + DEPTH * (9 * WIDTH + PADDED) + MERGED + TEXT;
pub const WEIGHT_BYTES: usize =
    MATRICES * size_of::<u16>() + VECTORS * size_of::<f32>() + (4 * DEPTH + 3) * 8;
pub const EXTRA_BYTES: usize = WEIGHT_BYTES
    - (MATRICES + VECTORS - DEPTH * (2 * WIDTH + 1) * (PADDED - FILTERS)) * size_of::<u16>();

pub(super) struct Affine<W, V> {
    pub weight: W,
    pub bias: V,
}

pub(super) struct Feed<M, V> {
    pub norm: Affine<V, V>,
    pub up: Affine<M, V>,
    pub down: Affine<M, V>,
}

pub(super) struct Block<M, V> {
    pub norm: Affine<V, V>,
    pub qkv: Affine<M, V>,
    pub proj: Affine<M, V>,
    pub feed: Feed<M, V>,
}

pub(super) struct Parameters<M, V> {
    pub patch: Affine<M, V>,
    pub positions: V,
    pub blocks: Vec<Block<M, V>>,
    pub merger: Feed<M, V>,
}

type Vector = DeviceBuffer<f32>;
pub(super) type Loaded = Parameters<Weights, Vector>;
pub(super) type Linear = Affine<Weights, Vector>;
pub(super) type Norm = Affine<Vector, Vector>;

fn visit<M, V, E>(
    matrix: impl Fn(&str, &[usize]) -> Result<M, E>,
    vector: impl Fn(&str, &[usize]) -> Result<V, E>,
) -> Result<Parameters<M, V>, E> {
    let norm = |base: &str| -> Result<_, E> {
        Ok(Affine {
            weight: vector(&format!("{base}.weight"), &[WIDTH])?,
            bias: vector(&format!("{base}.bias"), &[WIDTH])?,
        })
    };
    let linear = |base: &str, shape: &[usize]| -> Result<_, E> {
        Ok(Affine {
            weight: matrix(&format!("{base}.weight"), shape)?,
            bias: vector(&format!("{base}.bias"), &shape[..1])?,
        })
    };
    let feed = |base: &str, norm_name: &str, width, inner, out| -> Result<_, E> {
        Ok(Feed {
            norm: norm(norm_name)?,
            up: linear(&format!("{base}.linear_fc1"), &[inner, width])?,
            down: linear(&format!("{base}.linear_fc2"), &[out, inner])?,
        })
    };
    let mut blocks = Vec::with_capacity(DEPTH);
    for index in 0..DEPTH {
        let base = format!("model.visual.blocks.{index}");
        blocks.push(Block {
            norm: norm(&format!("{base}.norm1"))?,
            qkv: linear(&format!("{base}.attn.qkv"), &[3 * WIDTH, WIDTH])?,
            proj: linear(&format!("{base}.attn.proj"), &[WIDTH, WIDTH])?,
            feed: feed(
                &format!("{base}.mlp"),
                &format!("{base}.norm2"),
                WIDTH,
                FILTERS,
                WIDTH,
            )?,
        });
    }
    Ok(Parameters {
        patch: linear(
            "model.visual.patch_embed.proj",
            &[WIDTH, CHANNELS, 2, 16, 16],
        )?,
        positions: vector("model.visual.pos_embed.weight", &[POSITION_COUNT, WIDTH])?,
        blocks,
        merger: feed(
            "model.visual.merger",
            "model.visual.merger.norm",
            MERGED,
            MERGED,
            TEXT,
        )?,
    })
}

fn parameter<'a>(
    source: &'a dyn Source,
    name: &str,
    shape: &[usize],
    matrix: bool,
) -> Result<Tensor<'a>, String> {
    let tensor = source.shaped(name, shape)?;
    match tensor.kind {
        Kind::Bf16 | Kind::F32 | Kind::F16 => (),
        Kind::Q8_0 if matrix && shape.last().is_some_and(|n| n.is_multiple_of(32)) => (),
        other => return Err(format!("{name}: unsupported vision format {other:?}")),
    }
    Ok(tensor)
}

pub fn check(source: &dyn Source) -> Result<(), String> {
    let verify = |matrix| {
        move |name: &str, shape: &[usize]| parameter(source, name, shape, matrix).map(|_| ())
    };
    visit(verify(true), verify(false)).map(|_| ())
}

fn convert(kind: Kind, row: &[u8], out: &mut [u8]) -> Result<(), String> {
    let half = |b: &[u8]| f16::from_le_bytes([b[0], b[1]]) as f32;
    let mut writer = out.chunks_exact_mut(2);
    let mut put = |v: f32| -> Result<(), String> {
        if !v.is_finite() {
            return Err("non-finite vision weight".into());
        }
        writer
            .next()
            .ok_or("too many vision weights")?
            .copy_from_slice(&bf16(v).to_le_bytes());
        Ok(())
    };
    match kind {
        Kind::Bf16 => out.copy_from_slice(row),
        Kind::F16 => {
            for value in row.chunks_exact(2) {
                put(half(value))?;
            }
        }
        Kind::F32 => {
            for value in row.chunks_exact(4) {
                put(f32::from_le_bytes(value.try_into().unwrap()))?;
            }
        }
        Kind::Q8_0 => {
            for block in row.chunks_exact(34) {
                let scale = half(block);
                for &code in &block[2..] {
                    put((code as i8) as f32 * scale)?;
                }
            }
        }
        _ => return Err("unsupported vision weight".into()),
    }
    Ok(())
}

fn aligned(tensor: Tensor<'_>) -> Result<Matrix, String> {
    let rows = tensor.shape[0];
    let cols = tensor.shape[1..].iter().product::<usize>();
    if rows == 0
        || cols == 0
        || (tensor.kind == Kind::Q8_0 && !cols.is_multiple_of(32))
        || tensor.bytes.len() != rows * tensor.kind.bytes(cols)
    {
        return Err("invalid vision matrix size".into());
    }
    let stride = cols.next_multiple_of(TILE);
    let codes = if cols == stride && tensor.kind == Kind::Bf16 {
        tensor.bytes.to_vec()
    } else {
        let mut codes = vec![0u8; rows * stride * 2];
        let src = tensor.bytes.chunks_exact(tensor.kind.bytes(cols));
        for (to, from) in codes.chunks_exact_mut(stride * 2).zip(src) {
            convert(tensor.kind, from, &mut to[..cols * 2])?;
        }
        codes
    };
    Ok(Matrix {
        storage: Storage::Bf16,
        rows,
        cols: stride,
        codes,
        scales: Vec::new(),
    }
    .fill_rows(TILE))
}

impl Loaded {
    pub(super) fn read(d: &Device, source: &dyn Source) -> Res<Self> {
        let matrix = |name: &str, shape: &[usize]| {
            d.upload(&aligned(parameter(source, name, shape, true)?)?)
        };
        let vector = |name: &str, shape: &[usize]| {
            parameter(source, name, shape, false)?;
            let mut v = source.vector(name, shape.iter().product())?;
            if v.len() == FILTERS {
                v.resize(PADDED, 0.);
            }
            d.vector(&v)
        };
        visit(matrix, vector)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn vision_storage_accounts_for_padding_and_full_precision_vectors() {
        let bytes = Cell::new(0usize);
        let count = Cell::new(0usize);
        let matrix = |_: &str, shape: &[usize]| {
            count.set(count.get() + 1);
            let rows = shape[0].next_multiple_of(TILE);
            let cols = shape[1..].iter().product::<usize>().next_multiple_of(TILE);
            bytes.set(bytes.get() + rows * cols * 2 + 8);
            Ok::<_, ()>(())
        };
        let vector = |_: &str, shape: &[usize]| {
            count.set(count.get() + 1);
            let length = shape.iter().product::<usize>().next_multiple_of(TILE);
            bytes.set(bytes.get() + length * 4);
            Ok::<_, ()>(())
        };
        visit(matrix, vector).unwrap();
        assert_eq!(count.get(), 333);
        assert_eq!(bytes.get(), WEIGHT_BYTES);
    }

    #[test]
    fn projector_weights_decode_signed_q8_blocks_and_floating_point_rows() {
        let mut bytes = Vec::new();
        for scale in [0.5f16, -0.25, 2., 0.] {
            bytes.extend_from_slice(&scale.to_le_bytes());
            bytes.extend((-16i8..16).map(|v| v as u8));
        }
        let matrix = aligned(Tensor {
            shape: &[2, 64],
            bytes: &bytes,
            kind: Kind::Q8_0,
        })
        .unwrap();
        let at = |i: usize| u16::from_le_bytes(matrix.codes[2 * i..2 * i + 2].try_into().unwrap());
        assert_eq!(at(0), bf16(-8.));
        assert_eq!(at(31), bf16(7.5));
        assert_eq!(at(32), bf16(4.));
        assert_eq!(at(64), 0);
        assert_eq!(at(TILE), bf16(-32.));
        assert_eq!(at(TILE + 63), 0);
        let mut out = [0; 2];
        convert(Kind::F16, &(-0.25f16).to_le_bytes(), &mut out).unwrap();
        assert_eq!(out, 0xbe80u16.to_le_bytes());
        convert(Kind::F32, &1.006f32.to_le_bytes(), &mut out).unwrap();
        assert_eq!(out, 0x3f81u16.to_le_bytes());
        assert!(convert(Kind::F16, &f16::NAN.to_le_bytes(), &mut out).is_err());
    }

    #[test]
    fn matrix_padding_preserves_each_row() {
        let data = [1, 2, 3, 4, 5, 6, 7, 8];
        let matrix = aligned(Tensor {
            kind: Kind::Bf16,
            shape: &[2, 2],
            bytes: &data,
        })
        .unwrap();
        assert_eq!((matrix.rows, matrix.cols), (TILE, TILE));
        assert_eq!(&matrix.codes[..4], &data[..4]);
        assert_eq!(&matrix.codes[2 * TILE..2 * TILE + 4], &data[4..]);
        assert_eq!(matrix.codes.iter().filter(|&&b| b != 0).count(), data.len());
    }
}
