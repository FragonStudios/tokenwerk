use crate::device::{Device, Res, grid, plane, ptr};
use crate::kernels::{BLOCK, MAX_PARTS, gated_attention::gpu};
use cuda_core::DeviceBuffer;

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub heads: usize,
    pub kv_heads: usize,
    pub width: usize,
    pub rotary: usize,
}

impl Shape {
    pub fn check(&self) -> Result<(), String> {
        if self.kv_heads == 0
            || self.heads == 0
            || !self.heads.is_multiple_of(self.kv_heads)
            || !(32..=BLOCK as usize).contains(&self.width)
            || !self.width.is_multiple_of(32)
            || self.heads > u32::MAX as usize / (4 * self.width)
            || self.rotary > self.width
            || !self.rotary.is_multiple_of(2)
        {
            return Err(format!("invalid gated attention dimensions {self:?}"));
        }
        Ok(())
    }
}

fn parts(tokens: usize) -> usize {
    tokens.div_ceil(32).min(MAX_PARTS)
}

pub struct Cache {
    shape: Shape,
    context: usize,
    keys: DeviceBuffer<u16>,
    values: DeviceBuffer<u16>,
    pieces: DeviceBuffer<f32>,
}

impl Cache {
    pub fn copy_prefix(&self, device: &Device, to: &Self, tokens: usize) -> Res<()> {
        if self.context != to.context
            || tokens > self.context
            || self.shape.width != to.shape.width
            || self.shape.kv_heads != to.shape.kv_heads
        {
            return Err("incompatible attention prefix".into());
        }
        let width = self.shape.width;
        for (src, dst) in [(&self.keys, &to.keys), (&self.values, &to.values)] {
            for head in 0..self.shape.kv_heads {
                let offset = head * self.context * width;
                device.copy(
                    ptr(src).wrapping_add(offset).cast(),
                    ptr(dst).wrapping_add(offset).cast(),
                    tokens * width / 2,
                )?;
            }
        }
        Ok(())
    }

    pub fn clear(&self, device: &Device, used: usize) -> Res<()> {
        if used > self.context {
            return Err("attention cache length exceeds context".into());
        }
        if used > 0 {
            let width = self.shape.width;
            for head in 0..self.shape.kv_heads {
                let offset = head * self.context * width;
                for buffer in [&self.keys, &self.values] {
                    let start = unsafe { ptr(buffer).add(offset) };
                    device.clear(start.cast(), used * width / 2)?;
                }
            }
            device.clear(ptr(&self.pieces), self.pieces.len())?;
        }
        Ok(())
    }

    pub fn new(device: &Device, shape: Shape, context: usize) -> Res<Self> {
        shape.check()?;
        if context == 0 || context > u32::MAX as usize {
            return Err("invalid attention context".into());
        }
        let length = shape.kv_heads * shape.width * context;
        Ok(Self {
            shape,
            context,
            keys: device.zeroed(length)?,
            values: device.zeroed(length)?,
            pieces: device.zeroed(parts(context) * shape.heads * (shape.width + 2))?,
        })
    }

    pub fn step(
        &self,
        device: &Device,
        gpu: &gpu::LoadedModule,
        pos: usize,
        qkv: *mut f32,
        query_norm: *const f32,
        key_norm: *const f32,
        rope: *const f32,
        eps: f32,
        out: *mut f32,
    ) -> Res<()> {
        if pos >= self.context {
            return Err("attention cache exhausted".into());
        }
        let Shape {
            heads,
            kv_heads,
            width,
            rotary,
        } = self.shape;
        let (keys, values, pieces) = (ptr(&self.keys), ptr(&self.values), ptr(&self.pieces));
        let stream = device.now();
        let context = self.context as u32;
        let seen = pos + 1;
        let count = parts(seen);
        let bytes = 4 * seen * kv_heads * width;
        device.timed("gated_attention", bytes, || unsafe {
            gpu.prepare_gated_heads(
                stream,
                grid(heads + kv_heads, BLOCK),
                qkv,
                query_norm,
                key_norm,
                rope,
                keys,
                values,
                heads as u32,
                kv_heads as u32,
                width as u32,
                rotary as u32,
                context,
                pos as u32,
                eps,
            )?;
            gpu.gated_attention(
                stream,
                plane(heads, count, 32),
                qkv,
                keys,
                values,
                pieces,
                out,
                (heads / kv_heads) as u32,
                width as u32,
                context,
                seen as u32,
                count as u32,
                1.0 / (width as f32).sqrt(),
            )?;
            if count > 1 {
                gpu.merge_gated_attention(
                    stream,
                    grid(heads, width as u32),
                    qkv,
                    pieces,
                    out,
                    width as u32,
                    count as u32,
                )?;
            }
            Ok(())
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: Shape = Shape {
        heads: 24,
        kv_heads: 4,
        width: 256,
        rotary: 64,
    };
    const EPS: f32 = 1e-6;

    #[test]
    fn head_groups_and_rotation_must_fit() {
        MODEL.check().unwrap();
        for bad in [
            Shape { heads: 0, ..MODEL },
            Shape {
                kv_heads: 0,
                ..MODEL
            },
            Shape {
                kv_heads: 5,
                ..MODEL
            },
            Shape {
                width: 288,
                ..MODEL
            },
            Shape {
                width: 100,
                ..MODEL
            },
            Shape {
                rotary: 66,
                width: 64,
                ..MODEL
            },
            Shape {
                rotary: 17,
                ..MODEL
            },
            Shape {
                heads: usize::MAX - 3,
                ..MODEL
            },
        ] {
            assert!(bad.check().is_err());
        }
        assert_eq!(parts(32), 1);
        assert_eq!(parts(33), 2);
        assert_eq!(parts(262144), MAX_PARTS);
    }

    fn rounded(x: f32) -> f32 {
        let bits = x.to_bits();
        f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
    }

    fn rotate(row: &[f32], norm: &[f32], rope: &[f32]) -> Vec<f32> {
        let sum: f32 = row.iter().map(|x| x * x).sum();
        let rms = (sum / row.len() as f32 + EPS).sqrt();
        let mut v: Vec<_> = row.iter().zip(norm).map(|(x, n)| x / rms * n).collect();
        let n = rope.len() / 2;
        for i in 0..n {
            let (a, b) = (v[i], v[i + n]);
            v[i] = a * rope[i] - b * rope[i + n];
            v[i + n] = b * rope[i] + a * rope[i + n];
        }
        v
    }

    fn sequence(device: &Device, gpu: &gpu::LoadedModule, shape: Shape, tokens: usize) -> Res<()> {
        let Shape {
            heads,
            kv_heads,
            width,
            rotary,
        } = shape;
        let cache = Cache::new(device, shape, tokens)?;
        let qdim = heads * width;
        let kvdim = kv_heads * width;
        let result = device.zeroed::<f32>(qdim)?;
        let norm: Vec<_> = (0..width).map(|i| 0.6 + (i % 11) as f32 * 0.09).collect();
        let knorm: Vec<_> = norm.iter().rev().copied().collect();
        let qn = device.vector(&norm)?;
        let kn = device.vector(&knorm)?;
        let mut history = Vec::new();
        for tick in 0..=tokens {
            let pos = tick % tokens;
            if pos == 0 {
                history.clear();
            }
            let input: Vec<f32> = (0..2 * (qdim + kvdim))
                .map(|i| ((i * 13 + tick * 31 + (i / 9) * (tick + 1)) % 127) as f32 / 32. - 2.)
                .collect();
            let angles: Vec<_> = (0..rotary / 2)
                .map(|i| pos as f32 / (i + 1) as f32)
                .collect();
            let rope: Vec<_> = angles
                .iter()
                .map(|a| a.cos())
                .chain(angles.iter().map(|a| a.sin()))
                .collect();
            let row = device.vector(&input)?;
            let r = device.vector(&rope)?;
            cache.step(
                device,
                gpu,
                pos,
                ptr(&row),
                ptr(&qn),
                ptr(&kn),
                ptr(&r),
                EPS,
                ptr(&result),
            )?;
            let actual = result.to_host_vec(device.now())?;
            let (queries, kv) = input.split_at(2 * qdim);
            let (keys, values) = kv.split_at(kvdim);
            let keys: Vec<_> = keys
                .chunks_exact(width)
                .flat_map(|key| rotate(key, &knorm, &rope))
                .map(rounded)
                .collect();
            let values: Vec<_> = values.iter().copied().map(rounded).collect();
            history.push((keys, values));
            for (head, query) in queries.chunks_exact(2 * width).enumerate() {
                let (q, gate) = query.split_at(width);
                let q = rotate(q, &norm, &rope);
                let at = (head / (heads / kv_heads)) * width;
                let scores: Vec<_> = history
                    .iter()
                    .map(|(k, _)| {
                        q.iter().zip(&k[at..]).map(|(x, y)| x * y).sum::<f32>()
                            / (width as f32).sqrt()
                    })
                    .collect();
                let top = scores.iter().copied().fold(f32::MIN, f32::max);
                let weights: Vec<_> = scores.iter().map(|s| (s - top).exp()).collect();
                let total: f32 = weights.iter().sum();
                for i in 0..width {
                    let mixed: f32 = history
                        .iter()
                        .zip(&weights)
                        .map(|((_, v), w)| v[at + i] * w)
                        .sum();
                    let expected = mixed / total / (1. + (-gate[i]).exp());
                    let found = actual[head * width + i];
                    assert!(
                        (expected - found).abs() < 0.003,
                        "token {tick} head {head} lane {i}: expected {expected}, found {found}"
                    );
                }
            }
        }
        assert!(cache.clear(device, tokens + 1).is_err());
        cache.clear(device, tokens - 1)?;
        for buffer in [&cache.keys, &cache.values] {
            let data = buffer.to_host_vec(device.now())?;
            for head in data.chunks_exact(tokens * width) {
                let (used, tail) = head.split_at((tokens - 1) * width);
                assert!(used.iter().all(|&x| x == 0));
                assert!(tail.iter().any(|&x| x != 0));
            }
        }
        assert!(
            cache
                .pieces
                .to_host_vec(device.now())?
                .iter()
                .all(|&x| x == 0.0)
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn gated_heads_match_causal_attention_across_partitions_and_reset() -> Res<()> {
        let device = Device::open(EPS, 1)?;
        let gpu = gpu::load(&device.context)?;
        sequence(&device, &gpu, MODEL, 4)?;
        sequence(
            &device,
            &gpu,
            Shape {
                heads: 6,
                kv_heads: 2,
                width: 128,
                rotary: 64,
            },
            67,
        )
    }
}
