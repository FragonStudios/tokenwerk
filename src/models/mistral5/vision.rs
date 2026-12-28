use crate::device::{Batch, Device, Res, Weights, grid, plane, ptr};
use crate::format::Brain;
use crate::kernels::{
    ADD, ATTEND_BLOCK, BLOCK, GATE, GROUP, HEAD, STORE, attention,
    vision::{PATCH, WIDTH, gpu},
};
use crate::matrix::Storage;
use crate::models::images::{Encoded, axis};
use crate::picture::{self, Picture};
use crate::source::{self, Source};
use cuda_core::DeviceBuffer;
use std::io::{BufWriter, Write};
use std::path::Path;

const INNER: usize = 6144;
const LAYERS: usize = 30;
pub const WEIGHT_BYTES: usize = size_of::<f32>()
    * (WIDTH * 3 * PATCH * PATCH + (2 + 2 * LAYERS) * WIDTH)
    + size_of::<u16>()
        * (LAYERS * (4 * WIDTH * WIDTH + 3 * INNER * WIDTH)
            + 4 * WIDTH * WIDTH
            + TEXT * WIDTH
            + TEXT * TEXT)
    + (4 * LAYERS + 3) * 8;
pub const TEXT: usize = 3072;
const HEADS: u32 = WIDTH as u32 / HEAD;

struct Layer {
    attention: DeviceBuffer<f32>,
    qkv: Weights,
    out: Weights,
    norm: DeviceBuffer<f32>,
    gate: Weights,
    down: Weights,
}

pub struct Encoder {
    gpu: gpu::LoadedModule,
    attention: attention::gpu::LoadedModule,
    patch: DeviceBuffer<f32>,
    initial: DeviceBuffer<f32>,
    layers: Vec<Layer>,
    last: DeviceBuffer<f32>,
    merger: Weights,
    input: Weights,
    output: Weights,
}

pub struct Images {
    encoder: Encoder,
    slots: Vec<Vec<Encoded>>,
}

impl Images {
    pub fn load(d: &Device, source: &dyn Source, slots: usize) -> Res<Self> {
        Ok(Self {
            encoder: Encoder::load(d, source)?,
            slots: (0..slots).map(|_| Vec::new()).collect(),
        })
    }

    pub fn clear(&mut self, slot: usize) {
        self.slots[slot].clear();
    }

    pub fn place(&mut self, d: &Device, slot: usize, image: &picture::Placed) -> Res<()> {
        let rows = self.encoder.encode(d, &image.picture)?;
        d.now().synchronize()?;
        self.slots[slot].push(Encoded {
            start: image.start,
            plan: image.picture.plan,
            rows,
        });
        Ok(())
    }

    pub fn insert(
        &self,
        d: &Device,
        slot: usize,
        update: &DeviceBuffer<f32>,
        pos: usize,
        count: usize,
    ) -> Res<()> {
        for image in &self.slots[slot] {
            image.insert(d, update, TEXT, pos, count)?;
        }
        Ok(())
    }
}

fn angles(cols: usize, rows: usize) -> Vec<f32> {
    let mut table = Vec::with_capacity(cols * rows * HEAD as usize);
    const HALF: usize = HEAD as usize / 2;
    let rates = |degree: usize| 10000.0f64.powf(-(degree as f64) / HALF as f64) as f32;
    let vertical = axis::<HALF>(rows, |i| rates(2 * i));
    let horizontal = axis::<HALF>(cols, |i| rates(2 * i + 1));
    for y in &vertical {
        for x in &horizontal {
            table.extend_from_slice(y);
            table.extend_from_slice(x);
        }
    }
    table
}

impl Encoder {
    pub fn load(d: &Device, source: &dyn Source) -> Res<Self> {
        source.check_vision()?;
        let matrix = |name: &str, rows, cols| -> Res<Weights> {
            let m = source.matrix(name, rows, cols)?;
            if m.storage != Storage::Bf16 {
                return Err(format!("expected BF16 for {name}").into());
            }
            d.upload(&m)
        };
        let norm = |name: &str| -> Res<_> { d.vector(&source.vector(name, WIDTH)?) };
        source.shaped("v.patch_embd", &[WIDTH, 3, PATCH, PATCH])?;
        let patch = d.vector(&source.vector("v.patch_embd", WIDTH * 3 * PATCH * PATCH)?)?;
        let mut layers = Vec::new();
        for index in 0..LAYERS {
            let name = |suffix: &str| format!("v.blk.{index}.{suffix}");
            layers.push(Layer {
                attention: norm(&name("attn_norm"))?,
                qkv: matrix(&name("attn_qkv"), 3 * WIDTH, WIDTH)?,
                out: matrix(&name("attn_out"), WIDTH, WIDTH)?,
                norm: norm(&name("ffn_norm"))?,
                gate: matrix(&name("ffn_gate_up"), 2 * INNER, WIDTH)?,
                down: matrix(&name("ffn_down"), WIDTH, INNER)?,
            });
        }
        Ok(Self {
            gpu: gpu::load(&d.context)?,
            attention: attention::gpu::load(&d.context)?,
            patch,
            initial: norm("v.ln_pre")?,
            layers,
            last: norm("v.pre_proj_norm")?,
            merger: matrix("v.merger", WIDTH, 4 * WIDTH)?,
            input: matrix("v.adapter_in", TEXT, WIDTH)?,
            output: matrix("v.adapter_out", TEXT, TEXT)?,
        })
    }

    pub fn encode(&self, d: &Device, image: &Picture) -> Res<DeviceBuffer<f32>> {
        let p = image.plan;
        if p != picture::plan(p.width, p.height)?
            || image.values.len() != p.width as usize * p.height as usize * 3
        {
            return Err("invalid image grid".into());
        }
        let cols = p.cells_x as usize * 2;
        let rows = p.cells_y as usize * 2;
        let n = cols * rows;
        let cells = n / 4;
        let padded = n.next_multiple_of(128);
        let capacity = cells.next_multiple_of(128) * 4 * WIDTH;
        let pixels = d.vector(&image.values)?;
        let rope = d.vector(&angles(cols, rows))?;
        let states = d.zeroed::<f32>(padded * WIDTH)?;
        let high = d.zeroed::<u16>(capacity)?;
        let low = d.zeroed::<u16>(capacity)?;
        let keys = d.zeroed::<u16>(padded * WIDTH)?;
        let values = d.zeroed::<u16>(padded * WIDTH)?;
        let wide = d.zeroed::<f32>(padded * 3 * WIDTH)?;
        let output = d.zeroed::<f32>(cells * TEXT)?;
        let (x, qkv) = (ptr(&states), ptr(&wide));
        let (hi, lo) = (ptr(&high), ptr(&low));
        let gated = (
            qkv.cast::<u16>(),
            qkv.cast::<u16>().wrapping_add(padded * INNER),
        );
        let s = d.now();
        let product = |count, weights: &Weights, a: *const u16, output, finish| {
            d.gemm(
                count,
                Batch {
                    name: "vision",
                    weights,
                    input: (a, std::ptr::null()),
                    stride: weights.cols,
                    output,
                    gated,
                    finish,
                },
            )
        };
        let norm = |w: &DeviceBuffer<f32>| unsafe {
            d.dense
                .normalize::<Brain>(s, grid(n, BLOCK), x, ptr(w), hi, lo, WIDTH as u32, 1e-5)
        };
        let blocks = plane(
            HEADS as usize,
            n.div_ceil((GROUP * ATTEND_BLOCK / 32) as usize),
            ATTEND_BLOCK,
        );
        unsafe {
            self.gpu.patches(
                s,
                plane(WIDTH / 8, n, BLOCK),
                ptr(&pixels),
                cols as u32,
                ptr(&self.patch),
                x,
            )?;
            self.gpu
                .normalize_patches(s, grid(n, BLOCK), x, ptr(&self.initial), 0, hi)?;
            for layer in &self.layers {
                norm(&layer.attention)?;
                product(n, &layer.qkv, hi, qkv, STORE)?;
                self.gpu.rotate(
                    s,
                    plane(HEADS as usize, n, HEAD),
                    qkv,
                    ptr(&rope),
                    ptr(&keys),
                    ptr(&values),
                    padded as u32,
                )?;
                self.attention.attend::<Brain, Brain, false>(
                    s,
                    blocks,
                    qkv,
                    ptr(&keys).cast(),
                    ptr(&values).cast(),
                    x,
                    hi,
                    lo,
                    x,
                    n as u32,
                    0,
                    padded as u32,
                    HEADS,
                    HEADS,
                    1,
                    3 * HEADS * HEAD,
                    1.0 / (HEAD as f32).sqrt(),
                )?;
                product(n, &layer.out, hi, x, ADD)?;
                norm(&layer.norm)?;
                product(n, &layer.gate, hi, x, GATE)?;
                product(n, &layer.down, gated.0, x, ADD)?;
            }
            self.gpu
                .normalize_patches(s, grid(n, BLOCK), x, ptr(&self.last), cols as u32, hi)?;
            product(cells, &self.merger, hi, x, STORE)?;
            self.gpu
                .adapter(s, grid(cells * WIDTH / BLOCK as usize, BLOCK), x, hi, 0)?;
            product(cells, &self.input, hi, x, STORE)?;
            self.gpu
                .adapter(s, grid(cells * TEXT / BLOCK as usize, BLOCK), x, hi, 1)?;
            product(cells, &self.output, hi, ptr(&output), STORE)?;
        }
        Ok(output)
    }
}

pub fn write_rows(mut args: impl Iterator<Item = String>) -> Res<()> {
    let usage = "--image-rows MODEL IMAGE OUTPUT [IMAGE OUTPUT ...]";
    let path = args.next().ok_or(usage)?;
    let args: Vec<_> = args.collect();
    if args.is_empty() || args.len() % 2 != 0 {
        return Err(usage.into());
    }
    let source = source::open(Path::new(&path))?;
    let d = Device::open(1e-5, 1)?;
    let encoder = Encoder::load(&d, source.as_ref())?;
    d.now().synchronize()?;
    for pair in args.chunks_exact(2) {
        let start = std::time::Instant::now();
        let image = picture::prepare(&std::fs::read(&pair[0])?)?;
        let ready = start.elapsed();
        let rows = encoder.encode(&d, &image)?.to_host_vec(d.now())?;
        eprintln!(
            "{} rows, prepare {:?}, encode {:?}",
            rows.len() / TEXT,
            ready,
            start.elapsed() - ready
        );
        let mut out = BufWriter::new(std::fs::File::create_new(&pair[1])?);
        for value in rows {
            out.write_all(&value.to_le_bytes())?;
        }
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn axes_interleave_even_and_odd_frequencies() {
        let width = HEAD as usize;
        let angles = angles(5, 3);
        for (cell, row) in angles.chunks_exact(width).enumerate() {
            for (index, pair) in row.chunks_exact(2).enumerate() {
                let axis = index / (width / 4);
                let degree = 2 * (index % (width / 4)) + axis;
                let rate = 10000.0f64.powf(-(degree as f64) / (width / 2) as f64) as f32;
                let a = [cell / 5, cell % 5][axis] as f32 * rate;
                assert!((pair[0] - a.cos()).abs() < 1e-6);
                assert!((pair[1] - a.sin()).abs() < 1e-6);
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA and TW_VISION_PACK"]
    fn image_rows_stay_in_their_slot_across_cuts() -> Res<()> {
        let path = std::env::var("TW_VISION_PACK")?;
        let source = source::open(Path::new(&path))?;
        let device = Device::open(1e-5, 1)?;
        let mut images = Images::load(&device, source.as_ref(), 2)?;
        let plan = picture::plan(56, 28)?;
        let make = |start, value| picture::Placed {
            start,
            picture: picture::Picture {
                plan,
                values: vec![value; 56 * 28 * 3],
                digest: [0; 32],
            }
            .into(),
        };
        let pair = [make(15, 0.5), make(18, -0.5)];
        for image in &pair {
            images.place(&device, 0, image)?;
        }
        images.place(&device, 1, &pair[1])?;
        let read = |images: &Images, slot, pos, count| -> Res<Vec<f32>> {
            let out = device.zeroed(count * TEXT)?;
            images.insert(&device, slot, &out, pos, count)?;
            Ok(out.to_host_vec(device.now())?)
        };
        let rows = read(&images, 0, 15, 6)?;
        let other = read(&images, 1, 15, 6)?;
        assert!(rows.iter().all(|x| x.is_finite()));
        assert_ne!(rows[..TEXT], rows[3 * TEXT..4 * TEXT]);
        assert_eq!(rows[3 * TEXT..], other[3 * TEXT..]);
        assert!(other[..3 * TEXT].iter().all(|&x| x == 0.));
        assert!(rows[2 * TEXT..3 * TEXT].iter().all(|&x| x == 0.));
        assert!(rows[5 * TEXT..].iter().all(|&x| x == 0.));
        assert_eq!(read(&images, 0, 16, 5)?, rows[TEXT..]);
        images.clear(0);
        assert!(read(&images, 0, 15, 6)?.iter().all(|&x| x == 0.));
        assert_eq!(read(&images, 1, 15, 6)?, other);
        Ok(())
    }

    #[test]
    fn separate_axes_rotate_different_pairs() {
        let a = angles(2, 2);
        assert_eq!(&a[128..130], &[1., 0.]);
        assert_eq!(&a[256 + 64..256 + 66], &[1., 0.]);
        assert_eq!(a[257], 1f32.sin());
        assert!(a[128 + 65] > 0.);
    }
}
