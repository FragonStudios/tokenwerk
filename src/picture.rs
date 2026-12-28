use base64::Engine as _;
use image::{DynamicImage, ImageFormat, ImageReader, Limits};
use std::io::Cursor;

pub mod qwen;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Format {
    Mistral,
    Qwen,
}

impl Format {
    pub fn controls(self) -> &'static [&'static str] {
        match self {
            Self::Mistral => &[IMG, IMG_BREAK, IMG_END],
            Self::Qwen => &[qwen::START, qwen::PAD, qwen::END],
        }
    }
}

pub const ACTIVE_IMAGES: usize = 8;
pub const PATCH: u32 = 14;
pub const MERGE: u32 = 2;
pub const CELL: u32 = PATCH * MERGE;
pub const MAX_SIDE: u32 = 1540;
pub const MAX_PIXELS: u64 = 16_777_216;
pub const IMG: &str = "[IMG]";
pub const IMG_BREAK: &str = "[IMG_BREAK]";
pub const IMG_END: &str = "[IMG_END]";

const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Plan {
    pub format: Format,
    pub width: u32,
    pub height: u32,
    pub cells_x: u32,
    pub cells_y: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    pub digest: [u8; 32],
    pub plan: Plan,
    pub values: Vec<f32>,
}

pub struct Placed {
    pub start: usize,
    pub picture: std::sync::Arc<Picture>,
}

impl Plan {
    pub fn tokens(self) -> usize {
        let cells = self.cells_x as usize * self.cells_y as usize;
        cells
            + match self.format {
                Format::Mistral => self.cells_y as usize,
                Format::Qwen => 2,
            }
    }

    pub fn spans(
        self,
        start: usize,
        pos: usize,
        count: usize,
    ) -> impl Iterator<Item = (usize, usize, usize)> {
        let (first, cols, rows) = match self.format {
            Format::Mistral => (start, self.cells_x as usize, self.cells_y as usize),
            Format::Qwen => (start + 1, self.tokens() - 2, 1),
        };
        (0..rows).filter_map(move |row| {
            let first = first + row * (cols + 1);
            let left = pos.max(first);
            let right = (pos + count).min(first + cols);
            (left < right).then(|| (row * cols + (left - first), left - pos, right - left))
        })
    }
}

impl Picture {
    pub fn markers(&self) -> Vec<&'static str> {
        if self.plan.format == Format::Qwen {
            let mut out = vec![qwen::PAD; self.plan.tokens()];
            out[0] = qwen::START;
            *out.last_mut().unwrap() = qwen::END;
            return out;
        }
        let rows = self.plan.cells_y as usize;
        let columns = self.plan.cells_x as usize;
        let mut out = Vec::with_capacity(self.plan.tokens());
        for row in 0..rows {
            for _ in 0..columns {
                out.push(IMG);
            }
            out.push(if row + 1 == rows { IMG_END } else { IMG_BREAK });
        }
        out
    }
}

struct Tap {
    indices: [usize; 4],
    weights: [f64; 4],
}

fn kernel(value: f64) -> f64 {
    let x = value.abs();
    let a = -0.75;
    if x <= 1.0 {
        (a + 2.0) * x * x * x - (a + 3.0) * x * x + 1.0
    } else if x < 2.0 {
        a * x * x * x - 5.0 * a * x * x + 8.0 * a * x - 4.0 * a
    } else {
        0.0
    }
}

fn taps(input: u32, output: u32) -> Vec<Tap> {
    let scale = f64::from(input) / f64::from(output);
    (0..output)
        .map(|at| {
            let center = (f64::from(at) + 0.5) * scale - 0.5;
            let base = center.floor() as i64;
            let mut indices = [0; 4];
            let mut weights = [0.0; 4];
            for (offset, weight) in weights.iter_mut().enumerate() {
                let source = base + offset as i64 - 1;
                indices[offset] = source.clamp(0, i64::from(input) - 1) as usize;
                *weight = kernel(center - source as f64);
            }
            let sum = weights.iter().sum::<f64>();
            for weight in &mut weights {
                *weight /= sum;
            }
            Tap { indices, weights }
        })
        .collect()
}

fn dimensions(bytes: &[u8]) -> Result<(u32, u32, ImageFormat), String> {
    if bytes.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10]) {
        if bytes.len() < 24 || bytes[8..12] != [0, 0, 0, 13] || &bytes[12..16] != b"IHDR" {
            return Err("broken PNG header".into());
        }
        let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        return Ok((width, height, ImageFormat::Png));
    }
    if bytes.starts_with(&[0xFF, 0xD8]) {
        let (w, h) = ImageReader::with_format(Cursor::new(bytes), ImageFormat::Jpeg)
            .into_dimensions()
            .map_err(|e| e.to_string())?;
        return Ok((w, h, ImageFormat::Jpeg));
    }
    Err("unsupported image format".into())
}

fn decode(bytes: &[u8]) -> Result<DynamicImage, String> {
    let (width, height, format) = dimensions(bytes)?;
    if width == 0 || height == 0 {
        return Err("image dimensions must be nonzero".into());
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_PIXELS {
        return Err("image pixel limit exceeded".into());
    }
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_PIXELS as u32);
    limits.max_image_height = Some(MAX_PIXELS as u32);
    limits.max_alloc = Some(MAX_PIXELS * 8);
    let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
    reader.limits(limits);
    reader.decode().map_err(|error| error.to_string())
}

pub fn plan(width: u32, height: u32) -> Result<Plan, String> {
    if width == 0 || height == 0 {
        return Err("image dimensions must be nonzero".into());
    }
    let ratio = (f64::from(width.max(height)) / f64::from(MAX_SIDE)).max(1.0);
    let cells = |value: u32| {
        ((f64::from(value) / ratio).round_ties_even() as u32)
            .max(1)
            .div_ceil(CELL)
    };
    let cells_x = cells(width);
    let cells_y = cells(height);
    Ok(Plan {
        format: Format::Mistral,
        width: cells_x * CELL,
        height: cells_y * CELL,
        cells_x,
        cells_y,
    })
}

fn rgb(image: DynamicImage) -> image::RgbImage {
    if image.color().has_alpha() {
        let (width, height) = (image.width(), image.height());
        let mut pixels = image.into_rgba8().into_raw();
        for i in 0..pixels.len() / 4 {
            let alpha = u32::from(pixels[4 * i + 3]);
            for c in 0..3 {
                let v = u32::from(pixels[4 * i + c]);
                pixels[3 * i + c] = (255 - ((255 - v) * alpha + 127) / 255) as u8;
            }
        }
        pixels.truncate(pixels.len() / 4 * 3);
        image::RgbImage::from_raw(width, height, pixels).unwrap()
    } else {
        image.into_rgb8()
    }
}

fn resize(image: DynamicImage, plan: Plan) -> Vec<f32> {
    let (width, height) = (image.width(), image.height());
    let raw = rgb(image).into_raw();
    let normalize = |v: f32, c: usize| (v / 255.0 - MEAN[c]) / STD[c];
    if (width, height) == (plan.width, plan.height) {
        return raw
            .iter()
            .enumerate()
            .map(|(i, &v)| normalize(v as f32, i % 3))
            .collect();
    }
    let xs = taps(width, plan.width);
    let ys = taps(height, plan.height);
    let mut values = Vec::with_capacity(xs.len() * ys.len() * 3);
    let mut cache = std::array::from_fn::<_, 4, _>(|_| (usize::MAX, vec![[0.0f64; 3]; xs.len()]));
    for y in ys {
        for row in y.indices {
            let (cached, line) = &mut cache[row % 4];
            if *cached == row {
                continue;
            }
            *cached = row;
            for (dst, x) in line.iter_mut().zip(&xs) {
                *dst = [0.0; 3];
                for (col, w) in x.indices.into_iter().zip(x.weights) {
                    let at = (row * width as usize + col) * 3;
                    for c in 0..3 {
                        dst[c] += f64::from(raw[at + c]) * w;
                    }
                }
            }
        }
        for x in 0..xs.len() {
            for c in 0..3 {
                let v: f64 = y
                    .indices
                    .iter()
                    .zip(y.weights)
                    .map(|(row, w)| cache[row % 4].1[x][c] * w)
                    .sum();
                values.push(normalize(v as f32, c));
            }
        }
    }
    values
}

pub fn prepare(bytes: &[u8]) -> Result<Picture, String> {
    let image = decode(bytes)?;
    let plan = plan(image.width(), image.height())?;
    let values = resize(image, plan);
    Ok(Picture::new(bytes, plan, values))
}

impl Picture {
    fn new(bytes: &[u8], plan: Plan, values: Vec<f32>) -> Self {
        use sha2::{Digest, Sha256};
        Self {
            plan,
            values,
            digest: Sha256::digest(bytes).into(),
        }
    }
}

pub fn from_data_url(url: &str, format: Format) -> Result<Picture, String> {
    let rest = url
        .strip_prefix("data:image/")
        .ok_or("only data image URLs are supported")?;
    let (_, data) = rest
        .split_once(";base64,")
        .ok_or("image data must use base64")?;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data)
        .map_err(|error| format!("invalid image base64: {error}"))?;
    match format {
        Format::Mistral => prepare(&bytes),
        Format::Qwen => qwen::prepare(&bytes),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    fn encoded(image: &DynamicImage, format: ImageFormat) -> Vec<u8> {
        let mut bytes = Cursor::new(Vec::new());
        image.write_to(&mut bytes, format).unwrap();
        bytes.into_inner()
    }

    #[test]
    fn partial_cells_are_kept() {
        for (w, h, x, y) in [(255, 173, 10, 7), (347, 98, 13, 4), (3080, 57, 55, 1)] {
            let p = plan(w, h).unwrap();
            assert_eq!((p.cells_x, p.cells_y), (x, y));
        }
    }

    #[test]
    fn transparent_pixels_are_composited_over_white() {
        let source = DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
            1,
            1,
            image::Rgba([1, 2, 3, 0]),
        ));
        let white = DynamicImage::ImageRgb8(RgbImage::from_pixel(1, 1, Rgb([255; 3])));
        let p = plan(1, 1).unwrap();
        assert_eq!(resize(source, p), resize(white, p));
    }

    #[test]
    fn cells_follow_the_grid() {
        let plan = plan(448, 336).unwrap();
        assert_eq!((plan.cells_x, plan.cells_y), (16, 12));
        assert_eq!((plan.width, plan.height), (448, 336));
    }

    #[test]
    fn large_images_stay_within_the_limit() {
        let plan = plan(4000, 3000).unwrap();
        assert!(plan.width <= MAX_SIDE);
        assert!(plan.height <= MAX_SIDE);
        assert_eq!(plan.width % CELL, 0);
        assert_eq!(plan.height % CELL, 0);
    }

    #[test]
    fn pixel_limit_is_checked_from_the_header() {
        let mut bytes = vec![0; 24];
        bytes[..8].copy_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
        bytes[8..12].copy_from_slice(&13u32.to_be_bytes());
        bytes[12..16].copy_from_slice(b"IHDR");
        bytes[16..20].copy_from_slice(&5000u32.to_be_bytes());
        bytes[20..24].copy_from_slice(&5000u32.to_be_bytes());
        let error = prepare(&bytes).unwrap_err();
        assert!(error.contains("pixel limit"));
    }

    #[test]
    fn one_pixel_is_prepared() {
        let source = DynamicImage::ImageRgb8(RgbImage::from_pixel(1, 1, Rgb([12, 34, 56])));
        let picture = prepare(&encoded(&source, ImageFormat::Png)).unwrap();
        assert_eq!((picture.plan.cells_x, picture.plan.cells_y), (1, 1));
        assert_eq!(picture.values.len(), 28 * 28 * 3);
    }

    #[test]
    fn png_and_jpeg_are_decoded() {
        for format in [ImageFormat::Png, ImageFormat::Jpeg] {
            let source = DynamicImage::ImageRgb8(RgbImage::from_pixel(32, 28, Rgb([20, 40, 60])));
            let picture = prepare(&encoded(&source, format)).unwrap();
            assert_eq!(picture.values.len(), 56 * 28 * 3);
        }
    }

    #[test]
    fn bicubic_kernel_has_the_requested_shape() {
        assert_eq!(kernel(0.0), 1.0);
        assert_eq!(kernel(1.0), 0.0);
        assert_eq!(kernel(2.0), 0.0);
        assert!(kernel(0.5) > 0.0);
        assert!(kernel(1.5) < 0.0);
    }

    #[test]
    fn rows_skip_controls_across_read_boundaries() {
        let p = plan(84, 56).unwrap();
        assert_eq!(p.spans(8, 0, 10).collect::<Vec<_>>(), [(0, 8, 2)]);
        assert_eq!(
            p.spans(8, 10, 5).collect::<Vec<_>>(),
            [(2, 0, 1), (3, 2, 3)]
        );
        assert_eq!(p.spans(8, 11, 1).count(), 0);
        assert_eq!(p.spans(8, 15, 4).count(), 0);
    }

    #[test]
    fn markers_follow_the_rows() {
        let picture = Picture {
            digest: [0; 32],
            plan: plan(56, 56).unwrap(),
            values: Vec::new(),
        };
        assert_eq!(picture.markers(), [IMG, IMG, IMG_BREAK, IMG, IMG, IMG_END]);
    }

    #[test]
    fn data_urls_are_decoded_and_remote_urls_are_rejected() {
        let source = DynamicImage::ImageRgb8(RgbImage::from_pixel(28, 28, Rgb([20, 40, 60])));
        let bytes = encoded(&source, ImageFormat::Png);
        let encoded = base64::engine::general_purpose::STANDARD.encode(bytes);
        let picture =
            from_data_url(&format!("data:image/png;base64,{encoded}"), Format::Mistral).unwrap();
        assert_eq!((picture.plan.cells_x, picture.plan.cells_y), (1, 1));
        assert!(from_data_url("https://example.com/image.png", Format::Mistral).is_err());
    }

    #[test]
    fn broken_input_is_an_error() {
        assert!(prepare(&[0, 1, 2, 3]).is_err());
        let source = DynamicImage::ImageRgb8(RgbImage::from_pixel(32, 28, Rgb([20, 40, 60])));
        let bytes = encoded(&source, ImageFormat::Png);
        assert!(prepare(&bytes[..bytes.len() / 2]).is_err());
    }

    #[test]
    fn solid_color_survives_resizing() {
        let source = DynamicImage::ImageRgb8(RgbImage::from_pixel(400, 300, Rgb([17, 83, 201])));
        let picture = prepare(&encoded(&source, ImageFormat::Png)).unwrap();
        let first = [picture.values[0], picture.values[1], picture.values[2]];
        assert!(picture.values.chunks_exact(3).all(|pixel| pixel == &first));
    }
}
