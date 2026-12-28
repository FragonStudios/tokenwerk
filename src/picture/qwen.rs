use super::{Format, Picture, Plan, decode, rgb};
use image::imageops::{FilterType, resize};

pub const START: &str = "<|vision_start|>";
pub const PAD: &str = "<|image_pad|>";
pub const END: &str = "<|vision_end|>";
pub const MAX_CELLS: u32 = 1024;
const MIN_CELLS: u32 = 64;
const PATCH: u32 = 16;
const CELL: u32 = PATCH * 2;

fn plan(width: u32, height: u32) -> Result<Plan, String> {
    if width.min(height) == 0 || f64::from(width.max(height)) / f64::from(width.min(height)) > 200.0
    {
        return Err("unsupported image aspect ratio".into());
    }
    let w = f64::from(width) / f64::from(CELL);
    let h = f64::from(height) / f64::from(CELL);
    let mut x = (w.round_ties_even() as u32).max(1);
    let mut y = (h.round_ties_even() as u32).max(1);
    if x * y > MAX_CELLS {
        let scale = (w * h / f64::from(MAX_CELLS)).sqrt();
        x = (w / scale).floor() as u32;
        y = (h / scale).floor() as u32;
    } else if x * y < MIN_CELLS {
        let scale = (f64::from(MIN_CELLS) / (w * h)).sqrt();
        x = (w * scale).ceil() as u32;
        y = (h * scale).ceil() as u32;
    }
    Ok(Plan {
        format: Format::Qwen,
        width: x * CELL,
        height: y * CELL,
        cells_x: x,
        cells_y: y,
    })
}

pub fn prepare(bytes: &[u8]) -> Result<Picture, String> {
    let image = decode(bytes)?;
    let plan = plan(image.width(), image.height())?;
    let source = rgb(image);
    let image = if source.dimensions() == (plan.width, plan.height) {
        source
    } else {
        resize(&source, plan.width, plan.height, FilterType::CatmullRom)
    };
    let mut values = Vec::with_capacity((6 * plan.width * plan.height) as usize);
    for row in 0..plan.cells_y {
        for col in 0..plan.cells_x {
            for (dx, dy) in [(0, 0), (PATCH, 0), (0, PATCH), (PATCH, PATCH)] {
                let left = col * CELL + dx;
                let top = row * CELL + dy;
                for channel in 0..3 {
                    let first = values.len();
                    for y in top..top + PATCH {
                        for x in left..left + PATCH {
                            values.push(f32::from(image[(x, y)][channel]) / 127.5 - 1.0);
                        }
                    }
                    values.extend_from_within(first..);
                }
            }
        }
    }
    Ok(Picture::new(bytes, plan, values))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_rounds_to_cells_and_bounds_the_grid() {
        for (w, h, x, y) in [
            (1, 1, 8, 8),
            (256, 272, 8, 8),
            (304, 256, 10, 8),
            (4096, 4096, 32, 32),
            (2048, 512, 64, 16),
        ] {
            let grid = plan(w, h).unwrap();
            assert_eq!((grid.cells_x, grid.cells_y), (x, y));
        }
        assert!(plan(201, 1).is_err());
    }

    #[test]
    fn image_cells_group_four_patches_and_duplicate_each_channel() {
        let image = image::RgbImage::from_fn(256, 256, |x, y| image::Rgb([x as u8, y as u8, 255]));
        let mut bytes = std::io::Cursor::new(Vec::new());
        image.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
        let picture = prepare(bytes.get_ref()).unwrap();
        assert_eq!(picture.values.len(), 6 * 256 * 256);
        for (i, patch) in picture.values.chunks_exact(1536).enumerate() {
            let x = (i / 4 % 8) * 32 + i % 2 * 16;
            let y = (i / 32) * 32 + i / 2 % 2 * 16;
            for plane in patch.chunks_exact(512) {
                assert_eq!(plane[..256], plane[256..]);
            }
            assert_eq!(patch[15], (x + 15) as f32 / 127.5 - 1.0);
            assert_eq!(patch[512 + 16], (y + 1) as f32 / 127.5 - 1.0);
            assert_eq!(patch[1024], 1.0);
        }
        assert_eq!(picture.plan.spans(3, 0, 9).collect::<Vec<_>>(), [(0, 4, 5)]);
        assert_eq!(
            picture.plan.spans(3, 66, 4).collect::<Vec<_>>(),
            [(62, 0, 2)]
        );
        assert_eq!(picture.plan.spans(3, 68, 1).count(), 0);
    }
}
