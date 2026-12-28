use super::*;
use std::path::Path;

#[test]
fn patch_grid_requires_complete_cells_and_matching_data() {
    for (cols, rows, len) in [
        (0, 2, 0),
        (1, 4, 4 * PIXELS),
        (4, 3, 12 * PIXELS),
        (2, 2, 4 * PIXELS - 1),
        (66, 64, 66 * 64 * PIXELS),
        (usize::MAX - 1, 2, 0),
    ] {
        assert!(patch_count(cols, rows, len).is_err());
    }
    assert_eq!(patch_count(2, 2, 4 * PIXELS).unwrap(), 4);
    assert_eq!(patch_count(64, 64, 4096 * PIXELS).unwrap(), 4096);
}

#[test]
fn rectangular_grid_keeps_cell_order_and_rotates_both_axes() {
    let table = coordinates(4, 6);
    assert_eq!(table.len(), 24 * COORDS);
    let at = |i: usize| &table[i * COORDS..(i + 1) * COORDS];
    assert_eq!(&at(0)[..3], &[0., 0., 0.]);
    assert_eq!(&at(23)[..3], &[(46 * SIDE + 46) as f32, 1., 1.]);
    for (i, y, x) in [
        (0, 0, 0),
        (1, 0, 1),
        (2, 1, 0),
        (3, 1, 1),
        (4, 0, 2),
        (8, 2, 0),
        (23, 5, 3),
    ] {
        let p = at(i);
        let (left, top) = (p[0] as usize % SIDE, p[0] as usize / SIDE);
        assert!((left as f32 + p[1] - x as f32 * 47. / 3.).abs() < 1e-5);
        assert!((top as f32 + p[2] - y as f32 * 47. / 5.).abs() < 1e-5);
        for (start, axis) in [(3, y), (3 + DIM / 2, x)] {
            let angle = axis as f32;
            assert!((p[start] - angle.cos()).abs() < 1e-6);
            assert!((p[start + 1] - angle.sin()).abs() < 1e-6);
            assert!((p[start + 19] - (angle / 100.).sin()).abs() < 1e-6);
        }
    }
}

#[test]
#[ignore = "requires CUDA, TW_QWEN_PACK and TW_QWEN_ROWS"]
fn qwen_vision_matches_reference() -> Res<()> {
    let path = std::env::var("TW_QWEN_PACK")?;
    let source = crate::source::open(Path::new(&path))?;
    source.check_vision()?;
    let d = Device::open(1e-6, 1)?;
    let model = Encoder::load(&d, source.as_ref())?;
    let patches: Vec<_> = (0..24 * PIXELS)
        .map(|i| (((i * 37 + (i / PIXELS) * 13) % 257) as f32 - 128.) / 128.)
        .collect();
    let actual = model.encode(&d, &patches, 4, 6)?.to_host_vec(d.now())?;
    compare(&actual, 6, "TW_QWEN_ROWS")?;
    if std::env::var_os("TW_QWEN_WHITE").is_some() {
        let mut bytes = std::io::Cursor::new(Vec::new());
        let image = image::RgbImage::from_pixel(256, 256, image::Rgb([255; 3]));
        image.write_to(&mut bytes, image::ImageFormat::Png)?;
        let picture = crate::picture::qwen::prepare(bytes.get_ref())?;
        let image = crate::models::images::Encoded {
            start: 0,
            plan: picture.plan,
            rows: model.encode(&d, &picture.values, 16, 16)?,
        };
        let hidden = d.zeroed::<f32>(66 * TEXT)?;
        image.insert(&d, &hidden, TEXT, 0, 66)?;
        let data = hidden.to_host_vec(d.now())?;
        assert!(
            data[..TEXT]
                .iter()
                .chain(&data[65 * TEXT..])
                .all(|v| *v == 0.0)
        );
        compare(&data[TEXT..65 * TEXT], 64, "TW_QWEN_WHITE")?;
    }
    Ok(())
}

fn compare(actual: &[f32], count: usize, name: &str) -> Res<()> {
    let reference = std::fs::read(std::env::var(name)?)?;
    assert_eq!(reference.len(), count * TEXT * size_of::<f32>());
    let expected: Vec<_> = reference
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(actual.len(), expected.len());
    assert!(actual.iter().all(|v| v.is_finite()));
    for (i, (a, b)) in actual
        .chunks_exact(TEXT)
        .zip(expected.chunks_exact(TEXT))
        .enumerate()
    {
        let dot = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| x as f64 * y as f64)
                .sum::<f64>()
        };
        let cosine = dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
        let error = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| (x as f64 - y as f64).powi(2))
            .sum::<f64>();
        let relative = (error / dot(b, b)).sqrt();
        eprintln!("{name} row {i} cosine {cosine:.6}, relative error {relative:.6}");
        assert!(cosine > 0.995 && relative < 0.1);
    }
    Ok(())
}
