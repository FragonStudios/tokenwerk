use super::{Decoder, DeviceBuffer, Layer, Res, Row, projection, ptr};

pub(super) struct Draft {
    pub layer: Layer,
    pub projection: projection::Projection,
    pub norm: DeviceBuffer<f32>,
    pub previous: DeviceBuffer<f32>,
}

impl Decoder {
    fn project(&mut self, tokens: &[u32], rows: &[Row], images: bool) -> Res<()> {
        self.embed_rows(tokens, rows, images, 1)?;
        let d = &self.device;
        let draft = self.mtp.as_ref().ok_or("no prediction layer")?;
        let n = rows.len();
        let hidden = ptr(&self.work.hidden);
        draft
            .projection
            .apply(d, n, hidden, ptr(&self.work.wide), hidden, &self.scratch)?;
        self.work.apply(d, &draft.layer.block, n, || {
            self.mix(&draft.layer, rows, true)
        })
    }

    fn draft_rows(&mut self, tokens: &[u32], rows: &[Row], images: bool) -> Res<()> {
        let draft = self.mtp.as_ref().ok_or("no prediction layer")?;
        self.scratch.normalize(
            &self.device,
            rows.len(),
            &self.norm,
            ptr(&draft.previous),
            ptr(&self.work.wide),
        )?;
        self.project(tokens, rows, images)
    }

    pub(super) fn propose(&mut self, requests: &[(usize, u32)]) -> Res<Vec<(u32, f32)>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let draft = self.mtp.as_ref().ok_or("no prediction layer")?;
        let width = self.cfg.hidden;
        let mut ids = Vec::with_capacity(requests.len());
        let mut rows = Vec::with_capacity(requests.len());
        for (i, &(slot, token)) in requests.iter().enumerate() {
            let s = &self.slots[slot];
            let tail = s.tail.as_ref().ok_or("missing target output")?;
            self.device.copy(
                ptr(tail),
                ptr(&draft.previous).wrapping_add(i * width),
                width,
            )?;
            ids.push(token);
            rows.push(Row::at(slot, s.position - 1));
        }
        self.draft_rows(&ids, &rows, false)?;
        let draft = self.mtp.as_ref().ok_or("no prediction layer")?;
        let found = projection::predict(
            &self.device,
            &self.head,
            &draft.norm,
            ptr(&self.work.hidden),
            rows.len(),
            &self.scratch,
        )?;
        for &(slot, token) in requests {
            self.slots[slot].guessed = Some(token);
        }
        Ok(found)
    }

    fn track(
        &mut self,
        tokens: &[u32],
        rows: &[Row],
        confirmed: &[(usize, usize)],
        images: bool,
    ) -> Res<()> {
        let Some(draft) = &self.mtp else {
            return Ok(());
        };
        let mut ids = Vec::new();
        let mut shifted = Vec::new();
        let width = self.cfg.hidden;
        for &(start, len) in confirmed {
            let first = rows[start];
            let s = &self.slots[first.slot];
            if !s.tracking {
                continue;
            }
            let tail = s.tail.as_ref().ok_or("missing target output")?;
            let skip = first.pos == 0 || s.guessed == Some(tokens[start]);
            let dest = ptr(&draft.previous).wrapping_add(width * ids.len());
            if !skip {
                self.device.copy(ptr(tail), dest, width)?;
            }
            let src = ptr(&self.rows).wrapping_add(width * start);
            if len > 1 {
                self.device.copy(
                    src,
                    dest.wrapping_add(width * usize::from(!skip)),
                    (len - 1) * width,
                )?;
            }
            self.device
                .copy(src.wrapping_add((len - 1) * width), ptr(tail), width)?;
            let range = start + usize::from(skip)..start + len;
            ids.extend_from_slice(&tokens[range.clone()]);
            shifted.extend(rows[range].iter().map(|r| Row::at(r.slot, r.pos - 1)));
        }
        if !ids.is_empty() {
            self.draft_rows(&ids, &shifted, images)?;
        }
        Ok(())
    }

    pub(super) fn advance(
        &mut self,
        tokens: &[u32],
        rows: &[Row],
        confirmed: &[(usize, usize)],
        images: bool,
    ) -> Res<()> {
        self.track(tokens, rows, confirmed, images)?;
        for &(start, len) in confirmed {
            let Row { slot, pos, trial } = rows[start + len - 1];
            if trial {
                for layer in &mut self.layers {
                    if let super::Mixer::Linear { state, trial, .. } = &mut layer.mixer {
                        std::mem::swap(&mut state[slot], &mut trial[slot]);
                    }
                }
            }
            let s = &mut self.slots[slot];
            s.guessed = None;
            s.next = None;
            s.position = pos + 1;
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires CUDA, TW_MTP_PACK and TW_MTP_GOLD"]
fn mtp_matches_reference() -> Res<()> {
    let path = std::path::PathBuf::from(std::env::var("TW_MTP_PACK")?);
    let source = crate::source::open(&path)?;
    let crate::models::Recipe::Hybrid(cfg) = source.recipe()? else {
        return Err("expected a hybrid checkpoint".into());
    };
    let mut m = Decoder::load(cfg, source.as_ref(), 256, 1)?;
    let gold = std::path::PathBuf::from(std::env::var("TW_MTP_GOLD")?);
    let floats = |file: &str| -> Res<Vec<f32>> {
        let bytes = std::fs::read(gold.join(file))?;
        assert!(bytes.len().is_multiple_of(4));
        Ok(bytes
            .chunks_exact(4)
            .map(|s| f32::from_le_bytes(s.try_into().unwrap()))
            .collect())
    };
    let input = floats("hidden.bin")?;
    let logits = floats("logits.bin")?;
    let ids = [480, 350, 261, 198, 33, 275, 83, 68];
    let rows: Vec<_> = (0..ids.len()).map(|pos| Row::at(0, pos)).collect();
    let (width, vocab) = (m.cfg.hidden, m.cfg.vocab);
    assert_eq!(input.len(), width * rows.len());
    assert_eq!(logits.len(), vocab * rows.len());
    let previous = m.device.vector(&input)?;
    m.device
        .copy(ptr(&previous), ptr(&m.work.wide), input.len())?;
    m.project(&ids, &rows, false)?;
    let d = &m.device;
    let norm = &m.mtp.as_ref().ok_or("no prediction layer")?.norm;
    let hidden = ptr(&m.work.hidden);
    let picks = projection::predict(d, &m.head, norm, hidden, rows.len(), &m.scratch)?;
    for (i, want) in logits.chunks_exact(vocab).enumerate() {
        let best = want
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let token = d.greedy(&m.head, hidden.wrapping_add(i * width), Some(norm))?;
        let scores = d.logits.to_host_vec(d.now())?;
        let got = &scores[..vocab];
        let dot = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| x as f64 * y as f64)
                .sum::<f64>()
        };
        let cosine = dot(want, got) / (dot(want, want) * dot(got, got)).sqrt();
        let probability = 1.0 / want.iter().map(|x| (x - want[best]).exp()).sum::<f32>();
        println!(
            "MTP row {i} cosine {cosine:.8} token {token}/{best} confidence {:.6}/{probability:.6}",
            picks[i].1
        );
        assert!(cosine > 0.995);
        assert_eq!((token, picks[i].0), (best as u32, best as u32));
        assert!((picks[i].1 - probability).abs() < 0.01);
    }
    Ok(())
}
