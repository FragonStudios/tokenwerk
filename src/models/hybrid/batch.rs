use super::{Beat, CHUNK, Decoder, Model, Res, Row, check_tokens, projection, ptr};
use crate::models::accepted;

struct Window {
    slot: usize,
    first: u32,
    proposal: Option<(u32, f32)>,
}

impl Decoder {
    pub(super) fn embed_rows(
        &mut self,
        tokens: &[u32],
        rows: &[Row],
        images: bool,
        offset: usize,
    ) -> Res<()> {
        if tokens.is_empty() || tokens.len() != rows.len() || rows.len() > CHUNK {
            return Err("invalid decoder batch".into());
        }
        let d = &self.device;
        d.put_ids(&mut self.ids, tokens)?;
        d.embed(
            &self.embed,
            ptr(&self.ids),
            rows.len(),
            ptr(&self.work.hidden),
        )?;
        if images && self.encoder.is_some() {
            let first = rows[0];
            self.slots[first.slot].images.insert(
                d,
                &self.work.hidden,
                first.pos + offset,
                rows.len(),
            )?;
        }
        Ok(())
    }

    pub(super) fn run(&mut self, tokens: &[u32], rows: &[Row], prefill: bool) -> Res<()> {
        self.available = 0;
        for r in rows {
            let slot = &mut self.slots[r.slot];
            slot.used = slot.used.max(r.pos + 1);
        }
        self.embed_rows(tokens, rows, prefill, 0)?;
        for layer in &self.layers {
            let mix = || self.mix(layer, rows, prefill);
            if prefill {
                self.work
                    .apply(&self.device, &layer.block, rows.len(), mix)?;
            } else {
                self.work
                    .vectors(&self.device, &layer.block, rows.len(), mix)?;
            }
        }
        std::mem::swap(&mut self.rows, &mut self.work.hidden);
        Ok(())
    }

    fn verify(&mut self, windows: &[Window]) -> Res<Vec<Vec<u32>>> {
        let mut rows = Vec::with_capacity(windows.len() * 2);
        let mut tokens = Vec::with_capacity(windows.len() * 2);
        for w in windows {
            let pos = self.slots[w.slot].position;
            rows.push(Row::at(w.slot, pos));
            tokens.push(w.first);
            if let Some((id, _)) = w.proposal {
                rows.push(Row {
                    slot: w.slot,
                    pos: pos + 1,
                    trial: true,
                });
                tokens.push(id);
            }
        }
        self.run(&tokens, &rows, false)?;
        let ids = if rows.len() == 1 {
            vec![
                self.device
                    .greedy(&self.head, ptr(&self.rows), Some(&self.norm))?,
            ]
        } else {
            projection::predict(
                &self.device,
                &self.head,
                &self.norm,
                ptr(&self.rows),
                rows.len(),
                &self.scratch,
            )?
            .into_iter()
            .map(|(id, _)| id)
            .collect()
        };
        let mut start = 0;
        let mut confirmed = Vec::with_capacity(windows.len());
        let mut results = Vec::with_capacity(windows.len());
        for w in windows {
            let proposals = w.proposal.as_slice();
            let end = start + 1 + proposals.len();
            let words = accepted(proposals, &ids[start..end], self.cfg.vocab)?;
            confirmed.push((start, words.len()));
            results.push(words);
            start = end;
        }
        self.advance(&tokens, &rows, &confirmed, false)?;
        for (w, words) in windows.iter().zip(&results) {
            self.slots[w.slot].next = words.last().copied();
        }
        if windows.len() == 1 {
            self.available = results[0].len();
        }
        Ok(results)
    }

    pub(super) fn verify_one(&mut self, window: &[u32], pos: usize) -> Res<Vec<u32>> {
        let slot = self.active;
        let s = &self.slots[slot];
        if pos != s.position || s.pending.is_some() {
            return Err("unexpected verification position".into());
        }
        check_tokens(
            window,
            pos,
            1 + self.most_guesses(pos),
            self.context,
            self.cfg.vocab,
        )?;
        let input = Window {
            slot,
            first: window[0],
            proposal: window.get(1).map(|&id| (id, 1.0)),
        };
        Ok(self.verify(&[input])?.remove(0))
    }

    pub(super) fn parallel(&mut self, slots: &[usize]) -> Res<Vec<Res<Vec<u32>>>> {
        self.last = Beat::default();
        let mut candidates = Vec::new();
        let mut inputs = Vec::new();
        let mut results = Vec::with_capacity(slots.len());
        for (i, &slot) in slots.iter().enumerate() {
            let Some(s) = self.slots.get(slot) else {
                results.push(Err("unknown hybrid slot".into()));
                continue;
            };
            if slots[..i].contains(&slot) {
                return Err("duplicate hybrid slot".into());
            }
            let Some(first) = s.next else {
                results.push(Err("nothing to go on".into()));
                continue;
            };
            if s.position >= self.context {
                results.push(Err("hybrid context full".into()));
                continue;
            }
            if self.crowd.most > 0 && s.tracking && self.most_guesses(s.position) > 0 {
                candidates.push((slot, first));
            }
            inputs.push((
                i,
                Window {
                    slot,
                    first,
                    proposal: None,
                },
            ));
            results.push(Ok(Vec::new()));
        }
        if inputs.is_empty() {
            return Ok(results);
        }
        let suggestions = self.propose(&candidates)?;
        let mut by_slot = [None; super::config::SLOTS];
        for ((slot, _), prediction) in candidates.iter().zip(suggestions) {
            if prediction.1 >= self.crowd.keep {
                by_slot[*slot] = Some(prediction);
            }
        }
        let (indices, windows): (Vec<_>, Vec<_>) = inputs
            .into_iter()
            .map(|(i, mut w)| {
                w.proposal = by_slot[w.slot];
                (i, w)
            })
            .unzip();
        self.last.drafted = candidates.len();
        self.last.rows = windows.len() + windows.iter().filter(|w| w.proposal.is_some()).count();
        for (index, words) in indices.into_iter().zip(self.verify(&windows)?) {
            results[index] = Ok(words);
        }
        Ok(results)
    }
}
