mod batch;
pub mod chat;
mod config;
mod mtp;
mod slots;
use self::{mtp::Draft, slots::Slot};
use super::{
    Beat,
    projection::{self, Scratch},
};
use crate::rounds::{Guessing, Offer, Writing};
mod images;
mod load;
#[cfg(test)]
mod tests;
pub mod vision;

use super::block::{Block, Reading, Work};
use super::{Knob, Model, check_tokens};
use super::{gated_attention::Cache, recurrent::State};
use crate::device::{Device, Res, Weights, grid, ptr};
use crate::format::Brain;
use crate::kept::Holding;
use crate::kernels::{BLOCK, gated_attention, recurrent};
pub use config::Config;
use config::Kind;
use cuda_core::DeviceBuffer;

const CHUNK: usize = 128;

enum Mixer {
    Linear {
        state: Vec<State>,
        trial: Vec<State>,
        conv: DeviceBuffer<f32>,
        log: DeviceBuffer<f32>,
        bias: DeviceBuffer<f32>,
        norm: DeviceBuffer<f32>,
    },
    Full {
        cache: Vec<Cache>,
        query: DeviceBuffer<f32>,
        key: DeviceBuffer<f32>,
    },
}

struct Layer {
    block: Block,
    mixer: Mixer,
    tail: Option<Weights>,
}

#[derive(Clone, Copy)]
struct Row {
    slot: usize,
    pos: usize,
    trial: bool,
}
impl Row {
    fn at(slot: usize, pos: usize) -> Self {
        Self {
            slot,
            pos,
            trial: false,
        }
    }
}

pub struct Decoder {
    device: Device,
    cfg: Config,
    layers: Vec<Layer>,
    embed: Weights,
    head: Weights,
    norm: DeviceBuffer<f32>,
    rope: DeviceBuffer<f32>,
    encoder: Option<vision::Encoder>,
    mtp: Option<Draft>,
    scratch: Scratch,
    rows: DeviceBuffer<f32>,
    drafts: bool,
    crowd: Guessing,
    last: Beat,
    ids: DeviceBuffer<u32>,
    work: Work,
    delta: recurrent::gpu::LoadedModule,
    attention: gated_attention::gpu::LoadedModule,
    context: usize,
    active: usize,
    slots: Vec<Slot>,
    available: usize,
    chunk: Reading<CHUNK>,
}

impl Decoder {
    fn step(
        &self,
        mixer: &Mixer,
        row: Row,
        input: *mut f32,
        tail: Option<*mut f32>,
        out: *mut f32,
    ) -> Res<()> {
        let d = &self.device;
        let c = &self.cfg;
        let Row {
            slot,
            pos,
            trial: proposed,
        } = row;
        match mixer {
            Mixer::Full { cache, query, key } => {
                let rope = if self.encoder.is_some() {
                    self.slots[slot].images.rope(&self.rope, pos)?
                } else {
                    ptr(&self.rope).wrapping_add(pos * c.full.rotary)
                };
                cache[slot].step(
                    d,
                    &self.attention,
                    pos,
                    input,
                    ptr(query),
                    ptr(key),
                    rope,
                    c.eps,
                    out,
                )
            }
            Mixer::Linear {
                state,
                trial,
                conv,
                log,
                bias,
                norm,
            } => {
                let s = c.delta;
                let (z, a, b) = unsafe {
                    let z = input.add(s.channels());
                    let a = tail.unwrap_or_else(|| z.add(s.value_heads * s.value_width));
                    (z, a, a.add(s.value_heads))
                };
                let current = if proposed {
                    state[slot].copy_to(d, &trial[slot])?;
                    &trial[slot]
                } else {
                    &state[slot]
                };
                current.step(
                    d,
                    &self.delta,
                    pos,
                    input,
                    z,
                    a,
                    b,
                    ptr(conv),
                    ptr(log),
                    ptr(bias),
                    ptr(norm),
                    c.eps,
                    out,
                )
            }
        }
    }

    fn mix(&self, layer: &Layer, rows: &[Row], split: bool) -> Res<()> {
        let w = &self.work;
        let columns = layer.block.output.cols;
        let count = rows.len();
        let used = count * layer.block.qkv.rows;
        let after = ptr(&w.wide).wrapping_add(used);
        if let Some(weights) = &layer.tail {
            if used + count * weights.rows > w.wide.len() {
                return Err("delta inputs exceed workspace".into());
            }
            self.device.vectors(
                count,
                crate::device::Single {
                    name: "delta_inputs",
                    weights,
                    input: ptr(&w.hidden),
                    norm: Some(&layer.block.input_norm),
                    mode: crate::kernels::NORM,
                    output: after,
                    finish: crate::kernels::STORE,
                },
            )?;
        }
        for (i, &row) in rows.iter().enumerate() {
            let input = unsafe { ptr(&w.wide).add(i * layer.block.qkv.rows) };
            let out = unsafe { ptr(&w.mixed).add(i * columns) };
            let tail = layer
                .tail
                .as_ref()
                .map(|weights| after.wrapping_add(i * weights.rows));
            self.step(&layer.mixer, row, input, tail, out)?;
        }
        if count > 1 && split {
            unsafe {
                self.device.dense.split_input::<Brain>(
                    self.device.now(),
                    grid(count, BLOCK),
                    ptr(&w.mixed),
                    ptr(&w.high),
                    ptr(&w.low),
                    columns as u32,
                )?;
            }
        }
        Ok(())
    }
}

impl Model for Decoder {
    fn device(&mut self) -> &mut Device {
        &mut self.device
    }
    fn chunk(&self) -> usize {
        self.chunk.0
    }
    fn most_guesses(&self, pos: usize) -> usize {
        usize::from(self.mtp.is_some() && pos < self.context.saturating_sub(1))
    }
    fn guessing(&self) -> Guessing {
        if self.mtp.is_some() {
            Guessing {
                most: 1,
                keep: 0.3,
                go_on: 1.0,
            }
        } else {
            Guessing::OFF
        }
    }
    fn shipped_together(&self, _: usize) -> Writing {
        self.shipped()
    }
    fn set_drafts(&mut self, drafts: usize) -> Res<()> {
        if drafts > self.guessing().most {
            return Err("unsupported number of hybrid drafts".into());
        }
        self.drafts = drafts > 0;
        self.crowd = Guessing::OFF;
        self.active = 0;
        Ok(())
    }
    fn tune_crowd(&mut self, guessing: Guessing, reading: crate::setting::Reading) -> Res<()> {
        if guessing.most > self.guessing().most
            || matches!(reading, crate::setting::Reading::Rounded { .. })
        {
            return Err("unsupported hybrid batch settings".into());
        }
        self.crowd = guessing;
        Ok(())
    }
    fn slots(&self) -> usize {
        self.slots.len()
    }
    fn alone(&mut self, slot: usize) -> Res<()> {
        self.select(slot)
    }
    fn start(&mut self, prompts: &[Vec<u32>]) -> Res<Vec<u32>> {
        let alone = std::mem::take(&mut self.drafts);
        let first = super::read_all(self, prompts);
        self.drafts = alone;
        first
    }
    fn last_beat(&mut self) -> Beat {
        self.last
    }
    fn beat(&mut self, slots: &[usize], _: &[Offer]) -> Res<Vec<Res<Vec<u32>>>> {
        self.parallel(slots)
    }
    fn guess(&mut self, token: u32, pos: usize) -> Res<Option<(u32, f32)>> {
        if !self.drafts || self.most_guesses(pos) == 0 {
            return Ok(None);
        }
        let slot = self.active;
        if pos != self.slots[slot].position || token as usize >= self.cfg.vocab {
            return Err("invalid draft input".into());
        }
        if pos == 0 || !self.slots[slot].tracking {
            return Ok(None);
        }
        Ok(self.propose(&[(slot, token)])?.pop())
    }
    fn check(&mut self, window: &[u32], pos: usize) -> Res<Vec<u32>> {
        self.verify_one(window, pos)
    }
    fn knobs(&self) -> Vec<Knob> {
        self.chunk.knobs()
    }
    fn turn(&mut self, knob: &str, value: usize) -> Res<()> {
        self.chunk.turn(knob, value)
    }

    fn enable_images(&mut self, source: &dyn crate::source::Source) -> Res<()> {
        if self.cfg.hidden != vision::TEXT || self.cfg.full.rotary != images::ROTARY {
            return Err("unsupported hybrid image dimensions".into());
        }
        self.encoder = Some(vision::Encoder::load(&self.device, source)?);
        Ok(())
    }

    fn place_image(&mut self, slot: usize, image: &crate::picture::Placed) -> Res<()> {
        let encoder = self.encoder.as_ref().ok_or("images disabled")?;
        self.slots
            .get_mut(slot)
            .ok_or("unknown hybrid slot")?
            .images
            .place(&self.device, encoder, image)
    }
    fn end(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.images.release();
        }
    }
    fn begin(&mut self, slot: usize) -> Res<()> {
        self.select(slot)?;
        self.slots[slot].reset(0);
        Ok(())
    }
    fn hold_copies(&mut self, copies: usize) -> Res<Holding> {
        self.reserve(copies)
    }
    fn keep(&mut self, slot: usize, copy: usize, place: usize) -> Res<()> {
        let s = self.slots.get_mut(slot).ok_or("unknown hybrid slot")?;
        if copy >= s.copies.len()
            || place != s.position + self.chunk.0
            || place > self.context
            || s.pending.is_some()
        {
            return Err("a hybrid checkpoint must end at the next full chunk".into());
        }
        s.pending = Some((copy, place));
        Ok(())
    }
    fn go_back(&mut self, slot: usize, copy: usize, words: &[u32]) -> Res<()> {
        self.restore(slot, copy, words.len())
    }
    fn share(&mut self, from: usize, to: usize, words: usize) -> Res<()> {
        self.copy_prefix(from, to, words)
    }
    fn wipe(&mut self, slot: usize) -> Res<()> {
        self.clear_slot(slot)
    }
    fn read_part(
        &mut self,
        slot: usize,
        part: &[u32],
        pos: usize,
        after: Option<u32>,
    ) -> Res<Option<u32>> {
        self.select(slot)?;
        self.forward(part, pos)?;
        if after.is_some() {
            return Ok(None);
        }
        let next = self.greedy_after(part.len())?;
        self.slots[slot].next = Some(next);
        Ok(Some(next))
    }
    fn forward(&mut self, tokens: &[u32], pos: usize) -> Res<()> {
        let slot = self.active;
        let s = &mut self.slots[slot];
        if pos != 0 && pos != s.position {
            return Err(format!("recurrent state at {}, requested {pos}", s.position).into());
        }
        check_tokens(tokens, pos, self.chunk.0, self.context, self.cfg.vocab)?;
        let pending = s.pending.take();
        if pending.is_some_and(|(_, place)| place != pos + tokens.len()) {
            return Err("incomplete hybrid checkpoint chunk".into());
        }
        if pos == 0 {
            s.restart(self.mtp.is_some() && (self.drafts || self.crowd.most > 0));
        }
        let rows: Vec<_> = (pos..pos + tokens.len())
            .map(|p| Row::at(slot, p))
            .collect();
        self.run(tokens, &rows, true)?;
        self.advance(tokens, &rows, &[(0, tokens.len())], true)?;
        if let Some((copy, place)) = pending {
            self.save(slot, copy, place)?;
        }
        self.available = tokens.len();
        Ok(())
    }
    fn greedy_after(&mut self, count: usize) -> Res<u32> {
        if count == 0 || count > self.available {
            return Err("no such decoder output".into());
        }
        let row = ptr(&self.rows).wrapping_add((count - 1) * self.cfg.hidden);
        self.device.greedy(&self.head, row, Some(&self.norm))
    }
}
