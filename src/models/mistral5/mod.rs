pub mod chat;
mod config;
mod copies;
mod crowd;
mod delta;
mod drafter;
mod experts;
mod knobs;
mod load;
mod rows;
mod slots;
mod sorted;
mod sparse;
pub mod vision;

pub use self::config::Config;

use self::copies::Wanted;
use self::crowd::{Agent, Crowd, home};
use self::delta::Delta;
use self::drafter::Drafter;
use self::experts::{ExpertBuffers, Feed};
use self::rows::{CODES, Change, DELTA, FEED, Rows, SPARSE, Space, Target, WHOLE, Waiting};
use self::sparse::{SearchBuffers, Sparse};
use super::{Beat, Knob, Model, check_tokens, read_all};
use crate::device::{Device, MOST_ROWS, Res, Weights, fits, ptr};
use crate::kept::Holding;
use crate::kernels::experts::WINDOW;
use crate::kernels::{
    TILE_ROWS, WARP_TOKENS, choose, choose_once, columns, delta as delta_kernels, delta_few,
    expert_up, experts as expert_kernels, gather, pairs,
};
use crate::kernels::{search as search_kernels, sparse as sparse_kernels, streams, whole};
use crate::outline::Outline;
use crate::packed::Input;
use crate::recall::Recall;
use crate::rounds::{Copying, Guessing, Offer, Writing};
use crate::setting::Reading;
use cuda_core::{DeviceBuffer, Event};
use std::cell::{Cell, RefCell};

const STREAMS: usize = 3;
const RATES: usize = 128;
const FINDER_ROWS: usize = 144;
const FINDER_APART: usize = FINDER_ROWS.next_multiple_of(TILE_ROWS as usize);

pub struct Port {
    read: DeviceBuffer<f32>,
    norm: DeviceBuffer<f32>,
    keep: DeviceBuffer<f32>,
    take: DeviceBuffer<f32>,
}

enum Mixer {
    Delta(Delta),
    Sparse(Sparse),
}

struct Block {
    mixer: Option<(Port, Mixer)>,
    routed: Option<(DeviceBuffer<f32>, DeviceBuffer<f32>)>,
    feed: Option<(Port, Feed)>,
}

struct Gpu {
    streams: streams::gpu::LoadedModule,
    delta: delta_kernels::gpu::LoadedModule,
    delta_few: delta_few::gpu::LoadedModule,
    choose: choose::gpu::LoadedModule,
    choose_once: choose_once::gpu::LoadedModule,
    expert_up: expert_up::gpu::LoadedModule,
    sparse: sparse_kernels::gpu::LoadedModule,
    experts: expert_kernels::gpu::LoadedModule,
    search: search_kernels::gpu::LoadedModule,
    gather: gather::gpu::LoadedModule,
    pairs: pairs::gpu::LoadedModule,
    columns: columns::gpu::LoadedModule,
    whole: whole::gpu::LoadedModule,
}

pub struct Mistral5 {
    vision: Option<Box<vision::Images>>,
    config: Config,
    context: usize,
    space: Space,
    device: Device,
    gpu: Gpu,
    embed: Weights,
    output: Weights,
    outline: Outline,
    readout: DeviceBuffer<f32>,
    start: Port,
    norm: DeviceBuffer<f32>,
    blocks: Vec<Block>,
    drafter: RefCell<Drafter>,
    crowd: Crowd,
    slot: Cell<usize>,
    digits: Cell<usize>,
    fine: Cell<usize>,
    chunk: Cell<usize>,
    lifters: Cell<usize>,
    lean_updates: Cell<bool>,
    goes_on: Cell<bool>,
    wanted: Cell<Option<Wanted>>,
    trace: RefCell<Option<Vec<f32>>>,
    ids: RefCell<DeviceBuffer<u32>>,
    streams: DeviceBuffer<f32>,
    x: Rows,
    routed: Rows,
    joined: Rows,
    update: DeviceBuffer<f32>,
    wide: DeviceBuffer<f32>,
    mixed: DeviceBuffer<f32>,
    rates: DeviceBuffer<f32>,
    opened: DeviceBuffer<u8>,
    experts: ExpertBuffers,
    search: SearchBuffers,
    recall: Recall,
}

impl Mistral5 {
    fn upload_ids(&self, ids: &[u32]) -> Res<()> {
        self.device.put_ids(&mut self.ids.borrow_mut(), ids)
    }

    fn run(&self, tokens: usize, pos: usize) -> Res<()> {
        self.device.prefer_shared(self.is_few(tokens))?;
        let ids = ptr(&self.ids.borrow());
        self.device
            .embed(&self.embed, ids, tokens, ptr(&self.update))?;
        if let Some(images) = &self.vision
            && self.crowd.alone.is_some()
        {
            images.insert(
                &self.device,
                self.crowd.agent.get(),
                &self.update,
                pos,
                tokens,
            )?;
        }
        let into_x = |shares, norm, keep, needs| Target {
            shares,
            norm,
            out: &self.x,
            keep,
            needs,
        };
        let is_lean = self.is_lean(tokens) && self.trace.borrow().is_none();
        self.lean_updates.set(is_lean);
        let room = self.streams.len() * if is_lean { 2 } else { 1 };
        fits(STREAMS * tokens * self.config.hidden, room, "streams")?;
        let mut waiting: Waiting = Some((&self.start, Change::of(&self.update)));
        for block in &self.blocks {
            if let Some((port, mixer)) = &block.mixer {
                let keep = matches!(mixer, Mixer::Sparse(_));
                let routed = block.routed.as_ref().map(|(shares, norm)| {
                    let out = &self.routed;
                    Target {
                        shares,
                        norm,
                        out,
                        keep: false,
                        needs: WHOLE,
                    }
                });
                self.flow(
                    tokens,
                    waiting,
                    into_x(
                        &port.read,
                        &port.norm,
                        keep,
                        CODES | WHOLE | self.twice(if keep { SPARSE } else { DELTA }),
                    ),
                    routed,
                )?;
                if let Some((_, feed)) = &block.feed {
                    self.start_experts(tokens, feed)?;
                }
                match mixer {
                    Mixer::Delta(d) => self.delta(tokens, pos, d)?,
                    Mixer::Sparse(a) => self.sparse(tokens, pos, a)?,
                }
                waiting = self.blend(tokens, Change::of(&self.update), port)?;
            }
            if let Some((port, feed)) = &block.feed {
                self.flow(
                    tokens,
                    waiting,
                    into_x(&port.read, &port.norm, false, CODES | self.twice(FEED)),
                    None,
                )?;
                let change = self.feed(tokens, feed)?;
                waiting = self.blend(tokens, change, port)?;
            }
        }
        self.flow(
            tokens,
            waiting,
            into_x(&self.readout, &self.norm, true, CODES),
            None,
        )?;
        self.lean_updates.set(false);
        Ok(())
    }

    fn ahead(&self, tokens: usize, work: impl FnOnce() -> Res<()>) -> Res<Option<Event>> {
        if !self.is_few(tokens) || !self.device.has_ahead.get() {
            work()?;
            return Ok(None);
        }
        self.device.ahead(work).map(Some)
    }

    fn catch(&self, done: Option<Event>) -> Res<()> {
        match done {
            Some(done) => Ok(self.device.now().wait(&done)?),
            None => Ok(()),
        }
    }

    fn best_words(&self, tokens: usize) -> Res<Vec<u32>> {
        let (device, values) = (&self.device, ptr(&self.x.values));
        let words = self.output.packed.as_ref();
        let words = words.ok_or("the word list has no packed weights")?;
        let (scales, logits) = (ptr(&self.output.plain.scales), ptr(&device.logits));
        let x = Input {
            values,
            stride: self.config.hidden,
            tokens,
        };
        self.outline.best_words(device, (words, scales), &x, logits)
    }

    fn restart(&mut self, drafts: usize) -> Res<()> {
        for block in &mut self.blocks {
            if let Some((_, Mixer::Delta(d))) = &mut block.mixer {
                d.state.zero_async(&self.device.stream)?;
                d.history.zero_async(&self.device.stream)?;
            }
        }
        self.search.forget(&self.device)?;
        self.crowd.alone = None;
        self.crowd.agents.fill_with(Agent::default);
        self.crowd.agent.set(0);
        self.slot.set(home(0));
        self.drafter.get_mut().forget();
        self.set_drafts(drafts)
    }
}

impl Model for Mistral5 {
    fn device(&mut self) -> &mut Device {
        &mut self.device
    }

    fn chunk(&self) -> usize {
        match self.digits.get() {
            1 => self.chunk.get(),
            _ => self.space.exact,
        }
    }

    fn forward(&mut self, ids: &[u32], pos: usize) -> Res<()> {
        check_tokens(ids, pos, self.chunk(), self.context, self.config.vocab)?;
        let tokens = ids.len();
        if !self.is_few(tokens) {
            self.settle()?;
        }
        self.crowd.mark(self.crowd.agent.get(), pos + tokens);
        self.catch_up(ids[0], pos)?;
        self.upload_ids(ids)?;
        self.run(tokens, pos)?;
        if self.is_few(tokens) {
            self.slot.set(tokens - 1);
        }
        let mut d = self.drafter.borrow_mut();
        d.seen(pos, ids);
        if d.drafts > 0 {
            self.enter(tokens, pos, &mut d)?;
        }
        Ok(())
    }

    fn greedy_after(&mut self, count: usize) -> Res<u32> {
        let last = unsafe { ptr(&self.x.values).add((count - 1) * self.config.hidden) };
        self.device.greedy(&self.output, last, None)
    }

    fn most_guesses(&self, pos: usize) -> usize {
        (self.crowd.window() - 1).min(self.context - pos - 1)
    }

    fn copying(&self) -> Copying {
        drafter::COPYING
    }

    fn guessing(&self) -> Guessing {
        drafter::GUESSING
    }

    fn guess(&mut self, token: u32, pos: usize) -> Res<Option<(u32, f32)>> {
        let mut d = self.drafter.borrow_mut();
        if d.drafts == 0 {
            return Ok(None);
        }
        d.seen(pos, &[token]);
        self.first_guess(pos, &mut d).map(Some)
    }

    fn guess_on(&mut self, token: u32) -> Res<(u32, f32)> {
        self.next_guess(token, &mut self.drafter.borrow_mut())
    }

    fn check(&mut self, window: &[u32], pos: usize) -> Res<Vec<u32>> {
        self.forward(window, pos)?;
        let mut found = self.best_words(window.len())?;
        let guesses = window[1..].iter().zip(&found);
        let right = guesses.take_while(|(guess, token)| guess == token).count();
        found.truncate(right + 1);
        self.slot.set(right);
        let d = self.drafter.get_mut();
        d.seen(pos + right + 1, &found[right..]);
        Ok(found)
    }

    fn set_drafts(&mut self, drafts: usize) -> Res<()> {
        let most = self.crowd.window().min(MOST_ROWS) - 1;
        if drafts > most {
            return Err(format!("up to {most} drafts").into());
        }
        self.drafter.get_mut().drafts = drafts;
        Ok(())
    }

    fn tune(&mut self, drafts: usize, reading: Reading) -> Res<()> {
        self.restart(drafts)?;
        self.set_reading(reading);
        Ok(())
    }

    fn knobs(&self) -> Vec<Knob> {
        self.all_knobs()
    }

    fn turn(&mut self, knob: &str, value: usize) -> Res<()> {
        self.turn_knob(knob, value)
    }

    fn trace(&mut self) -> Res<&mut Option<Vec<f32>>> {
        self.set_reading(Reading::Exact);
        Ok(self.trace.get_mut())
    }

    fn tune_crowd(&mut self, guessing: Guessing, reading: Reading) -> Res<()> {
        self.set_crowd(guessing, reading);
        Ok(())
    }

    fn slots(&self) -> usize {
        self.crowd.agents.len()
    }

    fn enable_images(&mut self, source: &dyn crate::source::Source) -> Res<()> {
        if self.config.hidden != vision::TEXT {
            return Err("image adapter width does not match the text model".into());
        }
        self.vision = Some(Box::new(vision::Images::load(
            &self.device,
            source,
            self.slots(),
        )?));
        Ok(())
    }

    fn place_image(&mut self, slot: usize, image: &crate::picture::Placed) -> Res<()> {
        self.vision
            .as_mut()
            .ok_or("images disabled")?
            .place(&self.device, slot, image)
    }

    fn begin(&mut self, slot: usize) -> Res<()> {
        self.clear(slot)
    }

    fn read_part(
        &mut self,
        slot: usize,
        part: &[u32],
        pos: usize,
        after: Option<u32>,
    ) -> Res<Option<u32>> {
        self.open(slot)?;
        self.fits_a_copy(part.len(), pos)?;
        self.goes_on.set(pos > 0);
        let done = self.forward(part, pos);
        self.goes_on.set(false);
        self.wanted.set(None);
        done?;
        let first = match after {
            Some(_) => None,
            None => Some(self.greedy_after(part.len())?),
        };
        let next: Vec<u32> = after.or(first).into_iter().collect();
        self.drafter.get_mut().seen(pos + part.len(), &next);
        Ok(first)
    }

    fn alone(&mut self, slot: usize) -> Res<()> {
        self.open(slot)
    }

    fn pause(&mut self) -> Res<()> {
        let slot = self.crowd.alone;
        self.park();
        if let Some(why) = slot.and_then(|slot| self.crowd.unfit(slot, self.context)) {
            return Err(why.into());
        }
        Ok(self.device.stream.synchronize()?)
    }

    fn beat(&mut self, slots: &[usize], offers: &[Offer]) -> Res<Vec<Res<Vec<u32>>>> {
        self.crowd_beat(slots, offers)
    }

    fn end(&mut self, slot: usize) {
        if let Some(v) = &mut self.vision {
            v.clear(slot);
        }
        if let Err(why) = self.close(slot) {
            eprintln!("slot {slot} was not cleared: {why}");
        }
    }

    fn hold_copies(&mut self, copies: usize) -> Res<Holding> {
        self.hold(copies)?;
        Ok(Holding {
            copies,
            grain: delta_kernels::STEPS,
            rest: experts::SCATTERED.max(WARP_TOKENS as usize) + 1,
        })
    }

    fn keep(&mut self, slot: usize, copy: usize, place: usize) -> Res<()> {
        self.announce(slot, copy, place)
    }

    fn go_back(&mut self, slot: usize, copy: usize, words: &[u32]) -> Res<()> {
        self.back(slot, copy, words)
    }

    fn share(&mut self, from: usize, to: usize, words: usize) -> Res<()> {
        self.give(from, to, words)
    }

    fn wipe(&mut self, slot: usize) -> Res<()> {
        if let Some(v) = &mut self.vision {
            v.clear(slot);
        }
        self.empty(slot)
    }

    fn start(&mut self, prompts: &[Vec<u32>]) -> Res<Vec<u32>> {
        self.restart(self.crowd.rule.most)?;
        read_all(self, prompts)
    }

    fn last_beat(&mut self) -> Beat {
        self.crowd.last
    }

    fn shipped_together(&self, agents: usize) -> Writing {
        Writing {
            guessing: crowd::guessing(agents),
            copying: self.copying(),
        }
    }
}
