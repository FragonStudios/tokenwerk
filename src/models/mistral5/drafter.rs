use super::experts::Feed;
use super::rows::{Change, Parts, Rows};
use super::sparse::Sparse;
use super::{Mistral5, WINDOW};
use crate::clusters::Clusters;
use crate::device::{Res, Weights, ptr};
use crate::kernels::{ADD, ROUND, STORE};
use crate::rounds::{Copying, Guessing};
use cuda_core::DeviceBuffer;

pub const DRAFTS: usize = WINDOW - 1;
pub const GUESSING: Guessing = Guessing {
    most: DRAFTS,
    keep: 0.225,
    go_on: 0.55,
};
pub const TOGETHER: Guessing = Guessing {
    most: DRAFTS,
    keep: 0.5,
    go_on: 0.55,
};
pub const COPYING: Copying = Copying {
    alone: 16,
    agreed: 4,
    most: ROUND - 1,
    sure: 0.97,
};

pub struct Drafter {
    pub drafts: usize,
    pub words: Clusters,
    pub token_norm: DeviceBuffer<f32>,
    pub state_norm: DeviceBuffer<f32>,
    pub enter: [Weights; 2],
    pub mixer_norm: DeviceBuffer<f32>,
    pub mixer: Sparse,
    pub expert_norm: DeviceBuffer<f32>,
    pub feed_norm: DeviceBuffer<f32>,
    pub feed: Feed,
    pub norm: DeviceBuffer<f32>,
    pub one: DeviceBuffer<f32>,
    pub ids: DeviceBuffer<u32>,
    pub entered: Rows,
    pub guessed: Rows,
    pub base: DeviceBuffer<f32>,
    pub drafted: Rows,
    pub tokens: Vec<u32>,
    pub entered_from: usize,
    pub done: usize,
    pub last: usize,
    pub next: usize,
    pub ready: Option<(u32, f32)>,
}

impl Drafter {
    pub fn forget(&mut self) {
        (self.done, self.ready) = (0, None);
        self.tokens.clear();
    }

    pub fn seen(&mut self, pos: usize, new: &[u32]) {
        self.tokens.truncate(pos);
        self.tokens.extend(new);
    }
}

impl Mistral5 {
    pub fn enter(&self, rows: usize, from: usize, d: &mut Drafter) -> Res<()> {
        let x = Parts::single(ptr(&self.x.values));
        self.mix(rows, x, &d.one, &d.state_norm, &d.entered)?;
        d.entered_from = from;
        Ok(())
    }

    pub fn draft(&self, pos: usize, ids: &[u32], d: &mut Drafter) -> Res<()> {
        let (tokens, hidden) = (ids.len(), self.config.hidden);
        self.embed_words(ids, d, Some(pos + 1))?;
        let (row, base) = (pos - d.entered_from, ptr(&d.base));
        if self.is_batch(tokens) {
            let states = d.entered.digits().from_row(row, hidden);
            self.batch(tokens, "enter", &d.enter[1], states, base, ADD)?;
        } else {
            let states = unsafe { ptr(&d.entered.values).add(row * hidden) } as *const f32;
            self.few(tokens, "enter", &d.enter[1], (states, hidden), base, ADD)?;
        }
        self.draft_on(tokens, pos, d)
    }

    fn embed_words(&self, ids: &[u32], d: &mut Drafter, pos: Option<usize>) -> Res<()> {
        self.device.put_ids(&mut d.ids, ids)?;
        self.embed_drafts(ids.len(), ptr(&d.ids), d, pos)
    }

    pub fn embed_drafts(
        &self,
        tokens: usize,
        ids: *const u32,
        d: &Drafter,
        pos: Option<usize>,
    ) -> Res<()> {
        let update = ptr(&self.update);
        self.device.embed(&self.embed, ids, tokens, update)?;
        if let (Some(images), Some(pos)) = (&self.vision, pos) {
            images.insert(
                &self.device,
                self.crowd.agent.get(),
                &self.update,
                pos,
                tokens,
            )?;
        }
        let update = Parts::single(update);
        self.mix(tokens, update, &d.one, &d.token_norm, &self.routed)?;
        self.linear(
            tokens,
            "enter",
            &d.enter[0],
            &self.routed,
            ptr(&d.base),
            STORE,
        )
    }

    pub fn draft_on(&self, tokens: usize, pos: usize, d: &Drafter) -> Res<()> {
        let (base, plain) = (ptr(&d.base), (&d.one, &d.one));
        self.device.prefer_shared(self.is_few(tokens))?;
        let normed = |norm, out| self.mix(tokens, Parts::single(base), &d.one, norm, out);
        normed(&d.expert_norm, &self.routed)?;
        normed(&d.mixer_norm, &self.x)?;
        self.start_experts(tokens, &d.feed)?;
        self.sparse(tokens, pos, &d.mixer)?;
        self.add_to(tokens, Change::of(&self.update), base, 1, plain)?;
        normed(&d.feed_norm, &self.x)?;
        let change = self.feed(tokens, &d.feed)?;
        self.add_to(tokens, change, base, 1, plain)?;
        normed(&d.norm, &d.drafted)
    }

    pub fn catch_up(&self, token: u32, pos: usize) -> Res<()> {
        let mut d = self.drafter.borrow_mut();
        if d.drafts == 0 || d.done == pos {
            return Ok(());
        }
        let mut new = d.tokens[d.done + 1..pos].to_vec();
        new.push(token);
        self.draft(d.done, &new, &mut d)?;
        d.done = pos;
        Ok(())
    }

    fn drafted(&self, d: &Drafter) -> *const f32 {
        unsafe { ptr(&d.drafted.values).add(d.last * self.config.hidden) }
    }

    pub fn first_guess(&self, pos: usize, d: &mut Drafter) -> Res<(u32, f32)> {
        if d.done == pos {
            return Ok(d.ready.unwrap_or((0, 0.0)));
        }
        let new = d.tokens[d.done + 1..=pos].to_vec();
        self.draft(d.done, &new, d)?;
        (d.done, d.next, d.last) = (pos, pos, new.len() - 1);
        d.words.best(&self.device, &self.output, self.drafted(d))
    }

    pub fn next_guess(&self, token: u32, d: &mut Drafter) -> Res<(u32, f32)> {
        let (hidden, base) = (self.config.hidden, ptr(&d.base));
        let state = Parts::single(self.drafted(d));
        self.mix(1, state, &d.one, &d.state_norm, &d.guessed)?;
        self.embed_words(&[token], d, None)?;
        let state = (ptr(&d.guessed.values) as *const f32, hidden);
        self.few(1, "enter", &d.enter[1], state, base, ADD)?;
        self.draft_on(1, d.next, d)?;
        (d.next, d.last) = (d.next + 1, 0);
        d.words.best(&self.device, &self.output, self.drafted(d))
    }
}
