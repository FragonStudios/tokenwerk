use super::crowd::{Agent, home};
use super::delta::Delta;
use super::{Mistral5, Mixer};
use crate::device::{Res, ptr};
use crate::kernels::ROW_WORDS;
use std::mem::take;

impl Mistral5 {
    pub fn deltas(&self) -> impl Iterator<Item = &Delta> {
        self.blocks.iter().filter_map(|block| match &block.mixer {
            Some((_, Mixer::Delta(d))) => Some(d),
            _ => None,
        })
    }

    pub fn clear(&mut self, slot: usize) -> Res<()> {
        let most = self.crowd.agents.len();
        if slot >= most {
            return Err(format!("slot {slot}: there are {most}").into());
        }
        self.leave(slot);
        self.crowd.agents[slot] = Agent::default();
        for d in self.deltas() {
            d.clear(&self.device, slot)?;
        }
        let drafter = self.drafter.get_mut();
        drafter.mixer.clear(&self.device, slot, self.context)?;
        self.search.forget(&self.device)
    }

    pub fn leave(&mut self, slot: usize) {
        if self.crowd.alone == Some(slot) {
            self.crowd.alone = None;
            self.drafter.get_mut().forget();
        }
    }

    pub fn close(&mut self, slot: usize) -> Res<()> {
        self.leave(slot);
        self.goes_on.set(false);
        self.wanted.set(None);
        self.crowd.stop();
        self.search.forget(&self.device)
    }

    pub fn open(&mut self, slot: usize) -> Res<()> {
        if self.crowd.alone == Some(slot) {
            return Ok(());
        }
        self.park();
        if let Some(why) = self.crowd.unfit(slot, self.context) {
            return Err(why.into());
        }
        self.fold(slot)?;
        self.crowd.agent.set(slot);
        self.slot.set(home(slot));
        let agent = &mut self.crowd.agents[slot];
        let (tokens, next) = (take(&mut agent.tokens), agent.next.take());
        let drafted = usize::from(!take(&mut agent.is_cut));
        let d = self.drafter.get_mut();
        d.done = tokens.len().saturating_sub(drafted);
        (d.tokens, d.ready) = (tokens, next);
        (d.next, d.last) = (d.done, 0);
        if next.is_some() {
            let (kept, hidden) = (self.crowd.kept_row(slot), self.config.hidden);
            self.device.copy(kept, ptr(&d.drafted.values), hidden)?;
        }
        self.crowd.alone = Some(slot);
        Ok(())
    }

    pub fn park(&mut self) {
        let Some(slot) = self.crowd.alone.take() else {
            return;
        };
        let away = self.put_away(slot);
        let d = self.drafter.get_mut();
        let agent = &mut self.crowd.agents[slot];
        agent.tokens = take(&mut d.tokens);
        match away {
            Ok(next) => agent.next = next,
            Err(why) => agent.lost = Some(why.to_string()),
        }
        d.forget();
    }

    fn put_away(&self, slot: usize) -> Res<Option<(u32, f32)>> {
        self.settle()?;
        let mut d = self.drafter.borrow_mut();
        if d.drafts == 0 || d.done + 1 >= d.tokens.len() {
            return Ok(d.ready);
        }
        let new = d.tokens[d.done + 1..].to_vec();
        self.draft(d.done, &new, &mut d)?;
        let (last, hidden) = (new.len() - 1, self.config.hidden);
        let row = unsafe { ptr(&d.drafted.values).add(last * hidden) };
        let next = if self.crowd.thin.is_some() {
            self.guesses_of(&d, &[last as u32])?.pop()
        } else {
            Some(d.words.best(&self.device, &self.output, row)?)
        };
        self.device.copy(row, self.crowd.kept_row(slot), hidden)?;
        Ok(next)
    }

    pub fn settle(&self) -> Res<()> {
        let own = home(self.crowd.agent.get());
        let from = self.slot.replace(own);
        if from != own {
            for d in self.deltas() {
                d.copy_state(&self.device, from, own)?;
            }
        }
        Ok(())
    }

    fn fold(&mut self, slot: usize) -> Res<()> {
        let (start, held) = self.crowd.agents[slot].log;
        if held == 0 {
            return Ok(());
        }
        let plan = Agent::plan((start, held), true);
        let mut groups = vec![0u32; self.crowd.groups.borrow().len()];
        groups[..ROW_WORDS.min(4)].copy_from_slice(&[slot as u32, 0, 0, plan]);
        let mut there = self.crowd.groups.borrow_mut();
        there.copy_from_host(&self.device.stream, &groups)?;
        let groups = ptr(&there) as *const u32;
        drop(there);
        for d in self.deltas() {
            self.delta_crowd((groups, 1), d)?;
        }
        self.crowd.agents[slot].log = (0, 0);
        Ok(())
    }
}
