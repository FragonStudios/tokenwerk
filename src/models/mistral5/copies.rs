use super::crowd::{Agent, home};
use super::delta::Delta;
use super::sparse::Sparse;
use super::{Mistral5, Mixer};
use crate::device::{Device, Res, fits, ptr};
use crate::kernels::ROUND;
use crate::kernels::delta::{HISTORY, KEY, LOG, NOTE, RING, STEPS, VALUE};
use crate::kernels::sparse::{FINDER, ROW};
use cuda_core::DeviceBuffer;

const BYTES: usize = size_of::<f32>();
const SCALES: usize = ROW / FINDER;
const BLOCK: usize = 256;

pub struct Copies {
    values: DeviceBuffer<f32>,
    count: usize,
}

#[derive(Clone, Copy)]
pub struct Wanted {
    pub slot: usize,
    pub number: usize,
    pub place: usize,
}

pub fn floats(values: usize, channels: usize) -> usize {
    values * KEY + channels * HISTORY as usize
}

pub fn rows_before(place: usize) -> impl Iterator<Item = (usize, usize)> {
    let history = HISTORY as usize;
    (0..history).map(move |age| (age, (place + age - history) % RING as usize))
}

impl Delta {
    fn floats(&self) -> usize {
        floats(self.norm.len(), self.channels())
    }

    pub fn hold(&mut self, device: &Device, slots: usize, count: usize) -> Res<()> {
        let values = device.zeroed(slots * count * self.floats())?;
        self.copies = Some(Copies { values, count });
        Ok(())
    }

    fn copy(&self, slot: usize, number: usize) -> Res<*mut f32> {
        let copies = self.copies.as_ref().ok_or("no room for copies")?;
        let at = (slot * copies.count + number) * self.floats();
        fits(number + 1, copies.count, "copies of a text")?;
        fits(at + self.floats(), copies.values.len(), "copies")?;
        Ok(unsafe { ptr(&copies.values).add(at) })
    }

    fn halves(&self, slot: usize, number: usize, place: usize) -> Res<Vec<[(*mut f32, usize); 2]>> {
        let (copy, state, wide) = (
            self.copy(slot, number)?,
            self.norm.len() * KEY,
            self.channels(),
        );
        let rows = rows_before(place).map(|(age, row)| unsafe {
            let there = copy.add(state + age * wide);
            [(there, wide), (self.history_of(slot).add(row * wide), wide)]
        });
        let first = [(copy, state), (self.state(home(slot)), state)];
        Ok([first].into_iter().chain(rows).collect())
    }

    pub fn keep(&self, device: &Device, wanted: Wanted) -> Res<()> {
        for [copy, own] in self.halves(wanted.slot, wanted.number, wanted.place)? {
            device.copy(own.0, copy.0, own.1)?;
        }
        Ok(())
    }

    fn go_back(&self, device: &Device, slot: usize, number: usize, place: usize) -> Res<()> {
        for [copy, own] in self.halves(slot, number, place)? {
            device.copy(copy.0, own.0, own.1)?;
        }
        Ok(())
    }

    fn share(&self, device: &Device, from: usize, to: usize) -> Res<()> {
        let count = self.copies.as_ref().map_or(0, |copies| copies.count);
        device.copy(
            self.copy(from, 0)?,
            self.copy(to, 0)?,
            count * self.floats(),
        )
    }

    fn wipe(&self, device: &Device, slot: usize) -> Res<()> {
        self.clear(device, slot)?;
        let notes = LOG * (self.norm.len() / VALUE) * NOTE;
        if self.log.len() >= (slot + 1) * notes {
            let log = unsafe { ptr(&self.log).add(slot * notes) };
            device.clear(log, notes)?;
        }
        match &self.copies {
            Some(copies) => device.clear(self.copy(slot, 0)?, copies.count * self.floats()),
            None => Ok(()),
        }
    }
}

impl Sparse {
    fn parts(&self, slot: usize, context: usize, words: usize) -> [(*mut f32, usize); 4] {
        let part = |start: *mut f32, floats: usize| {
            let own = unsafe { start.add(slot * context * floats) };
            (own, words * floats)
        };
        [
            part(ptr(&self.cache) as *mut f32, ROW / BYTES),
            part(ptr(&self.cache_scales), SCALES),
            part(ptr(&self.index) as *mut f32, FINDER / BYTES),
            part(ptr(&self.index_scales), 1),
        ]
    }
}

impl Mistral5 {
    fn each_sparse(&self, mut work: impl FnMut(&Sparse) -> Res<()>) -> Res<()> {
        for block in &self.blocks {
            if let Some((_, Mixer::Sparse(sparse))) = &block.mixer {
                work(sparse)?;
            }
        }
        work(&self.drafter.borrow().mixer)
    }

    pub fn hold(&mut self, count: usize) -> Res<()> {
        if count == 0 {
            return Ok(());
        }
        let slots = self.crowd.agents.len();
        for block in &mut self.blocks {
            if let Some((_, Mixer::Delta(delta))) = &mut block.mixer {
                delta.hold(&self.device, slots, count)?;
            }
        }
        Ok(())
    }

    pub fn announce(&mut self, slot: usize, number: usize, place: usize) -> Res<()> {
        if !place.is_multiple_of(STEPS) {
            return Err(format!("no copy can be taken at {place}").into());
        }
        self.wanted.set(Some(Wanted {
            slot,
            number,
            place,
        }));
        Ok(())
    }

    pub fn fits_a_copy(&self, tokens: usize, pos: usize) -> Res<()> {
        let is_inside = |wanted: Wanted| {
            let there = pos + STEPS..=pos + tokens;
            wanted.slot == self.crowd.agent.get() && there.contains(&wanted.place)
        };
        match self.wanted.get().is_none_or(is_inside) {
            true => Ok(()),
            false => Err("the copy lies outside of the part".into()),
        }
    }

    pub fn back(&mut self, slot: usize, number: usize, words: &[u32]) -> Res<()> {
        self.leave(slot);
        for delta in self.deltas() {
            delta.go_back(&self.device, slot, number, words.len())?;
        }
        self.crowd.agents[slot] = Agent {
            tokens: words.to_vec(),
            is_cut: true,
            ..Agent::default()
        };
        self.search.forget(&self.device)
    }

    pub fn give(&mut self, from: usize, to: usize, words: usize) -> Res<()> {
        let (device, context) = (&self.device, self.context);
        fits(words, context, "words of a text")?;
        for delta in self.deltas() {
            delta.share(device, from, to)?;
        }
        self.crowd.mark(to, words);
        self.each_sparse(|sparse| {
            let parts = sparse.parts(from, context, words);
            for (from, to) in parts.into_iter().zip(sparse.parts(to, context, words)) {
                device.copy(from.0, to.0, from.1)?;
            }
            Ok(())
        })
    }

    pub fn empty(&mut self, slot: usize) -> Res<()> {
        self.device.settle()?;
        self.leave(slot);
        self.crowd.agents[slot] = Agent::default();
        let (device, context) = (&self.device, self.context);
        let used = (self.crowd.used[slot].get() + ROUND).next_multiple_of(BLOCK);
        for delta in self.deltas() {
            delta.wipe(device, slot)?;
        }
        self.each_sparse(|sparse| {
            for (start, floats) in sparse.parts(slot, context, used.min(context)) {
                device.clear(start, floats)?;
            }
            Ok(())
        })?;
        device.clear(self.crowd.kept_row(slot), self.config.hidden)?;
        self.crowd.used[slot].set(0);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_copy_takes_the_rows_of_the_ring_just_before_its_place() {
        let rows = |place| rows_before(place).collect::<Vec<_>>();
        assert_eq!(rows(3), [(0, 0), (1, 1), (2, 2)]);
        assert_eq!(rows(16_385), [(0, 14), (1, 15), (2, 0)]);
    }
}
