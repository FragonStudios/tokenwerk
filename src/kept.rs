use std::cmp::Reverse;

#[derive(Clone, PartialEq, Eq)]
pub struct Owner(Box<[u8]>);

impl Owner {
    pub fn new(name: &[u8]) -> Option<Self> {
        (!name.is_empty()).then(|| Self(name.into()))
    }
}

#[derive(Default)]
pub struct Prompt {
    pub images: Vec<crate::picture::Placed>,
    pub words: Vec<u32>,
    pub opening: usize,
    pub is_turn: bool,
    pub owner: Option<Owner>,
}

#[derive(Clone, Copy)]
pub struct Holding {
    pub copies: usize,
    pub grain: usize,
    pub rest: usize,
}

impl Holding {
    pub const NOTHING: Self = Self {
        copies: 0,
        grain: 1,
        rest: 1,
    };

    pub fn least(&self) -> usize {
        self.rest.next_multiple_of(self.grain)
    }

    pub fn part(&self, size: usize) -> usize {
        let least = self.least() + self.grain;
        size.max(least).next_multiple_of(self.grain)
    }
}

pub const COPIES: usize = 4;
const APART: usize = 16_384;
const SHORTEST: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Copy {
    place: usize,
    number: usize,
    is_turn: bool,
}

struct Memory {
    images: Vec<(usize, [u8; 32])>,
    owner: Owner,
    words: Vec<u32>,
    open: usize,
    is_turn: bool,
    copies: Vec<Copy>,
    since: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Found {
    pub slot: usize,
    pub number: usize,
    pub place: usize,
    goes_on: bool,
}

pub struct Kept {
    memories: Vec<Option<Memory>>,
    pub holding: Holding,
    age: f64,
    pub apart: usize,
    pub shortest: usize,
}

impl Memory {
    fn found(&self, slot: usize, prompt: &Prompt, limit: usize) -> Option<Found> {
        let mut most = (limit + 1).min(prompt.words.len()).min(self.words.len());
        let same = self
            .images
            .iter()
            .zip(&prompt.images)
            .take_while(|((at, digest), image)| {
                *at == image.start && *digest == image.picture.digest
            })
            .count();
        if let Some((at, _)) = self.images.get(same) {
            most = most.min(*at);
        }
        if let Some(image) = prompt.images.get(same) {
            most = most.min(image.start);
        }
        let mut matched = None;
        let mut start = 0;
        for copy in &self.copies {
            let end = copy.place + 1;
            if end > most || self.words[start..end] != prompt.words[start..end] {
                break;
            }
            matched = Some(copy);
            start = end;
        }
        let copy = matched?;
        Some(Found {
            slot,
            number: copy.number,
            place: copy.place,
            goes_on: !self
                .copies
                .iter()
                .any(|c| c.is_turn && c.place > copy.place),
        })
    }

    fn make_room(&mut self, place: usize, most: usize) -> usize {
        let is_used = |number| self.copies.iter().any(|copy| copy.number == number);
        if let Some(number) = (0..most).find(|&number| !is_used(number)) {
            return number;
        }
        let turn = self.copies.iter().rposition(|copy| copy.is_turn);
        let at = |i: usize| self.copies.get(i).map_or(place, |copy| copy.place);
        let cost = |i: usize| {
            let before = i.checked_sub(1).map_or(0, at);
            (at(i + 1) - before) as f64 / (place - before) as f64
        };
        let old = (0..self.copies.len()).filter(|&i| most < 2 || Some(i) != turn);
        let least = old.min_by(|&a, &b| cost(a).total_cmp(&cost(b)));
        self.copies.remove(least.unwrap_or(0)).number
    }
}

impl Kept {
    pub fn new(slots: usize, holding: Holding, age: f64) -> Self {
        Self {
            memories: (0..slots).map(|_| None).collect(),
            holding,
            age,
            apart: APART,
            shortest: SHORTEST,
        }
    }

    fn last(&self, words: usize) -> usize {
        let Holding { grain, rest, .. } = self.holding;
        words.saturating_sub(rest) / grain * grain
    }

    pub fn find(&self, prompt: &Prompt, is_idle: impl Fn(usize) -> bool) -> Option<Found> {
        let owner = prompt.owner.as_ref()?;
        let own = |(slot, memory): (usize, &Option<Memory>)| {
            let memory = memory.as_ref().filter(|memory| memory.owner == *owner)?;
            memory.found(slot, prompt, self.last(prompt.words.len()))
        };
        let all = self.memories.iter().enumerate().filter_map(own);
        all.max_by_key(|found| (found.place, is_idle(found.slot), found.goes_on))
    }

    pub fn room(&self, found: Option<Found>, is_idle: impl Fn(usize) -> bool) -> Option<usize> {
        let goes_on = found.filter(|found| found.goes_on && is_idle(found.slot));
        let since = |slot: usize| self.memories[slot].as_ref().map_or(-1.0, |m| m.since);
        let idle = (0..self.memories.len()).filter(|&slot| is_idle(slot));
        let first = || {
            let turn = |slot: usize| {
                let held = self.held_with(slot);
                (held > 0, Reverse(held))
            };
            idle.min_by(|&a, &b| {
                let order = turn(a).cmp(&turn(b));
                order.then(since(a).total_cmp(&since(b)))
            })
        };
        goes_on.map(|found| found.slot).or_else(first)
    }

    fn held_with(&self, slot: usize) -> usize {
        let Some(own) = &self.memories[slot] else {
            return 0;
        };
        let all = self.memories.iter().flatten();
        all.filter(|memory| memory.owner == own.owner).count()
    }

    pub fn open(&mut self, slot: usize, prompt: &Prompt, found: Option<Found>) {
        let Some(owner) = prompt.owner.as_ref().filter(|_| self.holding.copies > 0) else {
            self.forget(slot);
            return;
        };
        let of = |found: Found| self.memories[found.slot].as_ref().map(|m| (found, m));
        let copies = found.and_then(of).map(|(found, memory)| {
            let below = memory.copies.iter().filter(|c| c.place <= found.place);
            below.copied().collect()
        });
        let words = prompt.words.len();
        let open = self.last(words + self.holding.rest - prompt.opening.min(words));
        let open = open.min(self.last(words));
        let mut saved = found
            .filter(|f| f.slot == slot)
            .and_then(|f| {
                let mut saved = self.memories[slot].take()?.words;
                saved.truncate(f.place + 1);
                Some(saved)
            })
            .unwrap_or_default();
        saved.extend_from_slice(&prompt.words[saved.len()..]);
        self.memories[slot] = Some(Memory {
            owner: owner.clone(),
            images: prompt
                .images
                .iter()
                .map(|i| (i.start, i.picture.digest))
                .collect(),
            words: saved,
            open: if open < self.shortest { 0 } else { open },
            is_turn: prompt.is_turn,
            copies: copies.unwrap_or_default(),
            since: 0.0,
        });
    }

    pub fn wants(&mut self, slot: usize, from: usize, end: usize) -> Option<(usize, usize)> {
        let memory = self.memories[slot]
            .as_mut()
            .filter(|_| self.holding.copies > 0)?;
        let last = memory.copies.last().map_or(0, |copy| copy.place);
        let is_far = end < memory.open && end >= last + self.apart;
        let place = match from < memory.open && memory.open <= end {
            true => memory.open,
            false if is_far && end.is_multiple_of(self.holding.grain) => end,
            false => return None,
        };
        Some((memory.make_room(place, self.holding.copies), place))
    }

    pub fn took(&mut self, slot: usize, (number, place): (usize, usize)) {
        if let Some(memory) = &mut self.memories[slot] {
            let is_turn = memory.is_turn && place == memory.open;
            memory.copies.push(Copy {
                place,
                number,
                is_turn,
            });
        }
    }

    pub fn close(&mut self, slot: usize, now: f64) -> bool {
        let is_kept = |memory: &Memory| !memory.copies.is_empty();
        let kept = self.memories[slot].take().filter(is_kept);
        self.memories[slot] = kept.map(|memory| Memory {
            since: now,
            ..memory
        });
        self.memories[slot].is_some()
    }

    pub fn forget(&mut self, slot: usize) {
        self.memories[slot] = None;
    }

    pub fn holds(&self, slot: usize) -> bool {
        self.memories[slot].is_some()
    }

    pub fn left(&self, slot: usize, now: f64) -> Option<f64> {
        let memory = self.memories[slot].as_ref()?;
        Some(memory.since + self.age - now)
    }
}

#[cfg(test)]
mod tests;
