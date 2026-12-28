use crate::kept::{Found, Kept, Prompt};
use crate::models::Model;
use crate::rounds::{Offer, Writer, Writing};
use crate::setting::Reading;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::{Duration, Instant};

type Res<T> = Result<T, Box<dyn std::error::Error>>;
pub type News = Vec<(usize, Res<Vec<u32>>)>;

pub const PART: usize = 2048;
pub const PAUSE: f64 = 0.5;
const SOON: f64 = 0.01;
const PAUSES_LENT: f64 = 8.0;

pub struct Rules {
    pub alone: Writing,
    pub together: Vec<Writing>,
    pub reading: Reading,
    pub part: usize,
    pub pause: f64,
}

impl Rules {
    pub fn drafts(&self, slots: usize) -> usize {
        self.together
            .iter()
            .take(slots)
            .skip(1)
            .fold(self.alone.guessing.most, |n, r| n.max(r.guessing.most))
    }
}

struct Text {
    prompt: Vec<u32>,
    pending: Vec<crate::picture::Placed>,
    excluded: Vec<std::ops::Range<usize>>,
    read: usize,
    writer: Option<Writer>,
    number: u64,
}

impl Text {
    fn needs_image(&self, count: usize) -> bool {
        self.pending
            .last()
            .is_some_and(|i| i.start <= self.read + count)
    }

    fn rest(&self) -> usize {
        self.prompt.len() - self.read
    }
}

pub struct Sharing {
    clock: Box<dyn Fn() -> f64>,
    texts: Vec<Option<Text>>,
    kept: Kept,
    is_dirty: Vec<bool>,
    rules: Rules,
    begun: u64,
    owed: f64,
    lent: f64,
    waited: f64,
    pace: f64,
    fastest: f64,
    is_short_next: bool,
    writers: usize,
}

fn guarded<T>(work: impl FnOnce() -> Res<T>) -> Res<T> {
    let done = catch_unwind(AssertUnwindSafe(work));
    done.unwrap_or_else(|_| Err("the engine failed at this request".into()))
}

pub fn size_of_part(rest: usize, size: usize, most: usize, least: usize) -> usize {
    let size = size.min(most);
    match rest <= (size + size / 4).min(most) {
        true => rest,
        false if size > least && rest - size < least => size - least,
        false => size,
    }
}

impl Sharing {
    pub fn new(slots: usize, rules: Rules, kept: Kept) -> Self {
        let start = Instant::now();
        let part = kept.holding.part(rules.part);
        Self {
            clock: Box::new(move || start.elapsed().as_secs_f64()),
            texts: (0..slots).map(|_| None).collect(),
            kept,
            is_dirty: vec![false; slots],
            rules: Rules { part, ..rules },
            begun: 0,
            owed: 0.0,
            lent: 0.0,
            waited: 0.0,
            pace: f64::INFINITY,
            fastest: f64::INFINITY,
            is_short_next: false,
            writers: 0,
        }
    }

    pub fn has_room(&self) -> bool {
        self.texts.iter().any(Option::is_none)
    }

    pub fn begin(&mut self, m: &mut dyn Model, prompt: Prompt) -> Res<(usize, usize)> {
        if prompt.words.is_empty() {
            return Err("nothing to read".into());
        }
        self.tidy(m);
        let is_idle = |slot: usize| self.texts[slot].is_none();
        let found = self.kept.find(&prompt, is_idle);
        let slot = self.kept.room(found, is_idle);
        let slot = slot.ok_or("every slot is taken")?;
        if let Err(why) = guarded(|| self.make_ready(m, slot, &prompt.words, found)) {
            self.forget(m, slot);
            return Err(why);
        }
        self.kept.open(slot, &prompt, found);
        let mut excluded = Vec::new();
        for image in &prompt.images {
            excluded.push(image.start..image.start + image.picture.plan.tokens());
        }
        self.begun += 1;
        let read = found.map_or(0, |found| found.place);
        let mut pending = prompt.images;
        pending.retain(|i| i.start + i.picture.plan.tokens() > read + 1);
        pending.reverse();
        self.texts[slot] = Some(Text {
            pending,
            excluded,
            prompt: prompt.words,
            read,
            writer: None,
            number: self.begun,
        });
        Ok((slot, read))
    }

    fn make_ready(
        &mut self,
        m: &mut dyn Model,
        slot: usize,
        words: &[u32],
        found: Option<Found>,
    ) -> Res<()> {
        let from = found.map(|found| found.slot);
        if from != Some(slot) {
            if self.is_dirty[slot] {
                self.kept.forget(slot);
                m.wipe(slot)?;
            }
            self.is_dirty[slot] = true;
            m.begin(slot)?;
        }
        let Some(Found { number, place, .. }) = found else {
            return Ok(());
        };
        if let Some(from) = from.filter(|&from| from != slot) {
            m.share(from, slot, place)?;
        }
        m.go_back(slot, number, &words[..place])
    }

    pub fn kept(&self) -> usize {
        let idle = (0..self.texts.len()).filter(|&slot| self.texts[slot].is_none());
        idle.filter(|&slot| self.kept.holds(slot)).count()
    }

    fn forget(&mut self, m: &mut dyn Model, slot: usize) {
        self.kept.forget(slot);
        match guarded(|| m.wipe(slot)) {
            Ok(()) => self.is_dirty[slot] = false,
            Err(why) => eprintln!("slot {slot} was not cleared: {why}"),
        }
    }

    pub fn tidy(&mut self, m: &mut dyn Model) -> Option<Duration> {
        let now = (self.clock)();
        let mut next: Option<f64> = None;
        for slot in 0..self.texts.len() {
            let left = self.kept.left(slot, now);
            match left.filter(|_| self.texts[slot].is_none()) {
                Some(left) if left <= 0.0 => self.forget(m, slot),
                Some(left) => next = Some(next.map_or(left, |next| next.min(left))),
                None => {}
            }
        }
        next.map(|left| Duration::from_secs_f64(left.max(SOON)))
    }

    pub fn end(&mut self, m: &mut dyn Model, slot: usize) {
        self.close(m, slot, true);
    }

    fn close(&mut self, m: &mut dyn Model, slot: usize, is_sound: bool) {
        if self.texts[slot].take().is_none() {
            return;
        }
        m.end(slot);
        if !(is_sound && self.kept.close(slot, (self.clock)())) {
            self.forget(m, slot);
        }
    }

    pub fn step(&mut self, m: &mut dyn Model) -> News {
        let slots = |is_writing: bool| {
            let texts = self.texts.iter().enumerate();
            let own = move |(slot, text): (usize, &Option<Text>)| {
                let text = text.as_ref()?;
                (text.writer.is_some() == is_writing).then_some(slot)
            };
            texts.filter_map(own).collect::<Vec<usize>>()
        };
        let (readers, writers) = (slots(false), slots(true));
        if writers.is_empty() {
            (self.waited, self.owed, self.lent) = (0.0, 0.0, 0.0);
        }
        let news = match (self.next_reader(m, &readers), writers.is_empty()) {
            (None, true) => return Vec::new(),
            (Some(slot), true) => self.read(m, slot, false),
            (Some(slot), false) if self.is_time_to_read(m, slot) => self.read(m, slot, true),
            _ => {
                let start = (self.clock)();
                let news = self.write(m, &writers);
                let time = (self.clock)() - start;
                self.owed = (self.owed - time).max(0.0);
                self.lent = (self.lent - time).max(0.0);
                self.waited = 0.0;
                news
            }
        };
        for (slot, _) in news.iter().filter(|(_, new)| new.is_err()) {
            self.close(m, *slot, false);
        }
        news
    }

    fn is_time_to_read(&self, m: &dyn Model, slot: usize) -> bool {
        if self.waited == 0.0 {
            return true;
        }
        let count = self.next_part(m, slot, true);
        let next = self.fastest + count as f64 * self.pace;
        self.waited + next <= self.rules.pause
            && !self.texts[slot]
                .as_ref()
                .is_some_and(|t| t.needs_image(count))
    }

    fn next_part(&self, m: &dyn Model, slot: usize, is_beside: bool) -> usize {
        let rest = self.texts[slot].as_ref().map_or(0, Text::rest);
        let most = m.chunk();
        let size = if is_beside { self.rules.part } else { most };
        size_of_part(rest, size, most, self.kept.holding.least())
    }

    fn next_reader(&self, m: &dyn Model, readers: &[usize]) -> Option<usize> {
        let text = |slot: &usize| self.texts[*slot].as_ref();
        let age = |slot: &usize| text(slot).map(|t| t.number);
        let rest = |slot: &usize| (text(slot).map(Text::rest), age(slot));
        let ends = |slot: &usize| rest(slot).0 == Some(self.next_part(m, *slot, true));
        let is_lending = self.lent <= PAUSES_LENT * self.rules.pause;
        let ready = readers.iter().copied().filter(|_| is_lending);
        let ready = ready.filter(|slot| self.owed <= 0.0 || ends(slot));
        match self.is_short_next {
            true => ready.min_by_key(rest),
            false => ready.min_by_key(age),
        }
    }

    fn read(&mut self, m: &mut dyn Model, slot: usize, is_beside: bool) -> News {
        self.is_short_next = !self.is_short_next;
        let (start, rule) = ((self.clock)(), self.rules.alone);
        let count = self.next_part(m, slot, is_beside);
        let Some(text) = &mut self.texts[slot] else {
            return Vec::new();
        };
        let preparing = text.needs_image(count);
        let mut read = || {
            if preparing {
                let image = text.pending.pop().unwrap();
                m.place_image(slot, &image)?;
                return Ok(Vec::new());
            }
            let pos = text.read;
            let after = text.prompt.get(pos + count).copied();
            let copy = self.kept.wants(slot, pos, pos + count);
            if let Some((number, place)) = copy {
                m.keep(slot, number, place)?;
            }
            let first = m.read_part(slot, &text.prompt[pos..pos + count], pos, after)?;
            if is_beside || copy.is_some() {
                m.pause()?;
            }
            if let Some(copy) = copy {
                self.kept.took(slot, copy);
            }
            text.read += count;
            if let Some(first) = first {
                for range in &text.excluded {
                    text.prompt[range.clone()].fill(crate::repeats::SKIP);
                }
                text.writer = Some(Writer::new(&text.prompt, first, rule));
            }
            Ok(first.into_iter().collect())
        };
        let news = guarded(&mut read);
        let time = (self.clock)() - start;
        if is_beside {
            let is_part = self.texts[slot].as_ref().is_some_and(|t| t.rest() > 0);
            self.owed += if is_part { time } else { 0.0 };
            self.lent += time;
            self.waited += time;
        }
        if news.is_ok() && !preparing {
            self.pace = self.pace.min(time / count.max(1) as f64);
            self.fastest = self.fastest.min(time);
        }
        vec![(slot, news)]
    }

    fn write(&mut self, m: &mut dyn Model, writers: &[usize]) -> News {
        if let &[slot] = writers {
            return vec![(slot, guarded(|| self.round(m, slot)))];
        }
        let rule = self.rules.together.get(writers.len() - 1);
        let Writing { guessing, copying } = rule.copied().unwrap_or(Writing::PLAIN);
        let offer = |&slot: &usize| {
            let writer = self.texts[slot].as_ref().and_then(|t| t.writer.as_ref());
            writer.map_or(Offer::default(), |writer| writer.offer(&copying))
        };
        let offers: Vec<Offer> = writers.iter().map(offer).collect();
        let news = guarded(|| {
            if self.writers != writers.len() {
                m.tune_crowd(guessing, self.rules.reading)?;
                self.writers = writers.len();
            }
            m.beat(writers, &offers)
        });
        let news = match news {
            Ok(news) => news,
            Err(why) => {
                let why = why.to_string();
                writers.iter().map(|_| Err(why.clone().into())).collect()
            }
        };
        for (&slot, new) in writers.iter().zip(&news) {
            let writer = self.texts[slot].as_mut().and_then(|t| t.writer.as_mut());
            if let (Some(writer), Ok(new)) = (writer, new) {
                writer.took(new);
            }
        }
        writers.iter().copied().zip(news).collect()
    }

    fn round(&mut self, m: &mut dyn Model, slot: usize) -> Res<Vec<u32>> {
        let writer = self.texts[slot].as_mut().and_then(|t| t.writer.as_mut());
        m.alone(slot)?;
        writer.ok_or("this text does not write yet")?.round(m)
    }
}

#[cfg(test)]
mod owners;
#[cfg(test)]
mod tests;
