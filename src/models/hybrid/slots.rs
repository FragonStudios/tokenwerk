use super::{
    Config, Decoder, Device, DeviceBuffer, Holding, Mixer, Model, Res, State, images::Images, ptr,
};

pub(super) struct Checkpoint {
    place: usize,
    states: Vec<State>,
    tail: Option<DeviceBuffer<f32>>,
    tracking: bool,
}

pub(super) struct Slot {
    pub position: usize,
    pub used: usize,
    pub copies: Vec<Checkpoint>,
    pub pending: Option<(usize, usize)>,
    pub next: Option<u32>,
    pub guessed: Option<u32>,
    pub images: Images,
    pub tracking: bool,
    pub tail: Option<DeviceBuffer<f32>>,
}

fn tail(d: &Device, c: &Config) -> Res<Option<DeviceBuffer<f32>>> {
    c.mtp.then(|| d.zeroed(c.hidden)).transpose()
}

fn copy_history<'a>(
    d: &Device,
    states: impl Iterator<Item = (&'a State, &'a State)>,
    tracking: bool,
    from: &Option<DeviceBuffer<f32>>,
    to: &Option<DeviceBuffer<f32>>,
) -> Res<()> {
    for (a, b) in states {
        a.copy_to(d, b)?;
    }
    if tracking && let (Some(from), Some(to)) = (from, to) {
        d.copy(ptr(from), ptr(to), from.len())?;
    }
    Ok(())
}

impl Slot {
    pub fn new(d: &Device, c: &Config) -> Res<Self> {
        Ok(Self {
            position: 0,
            used: 0,
            copies: Vec::new(),
            pending: None,
            next: None,
            guessed: None,
            images: Images::new(c.theta),
            tracking: false,
            tail: tail(d, c)?,
        })
    }

    fn invalidate(&mut self, pos: usize) {
        self.position = pos;
        self.pending = None;
        self.next = None;
        self.guessed = None;
        for other in &mut self.copies {
            if other.place > pos {
                other.place = 0;
            }
        }
    }

    pub fn reset(&mut self, pos: usize) {
        self.invalidate(pos);
        self.images.rewind(pos);
        if pos == 0 {
            self.tracking = false;
        }
    }

    pub fn restart(&mut self, tracking: bool) {
        self.invalidate(0);
        self.tracking = tracking;
    }
}

impl Decoder {
    pub(super) fn select(&mut self, slot: usize) -> Res<()> {
        if slot >= self.slots.len() {
            return Err("unknown hybrid slot".into());
        }
        self.active = slot;
        self.available = 0;
        Ok(())
    }

    fn states(&self, slot: usize) -> impl Iterator<Item = &State> {
        self.layers
            .iter()
            .filter_map(move |layer| match &layer.mixer {
                Mixer::Linear { state, .. } => Some(&state[slot]),
                Mixer::Full { .. } => None,
            })
    }

    pub(super) fn reserve(&mut self, copies: usize) -> Res<Holding> {
        let mut saved = Vec::new();
        for i in 0..self.slots.len() {
            let mut checkpoints = Vec::new();
            for _ in 0..copies {
                let states = self
                    .states(i)
                    .map(|_| State::new(&self.device, self.cfg.delta))
                    .collect::<Res<_>>()?;
                checkpoints.push(Checkpoint {
                    place: 0,
                    states,
                    tail: tail(&self.device, &self.cfg)?,
                    tracking: false,
                });
            }
            saved.push(checkpoints);
        }
        for (s, list) in self.slots.iter_mut().zip(saved) {
            s.copies = list;
            s.pending = None;
        }
        Ok(Holding {
            copies,
            grain: self.chunk(),
            rest: 1,
        })
    }

    pub(super) fn save(&mut self, slot: usize, copy: usize, place: usize) -> Res<()> {
        let s = &self.slots[slot];
        let saved = &s.copies[copy];
        copy_history(
            &self.device,
            self.states(slot).zip(&saved.states),
            s.tracking,
            &s.tail,
            &saved.tail,
        )?;
        let s = &mut self.slots[slot];
        s.copies[copy].tracking = s.tracking;
        s.copies[copy].place = place;
        Ok(())
    }

    pub(super) fn restore(&mut self, slot: usize, copy: usize, place: usize) -> Res<()> {
        self.select(slot)?;
        let s = &self.slots[slot];
        let saved = s.copies.get(copy).ok_or("unknown hybrid checkpoint")?;
        if place == 0 || place != saved.place {
            return Err("invalid hybrid checkpoint position".into());
        }
        copy_history(
            &self.device,
            saved.states.iter().zip(self.states(slot)),
            saved.tracking,
            &saved.tail,
            &s.tail,
        )?;
        self.slots[slot].tracking = saved.tracking;
        self.slots[slot].reset(place);
        Ok(())
    }

    pub(super) fn copy_prefix(&mut self, from: usize, to: usize, words: usize) -> Res<()> {
        if from == to
            || from >= self.slots.len()
            || to >= self.slots.len()
            || words == 0
            || words > self.slots[from].position
            || !self.slots[from].copies.iter().any(|s| s.place == words)
        {
            return Err("invalid hybrid prefix".into());
        }
        let d = &self.device;
        self.slots[to].reset(0);
        self.slots[to].used = self.slots[to].used.max(words);
        for layer in &self.layers {
            if let Mixer::Full { cache, .. } = &layer.mixer {
                cache[from].copy_prefix(d, &cache[to], words)?;
            }
        }
        if let Some(draft) = &self.mtp
            && let Mixer::Full { cache, .. } = &draft.layer.mixer
            && words > 1
        {
            cache[from].copy_prefix(d, &cache[to], words - 1)?;
        }
        for i in 0..self.slots[from].copies.len() {
            let saved = &self.slots[from].copies[i];
            if saved.place == 0 || saved.place > words {
                continue;
            }
            let dest = &self.slots[to].copies[i];
            copy_history(
                d,
                saved.states.iter().zip(&dest.states),
                saved.tracking,
                &saved.tail,
                &dest.tail,
            )?;
            let (place, tracking) = (saved.place, saved.tracking);
            let dest = &mut self.slots[to].copies[i];
            dest.tracking = tracking;
            dest.place = place;
        }
        self.slots[to].images = self.slots[from].images.prefix(words);
        Ok(())
    }

    pub(super) fn clear_slot(&mut self, slot: usize) -> Res<()> {
        self.begin(slot)?;
        let d = &self.device;
        let s = &self.slots[slot];
        d.clear(ptr(&self.ids).cast(), self.ids.len())?;
        for layer in self.layers.iter().chain(self.mtp.iter().map(|m| &m.layer)) {
            match &layer.mixer {
                Mixer::Full { cache, .. } => cache[slot].clear(d, s.used)?,
                Mixer::Linear { state, trial, .. } => {
                    state[slot].clear(d)?;
                    if let Some(t) = trial.get(slot) {
                        t.clear(d)?;
                    }
                }
            }
        }
        for saved in &s.copies {
            for state in &saved.states {
                state.clear(d)?;
            }
        }
        for tail in s
            .tail
            .iter()
            .chain(s.copies.iter().filter_map(|saved| saved.tail.as_ref()))
        {
            d.clear(ptr(tail), tail.len())?;
        }
        self.slots[slot].used = 0;
        Ok(())
    }
}
