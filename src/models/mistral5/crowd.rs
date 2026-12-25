use super::drafter::{DRAFTS, Drafter, TOGETHER};
use super::rows::Parts;
use super::{Beat, Mistral5, WINDOW};
use crate::device::{Device, Res, ptr};
use crate::kernels::search::SEARCHED;
use crate::kernels::{ADD, ROUND, ROW_WORDS, TOP, delta};
use crate::rounds::{Guessing, Offer, ROWS_TOGETHER, share_out};
use crate::setting::Reading;
use crate::thin::Thin;
use cuda_core::DeviceBuffer;
use std::cell::{Cell, RefCell};
use std::ptr::null;
use std::sync::Once;
use std::time::Instant;

pub const MOST_ROWS: usize = ROWS_TOGETHER;
const REPLAYS: usize = 8;
static TOLD: Once = Once::new();

pub fn home(agent: usize) -> usize {
    ROUND + agent
}

pub fn rows_of(agents: usize) -> usize {
    if agents > 1 { MOST_ROWS } else { ROUND }
}

pub fn guessing(agents: usize) -> Guessing {
    Guessing {
        most: DRAFTS.min((MOST_ROWS / agents.max(1)).saturating_sub(1)),
        ..TOGETHER
    }
}

#[derive(Default)]
pub struct Agent {
    pub tokens: Vec<u32>,
    pub log: (usize, usize),
    pub next: Option<(u32, f32)>,
    pub lost: Option<String>,
    pub is_cut: bool,
}

impl Agent {
    pub fn plan((start, held): (usize, usize), is_kept: bool) -> u32 {
        (start << 4 | held << 8 | (is_kept as usize) << 12) as u32
    }

    fn is_full(&self, rows: usize) -> bool {
        self.log.1 + rows.max(WINDOW) > REPLAYS
    }

    fn accept(&mut self, new: &[u32], rows: usize) {
        let (first, held) = self.log;
        self.log = match self.is_full(rows) {
            true => ((first + held) % delta::LOG, new.len()),
            false => (first, held + new.len()),
        };
        self.tokens.extend(new);
    }
}

pub struct Crowd {
    pub agent: Cell<usize>,
    pub alone: Option<usize>,
    groups_used: Cell<usize>,
    looks_used: Cell<usize>,
    longest: Cell<usize>,
    table: RefCell<DeviceBuffer<u32>>,
    pub groups: RefCell<DeviceBuffer<u32>>,
    looks: RefCell<DeviceBuffer<u32>>,
    kept: DeviceBuffer<f32>,
    best: DeviceBuffer<u32>,
    winners: DeviceBuffer<u32>,
    pub agents: Vec<Agent>,
    pub used: Vec<Cell<usize>>,
    ones: DeviceBuffer<f32>,
    places: RefCell<DeviceBuffer<u32>>,
    pub thin: Option<Thin>,
    pub rule: Guessing,
    pub last: Beat,
}

struct Row {
    agent: usize,
    token: u32,
    place: usize,
}

impl Crowd {
    pub fn new(device: &Device, most: usize, hidden: usize, thin: Option<Thin>) -> Res<Self> {
        let rows = if most > 1 { MOST_ROWS } else { 1 };
        let vocab = device.logits.len() / crate::device::MOST_ROWS;
        Ok(Self {
            agent: Cell::new(0),
            alone: None,
            groups_used: Cell::new(0),
            looks_used: Cell::new(0),
            longest: Cell::new(0),
            table: RefCell::new(device.zeroed(MOST_ROWS * ROW_WORDS)?),
            groups: RefCell::new(device.zeroed(MOST_ROWS * ROW_WORDS)?),
            looks: RefCell::new(device.zeroed(MOST_ROWS * ROW_WORDS)?),
            kept: device.zeroed(most * hidden)?,
            best: device.zeroed(rows * vocab / 8)?,
            winners: device.zeroed(MOST_ROWS)?,
            agents: (0..most).map(|_| Agent::default()).collect(),
            used: vec![Cell::new(0); most],
            ones: device.vector(&[1.0; MOST_ROWS])?,
            places: RefCell::new(device.zeroed(MOST_ROWS)?),
            thin,
            rule: Guessing::OFF,
            last: Beat::default(),
        })
    }

    pub fn mark(&self, agent: usize, end: usize) {
        let used = &self.used[agent];
        used.set(used.get().max(end));
    }

    pub fn window(&self) -> usize {
        if self.is_running() { WINDOW } else { ROUND }
    }

    pub fn is_running(&self) -> bool {
        self.groups_used.get() > 0
    }

    pub fn stop(&self) {
        self.groups_used.set(0);
    }

    pub fn table(&self) -> *const u32 {
        if self.is_running() {
            ptr(&self.table.borrow())
        } else {
            null()
        }
    }

    pub fn groups(&self) -> Option<(*const u32, usize)> {
        let groups = || ptr(&self.groups.borrow()) as *const u32;
        self.is_running()
            .then(|| (groups(), self.groups_used.get()))
    }

    pub fn looks(&self) -> Option<(*const u32, usize)> {
        let looks = || ptr(&self.looks.borrow()) as *const u32;
        self.is_running().then(|| (looks(), self.looks_used.get()))
    }

    pub fn longest(&self) -> Option<usize> {
        self.is_running().then_some(self.longest.get())
    }

    pub fn kept_row(&self, agent: usize) -> *mut f32 {
        let hidden = self.kept.len() / self.agents.len();
        unsafe { ptr(&self.kept).add(agent * hidden) }
    }

    pub fn unfit(&self, slot: usize, context: usize) -> Option<String> {
        let Some(agent) = self.agents.get(slot) else {
            return Some(format!("slot {slot}: there are {}", self.agents.len()));
        };
        let is_full = agent.tokens.len() > context;
        let full = || is_full.then(|| format!("the text is longer than {context}"));
        agent.lost.clone().or_else(full)
    }
}

impl Mistral5 {
    pub fn set_crowd(&mut self, rule: Guessing, reading: Reading) {
        TOLD.call_once(|| eprintln!("several agents guess up to {DRAFTS} words"));
        self.crowd.rule = Guessing {
            most: rule.most.min(DRAFTS),
            ..rule
        };
        self.set_reading(reading);
    }

    pub fn guesses_of(&self, d: &Drafter, rows: &[u32]) -> Res<Vec<(u32, f32)>> {
        let thin = self.crowd.thin.as_ref().ok_or("no word list for guesses")?;
        thin.guess(&self.device, &self.output, ptr(&d.drafted.values), rows)
    }

    fn draft_rows(&self, rows: &[Row], from: *const f32, places: &[u32]) -> Res<()> {
        self.lay_out(rows)?;
        let done = self.draft_laid_out(rows.len(), from, places);
        self.crowd.stop();
        done
    }

    fn draft_laid_out(&self, tokens: usize, from: *const f32, places: &[u32]) -> Res<()> {
        let d = self.drafter.borrow();
        let mut all = places.to_vec();
        all.resize(MOST_ROWS, 0);
        self.crowd
            .places
            .borrow_mut()
            .copy_from_host(&self.device.stream, &all)?;
        let places = ptr(&self.crowd.places.borrow());
        let states = Parts {
            places,
            ..Parts::single(from)
        };
        self.mix(tokens, states, &self.crowd.ones, &d.state_norm, &d.entered)?;
        self.embed_drafts(tokens, ptr(&self.ids.borrow()), &d)?;
        self.linear(tokens, "enter", &d.enter[1], &d.entered, ptr(&d.base), ADD)?;
        self.draft_on(tokens, 0, &d)
    }

    fn lay_out(&self, rows: &[Row]) -> Res<()> {
        if let Some(row) = rows.iter().find(|row| row.place >= self.context) {
            return Err(format!("agent {} is longer than {}", row.agent, self.context).into());
        }
        let (mut table, mut groups, mut looks) = (Vec::new(), Vec::new(), Vec::new());
        for own in rows.chunk_by(|a, b| a.agent == b.agent) {
            let (agent, first) = (own[0].agent, table.len());
            let a = &self.crowd.agents[agent];
            let plan = Agent::plan(a.log, a.is_full(own.len()));
            groups.push([agent, first, own.len(), plan as usize]);
            looks.extend(parts_of(agent, first, own.len()));
            table.extend(own.iter().map(|row| [first, row.place, agent, 0]));
            own.iter()
                .for_each(|row| self.crowd.mark(agent, row.place + 1));
        }
        self.crowd.groups_used.set(groups.len());
        self.crowd.looks_used.set(looks.len());
        let last = rows.iter().map(|row| row.place + 1).max();
        self.crowd.longest.set(last.unwrap_or(0));
        let there = [&self.crowd.table, &self.crowd.groups, &self.crowd.looks];
        for (there, own) in there.into_iter().zip([table, groups, looks]) {
            let mut own: Vec<u32> = own.into_iter().flatten().map(|v| v as u32).collect();
            own.resize(MOST_ROWS * ROW_WORDS, 0);
            there
                .borrow_mut()
                .copy_from_host(&self.device.stream, &own)?;
        }
        let ids: Vec<u32> = rows.iter().map(|row| row.token).collect();
        self.upload_ids(&ids)
    }

    fn windows(&mut self, slots: &[usize], offers: &[Offer]) -> Res<Vec<Vec<(u32, f32)>>> {
        let Guessing { most, keep, go_on } = self.crowd.rule;
        let most = most.min((MOST_ROWS / slots.len()).saturating_sub(1));
        let left = |slot: usize| self.context - self.crowd.agents[slot].tokens.len();
        let copied: Vec<Vec<(u32, f32)>> = slots
            .iter()
            .zip(offers)
            .map(|(&slot, offer)| {
                let next = self.crowd.agents[slot].next.map(|next| next.0);
                copied(offer, next, left(slot).min(ROUND - 1))
            })
            .collect();
        let most: Vec<usize> = slots
            .iter()
            .zip(&copied)
            .map(|(&slot, copied)| match copied.is_empty() {
                true => most.min(left(slot)),
                false => 0,
            })
            .collect();
        let first = slots.iter().zip(&most).map(|(&slot, &most)| {
            let next = self.crowd.agents[slot].next;
            let next = next.filter(|n| most > 0 && n.1 >= keep);
            next.into_iter().collect()
        });
        let mut windows: Vec<Vec<(u32, f32)>> = first.collect();
        let mut leads: Vec<Option<u32>> = slots.iter().map(|&slot| Some(slot as u32)).collect();
        let mut from = self.crowd.kept_row(0) as *const f32;
        for k in 1..most.iter().copied().max().unwrap_or(0) {
            let (mut rows, mut places, mut owners) = (Vec::new(), Vec::new(), Vec::new());
            for (i, &agent) in slots.iter().enumerate().filter(|(i, _)| k < most[*i]) {
                let last = windows[i].get(k - 1).filter(|guess| guess.1 >= go_on);
                if let (Some(lead), Some(&(token, _))) = (leads[i], last) {
                    let place = self.crowd.agents[agent].tokens.len() - 1 + k - 1;
                    rows.push(Row {
                        agent,
                        token,
                        place,
                    });
                    places.push(lead);
                    owners.push(i);
                }
            }
            if rows.is_empty() {
                break;
            }
            self.crowd.last.steps += 1;
            self.crowd.last.drafted += rows.len();
            self.draft_rows(&rows, from, &places)?;
            from = ptr(&self.drafter.borrow().drafted.values);
            let picks: Vec<u32> = (0..rows.len() as u32).collect();
            let found = self.guesses_of(&self.drafter.borrow(), &picks)?;
            leads.fill(None);
            for ((row, i), (token, chance)) in owners.into_iter().enumerate().zip(found) {
                let chance = chance * windows[i][k - 1].1;
                if chance >= keep {
                    windows[i].push((token, chance));
                    leads[i] = Some(row as u32);
                }
            }
        }
        for (window, copied) in windows.iter_mut().zip(copied) {
            window.extend(copied);
        }
        let chances = |window: &Vec<(u32, f32)>| window.iter().map(|word| word.1).collect();
        let chances: Vec<Vec<f32>> = windows.iter().map(chances).collect();
        let counts = share_out(MOST_ROWS - slots.len(), &chances);
        for (window, count) in windows.iter_mut().zip(counts) {
            window.truncate(count);
        }
        Ok(windows)
    }

    pub fn crowd_beat(&mut self, asked: &[usize], offers: &[Offer]) -> Res<Vec<Res<Vec<u32>>>> {
        let start = Instant::now();
        self.park();
        self.crowd.agent.set(0);
        self.crowd.last = Beat::default();
        let unfit = |&slot: &usize| match self.crowd.unfit(slot, self.context) {
            None if self.crowd.agents[slot].tokens.is_empty() => Some("nothing to go on".into()),
            why => why,
        };
        let unfit: Vec<Option<String>> = asked.iter().map(unfit).collect();
        let offers = offers
            .iter()
            .cloned()
            .chain(std::iter::repeat_with(Offer::default));
        let all = asked.iter().copied().zip(offers).zip(&unfit);
        let fit = all.filter(|(_, why)| why.is_none()).map(|(own, _)| own);
        let (slots, offers): (Vec<usize>, Vec<Offer>) = fit.unzip();
        let mut found = match slots.len() {
            0 => Vec::new(),
            1..=MOST_ROWS => self.beat_of(&slots, &offers, start)?,
            _ => return Err(format!("room for {MOST_ROWS} texts").into()),
        }
        .into_iter();
        let own = |why: Option<String>| match why {
            Some(why) => Err(why.into()),
            None => found.next().unwrap_or(Err("no row for this text".into())),
        };
        Ok(unfit.into_iter().map(own).collect())
    }

    fn beat_of(
        &mut self,
        slots: &[usize],
        offers: &[Offer],
        start: Instant,
    ) -> Res<Vec<Res<Vec<u32>>>> {
        let windows = self.windows(slots, offers)?;
        self.crowd.last.ahead = start.elapsed().as_secs_f64();
        let mut rows = Vec::new();
        for (&agent, window) in slots.iter().zip(&windows) {
            let words = &self.crowd.agents[agent].tokens;
            let first = words.len() - 1;
            let guesses = window.iter().map(|guess| guess.0);
            let tokens = words[first..].iter().copied().chain(guesses);
            rows.extend(tokens.enumerate().map(|(i, token)| Row {
                agent,
                token,
                place: first + i,
            }));
        }
        self.lay_out(&rows)?;
        let found = self
            .run(rows.len(), 0)
            .and_then(|_| self.best_of_rows(rows.len()));
        self.crowd.stop();
        let found = found?;
        self.crowd.last.rows = rows.len();
        let (mut all, mut at) = (Vec::new(), 0);
        let (mut drafts, mut places, mut leads) = (Vec::new(), Vec::new(), Vec::new());
        for (&agent, window) in slots.iter().zip(&windows) {
            let own = &found[at..at + window.len() + 1];
            let new = accepted(window, own, self.output.rows);
            if let Ok(new) = &new {
                let a = &mut self.crowd.agents[agent];
                let first = a.tokens.len() - 1;
                for (i, &token) in new.iter().enumerate() {
                    drafts.push(Row {
                        agent,
                        token,
                        place: first + i,
                    });
                    places.push((at + i) as u32);
                }
                leads.push((agent, drafts.len() as u32 - 1));
                a.accept(new, window.len() + 1);
                a.next = None;
            }
            all.push(new);
            at += window.len() + 1;
        }
        let is_guessing = self.crowd.rule.most > 0 && self.drafter.get_mut().drafts > 0;
        if is_guessing && !drafts.is_empty() {
            self.draft_rows(&drafts, ptr(&self.x.values), &places)?;
            let picks: Vec<u32> = leads.iter().map(|lead| lead.1).collect();
            let found = self.guesses_of(&self.drafter.borrow(), &picks)?;
            let (from, hidden) = (
                ptr(&self.drafter.borrow().drafted.values),
                self.config.hidden,
            );
            for (&(agent, row), next) in leads.iter().zip(found) {
                let row = unsafe { from.add(row as usize * hidden) };
                self.device.copy(row, self.crowd.kept_row(agent), hidden)?;
                self.crowd.agents[agent].next = Some(next);
            }
        }
        Ok(all)
    }

    fn best_of_rows(&self, rows: usize) -> Res<Vec<u32>> {
        let (vocab, best, winners) = (
            self.output.rows,
            ptr(&self.crowd.best),
            ptr(&self.crowd.winners),
        );
        self.linear(rows, "logits", &self.output, &self.x, best as *mut f32, TOP)?;
        self.device.winners(rows, vocab, best, winners)?;
        let found = self.crowd.winners.to_host_vec(&self.device.stream)?;
        Ok(found[..rows].to_vec())
    }
}

fn parts_of(agent: usize, first: usize, count: usize) -> impl Iterator<Item = [usize; 4]> {
    let part = move |at: usize| [agent, first + at, SEARCHED.min(count - at), 0];
    (0..count).step_by(SEARCHED).map(part)
}

fn copied(offer: &Offer, next: Option<u32>, most: usize) -> Vec<(u32, f32)> {
    let is_agreed = next.is_some() && next == offer.words.first().copied();
    match offer.is_alone || is_agreed {
        true => {
            let words = offer.words.iter().copied();
            words.zip(offer.chances(most)).collect()
        }
        false => Vec::new(),
    }
}

fn accepted(window: &[(u32, f32)], found: &[u32], vocab: usize) -> Res<Vec<u32>> {
    let guesses = window.iter().zip(found);
    let right = guesses.take_while(|(guess, own)| guess.0 == **own).count();
    let new = &found[..right + 1];
    match new.iter().any(|&id| id as usize >= vocab) {
        true => Err("no finite logit".into()),
        false => Ok(new.to_vec()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_takes_its_right_guesses_and_one_word_more() {
        let window = [(5, 0.9), (6, 0.8)];
        assert_eq!(accepted(&window, &[5, 6, 7], 100).unwrap(), [5, 6, 7]);
        assert_eq!(accepted(&window, &[5, 9, 7], 100).unwrap(), [5, 9]);
        assert_eq!(accepted(&[], &[9], 100).unwrap(), [9]);
        assert_eq!(accepted(&window, &[4, 100, 100], 100).unwrap(), [4]);
        assert!(accepted(&window, &[5, 100, 7], 100).is_err());
        assert!(DRAFTS < WINDOW && WINDOW <= ROUND);
    }

    #[test]
    fn the_plan_of_a_text_fits_into_its_bits() {
        let most = Agent::plan((delta::LOG - 1, REPLAYS), true);
        assert_eq!(most, 1 << 12 | 8 << 8 | 15 << 4);
        assert_eq!(Agent::plan((0, 0), false), 0);
    }

    #[test]
    fn guesses_of_all_agents_fit_into_a_beat() {
        for agents in 1..=MOST_ROWS {
            assert!(agents * (guessing(agents).most + 1) <= MOST_ROWS);
        }
        let most = [1, 16, 17, 24, 32, 33].map(|agents| guessing(agents).most);
        assert_eq!(most, [3, 3, 2, 1, 1, 0]);
    }

    #[test]
    fn the_log_of_an_agent_never_overruns() {
        let mut agent = Agent::default();
        for beat in 0..200 {
            let rows = beat * 5 % ROUND + 1;
            let (next, new) = (
                (agent.log.0 + agent.log.1) % delta::LOG,
                vec![7; beat % rows + 1],
            );
            let was_full = agent.is_full(rows);
            assert!(agent.log.1 + rows <= delta::LOG);
            agent.accept(&new, rows);
            assert_eq!(
                (agent.log.0 + agent.log.1) % delta::LOG,
                (next + new.len()) % delta::LOG
            );
            assert!(!was_full || agent.log == (next, new.len()));
            assert!(agent.log.1 <= REPLAYS && REPLAYS + ROUND <= delta::LOG);
        }
        assert!(agent.tokens.len() > 400);
    }

    #[test]
    fn a_window_longer_than_a_search_is_searched_in_parts() {
        let all = |count| parts_of(3, 10, count).collect::<Vec<_>>();
        assert_eq!(all(4), [[3, 10, 4, 0]]);
        assert_eq!(all(8), [[3, 10, 4, 0], [3, 14, 4, 0]]);
        assert_eq!(all(5), [[3, 10, 4, 0], [3, 14, 1, 0]]);
    }

    #[test]
    fn a_short_repeat_is_copied_only_when_the_guess_agrees() {
        let offer = |is_alone| Offer {
            words: vec![5, 6, 7],
            is_alone,
            sure: 0.5,
        };
        let all = [(5, 0.5), (6, 0.25), (7, 0.125)];
        assert_eq!(copied(&offer(true), None, 7), all);
        assert_eq!(copied(&offer(true), Some(9), 2), all[..2]);
        assert_eq!(copied(&offer(false), Some(5), 7), all);
        assert_eq!(copied(&offer(false), Some(6), 7), []);
        assert_eq!(copied(&offer(false), None, 7), []);
        assert_eq!(copied(&Offer::default(), None, 7), []);
    }
}
