use super::tests::COPIES as COPYING;
use super::*;
use crate::device::Device;
use crate::kept::{Holding, Owner};
use std::cell::Cell;
use std::collections::HashMap;
use std::rc::Rc;

const CONTEXT: usize = 4096;
const COPIES: usize = 3;
const GRAIN: usize = 16;
const REST: usize = 33;
const AGE: f64 = 5_000.0;
const UNREADABLE: u32 = 90_001;
const PANIC: u32 = 90_002;

#[derive(Clone, PartialEq)]
struct Slot {
    keys: Vec<u32>,
    state: u64,
    ring: [u32; 16],
    copies: [(u64, [u32; 3]); COPIES],
}

impl Slot {
    fn new() -> Self {
        Self {
            keys: vec![0; CONTEXT],
            state: 0,
            ring: [0; 16],
            copies: [(0, [0; 3]); COPIES],
        }
    }

    fn put(&mut self, place: usize, word: u32) {
        self.keys[place] = word + 1;
        self.ring[place % 16] = word;
        self.state = (self.state ^ (u64::from(word) + 7)).wrapping_mul(0x100_0000_01b3);
    }

    fn next(&self, len: usize) -> u32 {
        let mix =
            |sum: u64, word: &u32| (sum ^ u64::from(*word)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let keys = self.keys[..len].iter().fold(self.state, mix);
        let last: Vec<u32> = (len.max(3) - 3..len).map(|i| self.ring[i % 16]).collect();
        let found = last.iter().fold(keys, mix) >> 40;
        let mut before = self.keys[..len].windows(4).rev();
        let last: Vec<u32> = last.iter().map(|word| word + 1).collect();
        let again = before.find(|own| own[2] == last[2] && own[..3] == last);
        match again {
            Some(own) if found % 8 > 0 => own[3] - 1,
            _ => found as u32 % 5000,
        }
    }
}

struct Careful {
    slots: Vec<(Slot, usize)>,
    open: usize,
    failing: Option<&'static str>,
    shared: usize,
    copied: usize,
    wanted: Option<(usize, usize, usize)>,
    time: Rc<Cell<f64>>,
}

impl Careful {
    fn fails(&mut self, what: &str) -> Res<()> {
        match self.failing == Some(what) {
            true => {
                self.failing = None;
                Err(what.into())
            }
            false => Ok(()),
        }
    }
}

impl Model for Careful {
    fn device(&mut self) -> &mut Device {
        unreachable!()
    }

    fn chunk(&self) -> usize {
        256
    }

    fn slots(&self) -> usize {
        self.slots.len()
    }

    fn begin(&mut self, slot: usize) -> Res<()> {
        self.fails("begin")?;
        assert!(
            self.slots[slot].0 == Slot::new(),
            "slot {slot} is not clean"
        );
        self.slots[slot].1 = 0;
        Ok(())
    }

    fn wipe(&mut self, slot: usize) -> Res<()> {
        self.fails("wipe")?;
        self.slots[slot] = (Slot::new(), 0);
        Ok(())
    }

    fn place_image(&mut self, _: usize, _: &crate::picture::Placed) -> Res<()> {
        self.fails("image")
    }

    fn pause(&mut self) -> Res<()> {
        self.fails("pause")
    }

    fn keep(&mut self, slot: usize, copy: usize, place: usize) -> Res<()> {
        self.fails("keep")?;
        assert!(place > self.slots[slot].1 && place.is_multiple_of(GRAIN));
        self.wanted = Some((slot, copy, place));
        Ok(())
    }

    fn go_back(&mut self, slot: usize, copy: usize, words: &[u32]) -> Res<()> {
        self.fails("go_back")?;
        let (own, len) = &mut self.slots[slot];
        let (state, rows) = own.copies[copy];
        (own.state, *len) = (state, words.len());
        for (row, age) in rows.into_iter().zip([3, 2, 1]) {
            own.ring[(words.len() - age) % 16] = row;
        }
        Ok(())
    }

    fn share(&mut self, from: usize, to: usize, words: usize) -> Res<()> {
        self.fails("share")?;
        self.shared += 1;
        let from = self.slots[from].0.clone();
        let to = &mut self.slots[to].0;
        to.keys[..words].copy_from_slice(&from.keys[..words]);
        to.copies = from.copies;
        Ok(())
    }

    fn alone(&mut self, slot: usize) -> Res<()> {
        self.open = slot;
        Ok(())
    }

    fn read_part(
        &mut self,
        slot: usize,
        part: &[u32],
        pos: usize,
        next: Option<u32>,
    ) -> Res<Option<u32>> {
        self.time.set(self.time.get() + 8.0);
        self.open = slot;
        let wanted = self.wanted.take();
        assert!(!part.contains(&PANIC));
        if part.contains(&UNREADABLE) {
            return Err("cannot be read".into());
        }
        assert!(pos.is_multiple_of(GRAIN), "a part begins at {pos}");
        assert!(wanted.is_none_or(|(own, _, place)| own == slot && place >= pos + GRAIN));
        let cut = wanted.map_or(0, |(_, _, place)| place - pos);
        self.forward(&part[..cut], pos)?;
        if let Some((_, copy, place)) = wanted {
            let own = &mut self.slots[slot].0;
            own.copies[copy] = (own.state, [3, 2, 1].map(|age| own.ring[(place - age) % 16]));
        }
        self.forward(&part[cut..], pos + cut)?;
        assert!(next.is_some() || pos == 0 || part.len() >= REST);
        match next {
            Some(_) => Ok(None),
            None => self.greedy_after(part.len()).map(Some),
        }
    }

    fn forward(&mut self, words: &[u32], pos: usize) -> Res<()> {
        let (own, len) = &mut self.slots[self.open];
        assert_eq!(*len, pos);
        for &word in words {
            own.put(*len, word);
            *len += 1;
        }
        Ok(())
    }

    fn greedy_after(&mut self, _: usize) -> Res<u32> {
        let (own, len) = &self.slots[self.open];
        Ok(own.next(*len))
    }

    fn check(&mut self, window: &[u32], pos: usize) -> Res<Vec<u32>> {
        self.time.set(self.time.get() + 1.0);
        self.forward(window, pos)?;
        Ok(vec![self.greedy_after(1)?])
    }

    fn most_guesses(&self, _: usize) -> usize {
        0
    }

    fn beat(&mut self, slots: &[usize], offers: &[Offer]) -> Res<Vec<Res<Vec<u32>>>> {
        self.time.set(self.time.get() + 1.0);
        assert_eq!(slots.len(), offers.len());
        let write = |(&slot, offer): (&usize, &Offer)| {
            let (own, len) = &mut self.slots[slot];
            let known = own.next(*len);
            if !offer.words.is_empty() {
                let words: Vec<u32> = own.keys[..*len].iter().map(|key| key - 1).collect();
                let fresh = Writer::new(&words, known, Writing::PLAIN);
                assert_eq!(*offer, fresh.offer(&COPYING.copying), "slot {slot}");
                self.copied += 1;
            }
            for (place, word) in (*len + 1..).zip(&offer.words) {
                own.keys[place] = word + 1;
                own.ring[place % 16] = *word;
            }
            own.put(*len, known);
            *len += 1;
            let mut new = vec![own.next(*len)];
            for &word in &offer.words {
                if new.last() != Some(&word) {
                    break;
                }
                own.put(*len, word);
                *len += 1;
                new.push(own.next(*len));
            }
            Ok(new)
        };
        Ok(slots.iter().zip(offers).map(write).collect())
    }
}

fn alone(prompt: &[u32], most: usize) -> Vec<u32> {
    let (mut own, mut words) = (Slot::new(), prompt.to_vec());
    prompt
        .iter()
        .enumerate()
        .for_each(|(i, &word)| own.put(i, word));
    for _ in 0..most {
        let len = words.len();
        words.push(own.next(len));
        own.put(len, words[len]);
    }
    words.split_off(prompt.len())
}

fn careful(slots: usize) -> (Sharing, Careful) {
    careful_in_parts(slots, 64, COPIES)
}

fn careful_in_parts(slots: usize, part: usize, copies: usize) -> (Sharing, Careful) {
    let rules = Rules {
        alone: Writing::PLAIN,
        together: vec![COPYING; slots],
        reading: Reading::Usual,
        part,
        pause: 8.0,
    };
    let holding = Holding {
        copies,
        grain: GRAIN,
        rest: REST,
    };
    let mut kept = Kept::new(slots, holding, AGE);
    (kept.apart, kept.shortest) = (300, 20);
    let mut sharing = Sharing::new(slots, rules, kept);
    let time = Rc::new(Cell::new(0.0));
    let clock = time.clone();
    sharing.clock = Box::new(move || clock.get());
    let m = Careful {
        slots: vec![(Slot::new(), 0); slots],
        open: 0,
        failing: None,
        shared: 0,
        copied: 0,
        wanted: None,
        time,
    };
    (sharing, m)
}

fn asked(owner: &str, words: Vec<u32>, opening: usize) -> Prompt {
    Prompt {
        images: Vec::new(),
        words,
        opening,
        is_turn: true,
        owner: Owner::new(owner.as_bytes()),
    }
}

fn answer(
    sharing: &mut Sharing,
    m: &mut Careful,
    prompt: Prompt,
    most: usize,
) -> (usize, Vec<u32>) {
    let words = prompt.words.clone();
    let (slot, kept) = sharing.begin(m, prompt).unwrap();
    let mut found = Vec::new();
    while found.len() < most {
        for (from, new) in sharing.step(m) {
            assert_eq!(from, slot);
            found.extend(new.unwrap());
        }
    }
    sharing.end(m, slot);
    assert_eq!(found[..most], alone(&words, most));
    (kept, found)
}

fn text(words: usize, seed: u32) -> Vec<u32> {
    (0..words as u32)
        .map(|n| (n * n + seed * 7) % 4999)
        .collect()
}

#[test]
fn the_next_message_reads_only_what_is_new() {
    let (mut sharing, mut m) = careful(2);
    let first = text(1000, 1);
    let (kept, found) = answer(&mut sharing, &mut m, asked("a", first.clone(), 0), 40);
    assert_eq!(kept, 0);
    let next = [first.clone(), found, text(30, 2)].concat();
    let (kept, _) = answer(&mut sharing, &mut m, asked("a", next.clone(), 0), 5);
    assert_eq!(kept, 960);
    let without = [first, text(50, 3)].concat();
    let (kept, _) = answer(&mut sharing, &mut m, asked("a", without, 0), 5);
    assert_eq!(kept, 960);
}

#[test]
fn what_opens_the_answer_is_not_part_of_what_is_kept() {
    let (mut sharing, mut m) = careful(1);
    let opened = [text(500, 1), vec![1, 2, 3]].concat();
    answer(&mut sharing, &mut m, asked("a", opened, 3), 9);
    let next = [text(500, 1), text(80, 4), vec![1, 2, 3]].concat();
    let (kept, _) = answer(&mut sharing, &mut m, asked("a", next, 3), 9);
    assert_eq!(kept, 464);
}

#[test]
fn nobody_gets_the_context_of_another_or_of_no_owner() {
    let (mut sharing, mut m) = careful(4);
    let prompt = [text(700, 1), vec![5; 3]].concat();
    for owner in ["a", "b", "A", "a ", "", ""] {
        let (kept, _) = answer(&mut sharing, &mut m, asked(owner, prompt.clone(), 3), 5);
        assert_eq!(kept, 0, "{owner:?}");
    }
    let (kept, _) = answer(&mut sharing, &mut m, asked("a ", prompt, 3), 5);
    assert_eq!(kept, 656);
}

#[test]
fn a_context_is_forgotten_after_its_time_and_its_slot_is_clean() {
    let (mut sharing, mut m) = careful(2);
    let prompt = [text(700, 1), vec![5; 3]].concat();
    answer(&mut sharing, &mut m, asked("a", prompt.clone(), 3), 5);
    let left = sharing.tidy(&mut m).unwrap().as_secs_f64();
    assert!((left - AGE).abs() < 1e-6);
    m.time.set(m.time.get() + AGE);
    assert_eq!(sharing.tidy(&mut m), None);
    assert!(m.slots.iter().all(|slot| slot.0 == Slot::new()));
    let (kept, _) = answer(&mut sharing, &mut m, asked("a", prompt, 3), 5);
    assert_eq!(kept, 0);
}

#[test]
fn a_remaining_end_marker_needs_no_encoder() {
    let (mut sharing, mut m) = careful(1);
    let prompt = || {
        let mut question = asked("a", text(200, 17), 0);
        question.images.push(super::tests::image(159));
        question
    };
    assert_eq!(answer(&mut sharing, &mut m, prompt(), 1).0, 0);
    m.failing = Some("image");
    assert_eq!(answer(&mut sharing, &mut m, prompt(), 1).0, 160);
    assert_eq!(m.failing, Some("image"));
}

#[test]
fn a_copy_is_only_available_after_the_drafter_finishes() {
    let (mut sharing, mut m) = careful(1);
    let prompt = || asked("a", text(200, 17), 0);
    sharing.begin(&mut m, prompt()).unwrap();
    m.failing = Some("pause");
    let (_, news) = sharing.step(&mut m).pop().unwrap();
    assert_eq!(news.unwrap_err().to_string(), "pause");
    assert_eq!(sharing.begin(&mut m, prompt()).unwrap(), (0, 0));
    assert!(sharing.step(&mut m).pop().unwrap().1.is_ok());
    sharing.end(&mut m, 0);
    assert_eq!(sharing.begin(&mut m, prompt()).unwrap(), (0, 160));
}

#[test]
fn nothing_is_kept_of_a_text_that_failed() {
    let (mut sharing, mut m) = careful(2);
    let bad = [text(700, 1), vec![UNREADABLE]].concat();
    let (slot, _) = sharing.begin(&mut m, asked("a", bad, 0)).unwrap();
    let mut news = Vec::new();
    while news.is_empty() || news[0] {
        news = sharing
            .step(&mut m)
            .iter()
            .map(|(_, new)| new.is_ok())
            .collect();
    }
    assert!(m.slots[slot].0 == Slot::new() && sharing.has_room());
    let good = [text(700, 1), vec![5]].concat();
    let (kept, _) = answer(&mut sharing, &mut m, asked("a", good, 0), 5);
    assert_eq!(kept, 0);
}

#[test]
fn the_oldest_context_makes_room_and_a_waiting_one_never_keeps_a_text_out() {
    let (mut sharing, mut m) = careful(2);
    let prompt = |seed| [text(400, seed), vec![5; 3]].concat();
    for seed in [1, 2, 3] {
        assert!(sharing.has_room());
        answer(&mut sharing, &mut m, asked("a", prompt(seed), 3), 5);
    }
    let mut kept = |seed| answer(&mut sharing, &mut m, asked("a", prompt(seed), 3), 5).0;
    assert_eq!([kept(3), kept(2), kept(1)], [368, 368, 0]);
}

#[test]
fn who_holds_the_most_gives_way_first_and_the_oldest_among_equals() {
    let (mut sharing, mut m) = careful(6);
    let prompt = |seed| [text(400, seed), vec![5; 3]].concat();
    let mut kept = |owner: &str, seed| {
        let prompt = asked(owner, prompt(seed), 3);
        answer(&mut sharing, &mut m, prompt, 5).0
    };
    assert_eq!([kept("few", 1), kept("few", 2)], [0, 0]);
    for seed in 100..140 {
        assert_eq!(kept("many", seed), 0);
    }
    assert_eq!([kept("few", 1), kept("few", 2)], [368, 368]);
    let newest = [136, 137, 138, 139].map(|seed| kept("many", seed));
    assert_eq!(newest, [368; 4]);
    assert_eq!([kept("third", 1), kept("third", 2)], [0, 0]);
    assert_eq!(kept("last", 1), 0);
    let left = [("few", 2), ("many", 138), ("many", 139), ("third", 1)];
    assert_eq!(left.map(|(owner, seed)| kept(owner, seed)), [368; 4]);
}

#[test]
fn a_second_text_takes_the_context_of_one_that_still_writes() {
    let (mut sharing, mut m) = careful(2);
    let first = text(600, 1);
    let (slot, _) = sharing.begin(&mut m, asked("a", first.clone(), 0)).unwrap();
    let mut words = HashMap::from([(slot, Vec::new())]);
    while words[&slot].len() < 9 {
        for (slot, new) in sharing.step(&mut m) {
            words.get_mut(&slot).unwrap().extend(new.unwrap());
        }
    }
    let next = [first.clone(), text(20, 2)].concat();
    let (other, kept) = sharing.begin(&mut m, asked("a", next.clone(), 0)).unwrap();
    assert_eq!((kept, other != slot), (560, true));
    words.insert(other, Vec::new());
    while words[&other].len() < 30 {
        for (slot, new) in sharing.step(&mut m) {
            words.get_mut(&slot).unwrap().extend(new.unwrap());
        }
    }
    assert_eq!(words[&slot], alone(&first, words[&slot].len()));
    assert_eq!(words[&other], alone(&next, words[&other].len()));
}

#[test]
fn parts_of_any_size_begin_where_a_copy_can_be_taken() {
    for (part, copies) in [(1, 3), (40, 3), (50, 3), (100, 3), (250, 0), (40, 0)] {
        let (mut sharing, mut m) = careful_in_parts(3, part, copies);
        let words = text(1007, 2);
        let (one, _) = sharing.begin(&mut m, asked("", text(200, 1), 0)).unwrap();
        while sharing.step(&mut m)[0].1.as_ref().unwrap().is_empty() {}
        let (two, _) = sharing.begin(&mut m, asked("a", words.clone(), 0)).unwrap();
        let mut found = Vec::new();
        while found.len() < 9 {
            let news = sharing.step(&mut m).into_iter();
            let own = news.filter(|(slot, _)| *slot == two);
            found.extend(own.flat_map(|(_, new)| new.unwrap()));
        }
        assert_eq!(found, alone(&words, found.len()));
        sharing.end(&mut m, one);
        sharing.end(&mut m, two);
        assert_eq!(sharing.kept.holds(two), copies > 0);
    }
}

struct Dice(u64);

impl Dice {
    fn roll(&mut self, sides: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as usize % sides
    }
}

struct Seat {
    talk: usize,
    prompt: Vec<u32>,
    opening: usize,
    most: usize,
    words: Vec<u32>,
    past: usize,
}

struct Past {
    owner: usize,
    words: Vec<u32>,
    ended: Option<f64>,
}

const OWNERS: [&str; 4] = ["", "a", "b", "ab"];

fn random_run(slots: usize, seed: u64, with_faults: bool) -> [usize; 7] {
    let ((mut sharing, mut m), mut dice) = (careful(slots), Dice(seed));
    let mut talks: Vec<(usize, Vec<u32>)> = Vec::new();
    let (mut seats, mut pasts) = (HashMap::<usize, Seat>::new(), Vec::<Past>::new());
    let (mut seen, mut talk) = ([0; 7], 0);
    for _ in 0..12_000 {
        if dice.roll(400) == 0 {
            m.time.set(m.time.get() + AGE);
        }
        let now = m.time.get();
        if sharing.has_room() && dice.roll(12) == 0 {
            if talks.len() < 12 || dice.roll(15) == 0 {
                let begin = text(100 + 300 * dice.roll(3), dice.roll(2) as u32);
                talks.push((dice.roll(OWNERS.len()), begin));
            }
            if dice.roll(2) == 0 {
                talk = dice.roll(talks.len());
            }
            let (owner, words) = &mut talks[talk];
            if words.len() > 1500 || dice.roll(8) == 0 {
                words.truncate(1 + dice.roll(words.len().min(1500)));
            }
            if dice.roll(6) > 0 {
                words.extend(text(1 + dice.roll(120), dice.roll(50) as u32));
                let from = dice.roll(words.len());
                words.extend_from_within(from..words.len().min(from + 40));
            }
            let fault = dice.roll(60);
            if with_faults && fault < 2 {
                words.push([UNREADABLE, PANIC][fault]);
            }
            let kinds = ["begin", "wipe", "keep", "go_back", "share"];
            if with_faults && dice.roll(12) == 0 {
                m.failing = Some(kinds[dice.roll(kinds.len())]);
            }
            let opening = 3 * dice.roll(2);
            let prompt = [words.clone(), vec![9; opening]].concat();
            words.retain(|&word| word < UNREADABLE);
            let mut ask = asked(OWNERS[*owner], prompt.clone(), opening);
            ask.is_turn = dice.roll(3) == 0;
            match sharing.begin(&mut m, ask) {
                Ok((slot, kept)) => {
                    let common = |past: &Past| {
                        let is_there = past.ended.is_none_or(|ended| now - ended < AGE);
                        let is_own = *owner > 0 && past.owner == *owner;
                        let pairs = past.words.iter().zip(&prompt);
                        let same = pairs.take_while(|(a, b)| a == b).count();
                        if is_there && is_own { same } else { 0 }
                    };
                    assert!(kept <= pasts.iter().map(common).max().unwrap_or(0));
                    seen[0] += 1;
                    seen[1] += usize::from(kept > 0);
                    pasts.push(Past {
                        owner: *owner,
                        words: prompt.clone(),
                        ended: None,
                    });
                    let seat = Seat {
                        talk,
                        prompt,
                        opening,
                        most: 1 + dice.roll(60),
                        words: Vec::new(),
                        past: pasts.len() - 1,
                    };
                    assert!(seats.insert(slot, seat).is_none());
                }
                Err(_) => {
                    assert!(with_faults);
                    seen[2] += 1;
                }
            }
        }
        let mut done: Vec<usize> = Vec::new();
        if dice.roll(80) == 0 {
            done.extend(seats.keys().min());
            seen[3] += done.len();
        }
        if done.is_empty() {
            for (slot, new) in sharing.step(&mut m) {
                let seat = seats.get_mut(&slot).unwrap();
                match new {
                    Ok(new) => {
                        seat.words.extend(new);
                        if seat.words.len() >= seat.most {
                            seat.words.truncate(seat.most);
                            assert_eq!(seat.words, alone(&seat.prompt, seat.most));
                            seen[4] += 1;
                            done.push(slot);
                        }
                    }
                    Err(_) => {
                        assert!(with_faults);
                        seen[5] += 1;
                        done.push(slot);
                    }
                }
            }
        }
        for slot in done {
            let seat = seats.remove(&slot).unwrap();
            sharing.end(&mut m, slot);
            pasts[seat.past].ended = Some(m.time.get());
            let words = &mut talks[seat.talk].1;
            if dice.roll(3) > 0 {
                *words = seat.prompt[..seat.prompt.len() - seat.opening].to_vec();
                words.retain(|&word| word < UNREADABLE);
                words.extend(&seat.words[..dice.roll(seat.words.len() + 1)]);
            }
        }
        for slot in 0..slots {
            let is_empty = sharing.texts[slot].is_none() && !sharing.kept.holds(slot);
            if is_empty && !(with_faults && sharing.is_dirty[slot]) {
                assert!(m.slots[slot].0 == Slot::new(), "slot {slot} is not clean");
            }
        }
    }
    assert!(slots == 1 || m.copied > 9, "{}", m.copied);
    seen[6] = m.shared;
    seen
}

fn random_runs(slots: usize, with_faults: bool) -> [usize; 7] {
    let runs = (1..7).map(|seed| random_run(slots, seed * 77_777, with_faults));
    let sum = |a: [usize; 7], b: [usize; 7]| std::array::from_fn(|i| a[i] + b[i]);
    runs.fold([0; 7], sum)
}

#[test]
fn whatever_comes_every_text_gets_the_words_it_gets_alone() {
    for slots in [1, 2, 3, 8] {
        let [begun, kept, _, left, ended, _, shared] = random_runs(slots, false);
        assert!(kept * 10 > begun && ended * 3 > begun && left > 20);
        assert_eq!(shared > 20, slots > 1);
    }
}

#[test]
fn a_fault_never_leaves_anything_to_another() {
    for slots in [1, 2, 3, 8] {
        let [begun, kept, refused, _, _, failed, _] = random_runs(slots, true);
        assert!(kept * 10 > begun && refused > 5 && failed > 20);
    }
}
