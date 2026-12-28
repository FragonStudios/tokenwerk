use super::*;
use crate::device::Device;
use crate::kept::Holding;
use crate::rounds::Copying;
use crate::rounds::tests::after;
use std::cell::Cell;
use std::collections::HashMap;
use std::rc::Rc;

const UNREADABLE: u32 = 90_001;
const PANIC: u32 = 90_002;
const NO_LOGIT: u32 = 90_003;

#[test]
fn only_reachable_batch_sizes_can_enable_the_drafter() {
    let mut rules = Rules {
        alone: Writing::PLAIN,
        together: vec![Writing::PLAIN; 4],
        reading: Reading::Usual,
        part: PART,
        pause: PAUSE,
    };
    rules.together[0].guessing.most = 3;
    rules.together[2].guessing.most = 1;
    assert_eq!(rules.drafts(1), 0);
    assert_eq!(rules.drafts(2), 0);
    assert_eq!(rules.drafts(4), 1);
    rules.alone.guessing.most = 2;
    assert_eq!(rules.drafts(4), 2);
}

#[derive(Default)]
struct Crowded {
    slots: Vec<Vec<u32>>,
    open: Option<usize>,
    from: usize,
    work: Vec<(char, Vec<usize>, usize)>,
    offered: Vec<(usize, Offer)>,
    time: Rc<Cell<f64>>,
}

impl Crowded {
    fn new(slots: usize) -> Self {
        Self {
            slots: vec![Vec::new(); slots],
            ..Self::default()
        }
    }

    fn pass(&self, time: f64) {
        self.time.set(self.time.get() + time);
    }

    fn words(&mut self) -> &mut Vec<u32> {
        &mut self.slots[self.open.unwrap()]
    }
}

impl Model for Crowded {
    fn device(&mut self) -> &mut Device {
        unreachable!()
    }

    fn chunk(&self) -> usize {
        256
    }

    fn slots(&self) -> usize {
        self.slots.len()
    }

    fn place_image(&mut self, slot: usize, image: &crate::picture::Placed) -> Res<()> {
        self.work.push(('i', vec![slot], image.start));
        self.pass(9.0);
        Ok(())
    }

    fn begin(&mut self, slot: usize) -> Res<()> {
        assert_ne!(self.open, Some(slot));
        self.slots[slot].clear();
        Ok(())
    }

    fn end(&mut self, slot: usize) {
        self.open = self.open.filter(|&open| open != slot);
    }

    fn alone(&mut self, slot: usize) -> Res<()> {
        self.open = Some(slot);
        Ok(())
    }

    fn read_part(
        &mut self,
        slot: usize,
        part: &[u32],
        pos: usize,
        next: Option<u32>,
    ) -> Res<Option<u32>> {
        self.work.push(('r', vec![slot], part.len()));
        self.open = Some(slot);
        assert_eq!(self.words().len(), pos);
        assert!(!part.contains(&PANIC));
        if part.contains(&UNREADABLE) {
            return Err("cannot be read".into());
        }
        self.pass(8.0);
        self.forward(part, pos)?;
        match next {
            Some(_) => Ok(None),
            None => self.greedy_after(part.len()).map(Some),
        }
    }

    fn forward(&mut self, tokens: &[u32], pos: usize) -> Res<()> {
        self.words().truncate(pos);
        self.words().extend(tokens);
        self.from = pos;
        Ok(())
    }

    fn greedy_after(&mut self, count: usize) -> Res<u32> {
        let last = self.from + count;
        Ok(after(&self.words()[..last]))
    }

    fn check(&mut self, window: &[u32], pos: usize) -> Res<Vec<u32>> {
        let slot = self.open.unwrap();
        self.pass(1.0);
        self.work.push(('a', vec![slot], 1));
        self.forward(window, pos)?;
        Ok(vec![self.greedy_after(1)?])
    }

    fn most_guesses(&self, _: usize) -> usize {
        0
    }

    fn beat(&mut self, slots: &[usize], offers: &[Offer]) -> Res<Vec<Res<Vec<u32>>>> {
        self.pass(1.0);
        self.work.push(('b', slots.to_vec(), slots.len()));
        self.open = None;
        assert_eq!(slots.len(), offers.len());
        let all = slots.iter().copied().zip(offers.iter().cloned());
        self.offered.extend(all);
        let write = |(&slot, offer): (&usize, &Offer)| {
            let words = &mut self.slots[slot];
            if words[0] == NO_LOGIT {
                return Err("no finite logit".into());
            }
            let known = after(words);
            words.push(known);
            let mut new = vec![after(words)];
            for &word in &offer.words {
                if new.last() != Some(&word) {
                    break;
                }
                words.push(word);
                new.push(after(words));
            }
            Ok(new)
        };
        Ok(slots.iter().zip(offers).map(write).collect())
    }
}

fn crowded(slots: usize) -> (Sharing, Crowded) {
    let rules = Rules {
        alone: Writing::PLAIN,
        together: vec![COPIES; slots],
        reading: Reading::Usual,
        part: 64,
        pause: 8.0,
    };
    let (mut sharing, m) = (
        Sharing::new(slots, rules, Kept::new(slots, Holding::NOTHING, 0.0)),
        Crowded::new(slots),
    );
    let time = m.time.clone();
    sharing.clock = Box::new(move || time.get());
    (sharing, m)
}

fn prompt(words: usize, seed: u32) -> Vec<u32> {
    (0..words as u32).map(|n| (n * n + seed) % 31).collect()
}

fn alone(prompt: &[u32], most: usize) -> Vec<u32> {
    let mut all = prompt.to_vec();
    for _ in 0..most {
        all.push(after(&all));
    }
    all.split_off(prompt.len())
}

pub(super) const COPIES: Writing = Writing {
    copying: Copying {
        alone: 6,
        agreed: 0,
        most: 7,
        sure: 0.97,
    },
    ..Writing::PLAIN
};

type Found = HashMap<usize, Result<Vec<u32>, String>>;

fn drive(sharing: &mut Sharing, m: &mut Crowded, asked: &[(usize, Vec<u32>, usize)]) -> Found {
    let (mut line, mut seats) = (asked.iter().enumerate().peekable(), HashMap::new());
    let (mut found, mut step) = (Found::new(), 0);
    while found.len() < asked.len() {
        assert!(step < 5000);
        while sharing.has_room()
            && let Some((i, (_, prompt, _))) = line.next_if(|(_, asked)| asked.0 <= step)
        {
            let slot = sharing
                .begin(
                    m,
                    Prompt {
                        words: prompt.clone(),
                        ..Prompt::default()
                    },
                )
                .unwrap()
                .0;
            assert!(seats.insert(slot, (i, Vec::new())).is_none());
        }
        step += 1;
        for (slot, new) in sharing.step(m) {
            let (i, words): &mut (usize, Vec<u32>) = seats.get_mut(&slot).unwrap();
            let most = asked[*i].2;
            match new {
                Ok(new) => words.extend(new),
                Err(why) => {
                    found.insert(*i, Err(why.to_string()));
                    seats.remove(&slot);
                    continue;
                }
            }
            if words.len() >= most {
                words.truncate(most);
                found.insert(*i, Ok(words.clone()));
                seats.remove(&slot);
                sharing.end(m, slot);
            }
        }
    }
    found
}

#[test]
fn texts_that_come_and_go_get_the_words_they_get_alone() {
    for slots in [1, 2, 3, 8] {
        let asked: Vec<_> = (0..9)
            .map(|i| {
                (
                    i * 7,
                    prompt(30 + 83 * (i % 4), i as u32),
                    10 + 13 * (i % 3),
                )
            })
            .collect();
        let (mut sharing, mut m) = crowded(slots);
        let found = drive(&mut sharing, &mut m, &asked);
        for (i, (_, prompt, most)) in asked.iter().enumerate() {
            let own = found[&i].as_ref().unwrap();
            assert_eq!(*own, alone(prompt, *most), "{i} of {slots} slots");
        }
        let together = m.work.iter().filter(|w| w.0 == 'b');
        assert!(together.clone().all(|w| w.2 >= 2));
        assert_eq!(together.count() > 0, slots >= 2);
        assert!((0..slots).all(|_| sharing.has_room()));
    }
}

#[test]
fn others_write_while_a_long_prompt_is_read_and_a_short_one_overtakes_it() {
    let (mut sharing, mut m) = crowded(4);
    let asked = [
        (0, prompt(40, 1), 1600),
        (3, prompt(40, 2), 1600),
        (9, prompt(1500, 3), 5),
        (10, prompt(50, 4), 5),
    ];
    let found = drive(&mut sharing, &mut m, &asked);
    for (i, (_, prompt, most)) in asked.iter().enumerate() {
        assert_eq!(*found[&i].as_ref().unwrap(), alone(prompt, *most));
    }
    let long: Vec<usize> = (0..m.work.len())
        .filter(|&i| m.work[i].0 == 'r' && m.work[i].1 == [2])
        .collect();
    assert_eq!(long.len(), 24);
    assert!(long.iter().all(|&i| m.work[i].2 <= 80));
    let others = |pair: &[usize]| {
        let between = &m.work[pair[0] + 1..pair[1]];
        between.iter().filter(|w| w.0 == 'b').count()
    };
    let others: Vec<usize> = long.windows(2).map(others).collect();
    assert_eq!(others[..22], [8; 22]);
    assert_eq!(others[22], 1);
    let short = m.work.iter().position(|w| w.0 == 'r' && w.1 == [3]);
    assert!(short.unwrap() < long[2]);
}

#[test]
fn a_prompt_nobody_waits_beside_is_read_in_whole_chunks() {
    let (mut sharing, mut m) = crowded(4);
    drive(&mut sharing, &mut m, &[(0, prompt(600, 1), 3)]);
    let kinds: Vec<_> = m.work.iter().map(|w| (w.0, w.2)).collect();
    assert_eq!(
        kinds,
        [('r', 256), ('r', 256), ('r', 88), ('a', 1), ('a', 1)]
    );
}

#[test]
fn a_fault_ends_only_its_own_text() {
    let (mut sharing, mut m) = crowded(4);
    let with = |word: u32| [vec![word], prompt(100, 5)].concat();
    let asked = [
        (0, prompt(40, 1), 90),
        (2, with(UNREADABLE), 5),
        (3, with(NO_LOGIT), 50),
        (4, prompt(90, 2), 60),
        (5, with(PANIC), 5),
    ];
    let found = drive(&mut sharing, &mut m, &asked);
    for i in [0, 3] {
        assert_eq!(*found[&i].as_ref().unwrap(), alone(&asked[i].1, asked[i].2));
    }
    let why = |i: usize| found[&i].as_ref().unwrap_err().as_str();
    assert_eq!(why(1), "cannot be read");
    assert_eq!(why(2), "no finite logit");
    assert_eq!(why(4), "the engine failed at this request");
    assert_eq!(sharing.fastest, 8.0);
}

#[test]
fn a_short_rest_is_read_with_the_part_before_it() {
    assert_eq!(size_of_part(3000, 2048, 16_384, 48), 2048);
    assert_eq!(size_of_part(2560, 2048, 16_384, 48), 2560);
    assert_eq!(size_of_part(2561, 2048, 16_384, 48), 2048);
    assert_eq!(size_of_part(18_000, 16_384, 16_384, 48), 16_384);
    assert_eq!(size_of_part(5000, 9000, 4096, 48), 4096);
    assert_eq!(size_of_part(7, 2048, 16_384, 48), 7);
    assert_eq!(size_of_part(16_389, 16_384, 16_384, 48), 16_336);
    assert_eq!(size_of_part(16_432, 16_384, 16_384, 48), 16_384);
    assert_eq!(size_of_part(129, 128, 128, 128), 128);
    assert_eq!(size_of_part(1, 128, 128, 128), 1);
}

#[test]
fn texts_that_write_together_copy_only_from_themselves() {
    let (mut sharing, mut m) = crowded(4);
    let secret: Vec<u32> = (500..620).collect();
    let near = [&secret[..40], &[7, 7, 7]].concat();
    let asked = [
        (0, secret, 60),
        (0, near, 60),
        (0, prompt(120, 1), 200),
        (0, prompt(90, 2), 200),
    ];
    let found = drive(&mut sharing, &mut m, &asked);
    for (i, (_, prompt, most)) in asked.iter().enumerate() {
        assert_eq!(*found[&i].as_ref().unwrap(), alone(prompt, *most));
    }
    for (slot, offer) in &m.offered {
        let (_, prompt, most) = &asked[*slot];
        let own = [&prompt[..], &alone(prompt, *most + 8)].concat();
        let is_own = |word: &u32| own.contains(word);
        assert!(offer.words.iter().all(is_own), "{slot}");
    }
    let copied = |slot| {
        let own = m.offered.iter().filter(|(own, _)| *own == slot);
        own.filter(|(_, offer)| !offer.words.is_empty()).count()
    };
    assert!(copied(2) > 10 && copied(3) > 10);
    let beats = m.work.iter().filter(|w| w.0 == 'b').count();
    assert!(beats < 150, "{beats}");
}

pub(super) fn image(start: usize) -> crate::picture::Placed {
    crate::picture::Placed {
        start,
        picture: crate::picture::Picture {
            plan: crate::picture::plan(28, 28).unwrap(),
            digest: [0; 32],
            values: Vec::new(),
        }
        .into(),
    }
}

#[test]
fn a_writer_gets_a_turn_between_two_image_encodings() {
    let (mut sharing, mut m) = crowded(2);
    sharing.rules.pause = 100.0;
    sharing
        .begin(
            &mut m,
            Prompt {
                words: vec![5; 32],
                ..Prompt::default()
            },
        )
        .unwrap();
    sharing.step(&mut m);
    sharing
        .begin(
            &mut m,
            Prompt {
                words: vec![9; 40],
                images: vec![image(3), image(6)],
                ..Prompt::default()
            },
        )
        .unwrap();
    for _ in 0..3 {
        sharing.step(&mut m);
    }
    assert_eq!(m.work.iter().map(|w| w.0).collect::<String>(), "riai");
}

#[test]
fn images_are_prepared_in_separate_steps_including_the_next_draft_token() {
    let (mut sharing, mut m) = crowded(2);
    let prompt = Prompt {
        words: vec![5; 400],
        images: vec![image(16), image(256), image(300)],
        ..Prompt::default()
    };
    sharing.begin(&mut m, prompt).unwrap();
    assert!(m.work.is_empty());
    for (what, n) in [('i', 16), ('i', 256), ('r', 256), ('i', 300), ('r', 144)] {
        let (_, new) = sharing.step(&mut m).pop().unwrap();
        assert_eq!(new.unwrap().len(), usize::from(n == 144));
        assert_eq!(m.work, [(what, vec![0], n)]);
        m.work.clear();
    }
}

#[test]
fn prompts_are_read_in_a_row_until_the_writers_have_waited_long_enough() {
    let (mut sharing, mut m) = crowded(9);
    sharing.rules.pause = 40.0;
    let mut asked = vec![(0, prompt(40, 1), 300)];
    asked.extend((2..10).map(|seed| (3, prompt([64, 30][seed as usize % 2], seed), 20)));
    let found = drive(&mut sharing, &mut m, &asked);
    for (i, (_, prompt, most)) in asked.iter().enumerate() {
        assert_eq!(*found[&i].as_ref().unwrap(), alone(prompt, *most));
    }
    let mut rows = Vec::new();
    for own in m.work.chunk_by(|a, b| (a.0 == 'r') == (b.0 == 'r')) {
        rows.push((own[0].0, own.len()));
    }
    let read: Vec<usize> = rows.iter().filter(|r| r.0 == 'r').map(|r| r.1).collect();
    assert_eq!(read, [1, 4, 4]);
    let between: Vec<usize> = rows.iter().filter(|r| r.0 != 'r').map(|r| r.1).collect();
    assert_eq!(between[1], 1);
}

#[test]
fn those_who_write_get_their_share_while_short_prompts_keep_coming() {
    for slots in [5, 6, 9, 19] {
        let (mut sharing, mut m) = crowded(slots);
        let mut asked: Vec<_> = (0..4).map(|i| (0, prompt(40, i), 3000)).collect();
        asked.extend((4..64).map(|i| (9, prompt(50, i), 1)));
        asked[14].1 = prompt(1000, 14);
        let found = drive(&mut sharing, &mut m, &asked);
        for (i, (_, prompt, most)) in asked.iter().enumerate() {
            assert_eq!(*found[&i].as_ref().unwrap(), alone(prompt, *most));
        }
        let mut lent = 0.0f64;
        for (kind, _, _) in &m.work[1..] {
            lent = if *kind == 'r' {
                lent + 8.0
            } else {
                (lent - 1.0).max(0.0)
            };
            assert!(lent <= (PAUSES_LENT + 1.0) * 8.0, "{slots} slots: {lent}");
        }
        let last = |is_long: bool| {
            let read = |w: &(char, Vec<usize>, usize)| w.0 == 'r' && (w.2 > 50) == is_long;
            m.work.iter().rposition(read)
        };
        assert!(last(true) < last(false), "{slots} slots");
    }
}
