use super::tests::{job, made};
use super::*;
use crate::device::Device;
use crate::models::{Beat, Knob};
use crate::rounds::tests::{Loop, prompt};
use crate::rounds::{Copying, Guessing, Offer};

const LIMIT: usize = 4096;

struct Limited {
    model: Loop,
    capacity: usize,
    drafts: usize,
    only_single: bool,
    plain_together: bool,
}

impl Limited {
    fn new(capacity: usize, drafter: bool, copies: bool) -> Self {
        let mut model = Loop::new(drafter);
        model.copies = copies;
        model.texts.resize(8, Vec::new());
        Self {
            model,
            capacity,
            drafts: 0,
            only_single: false,
            plain_together: false,
        }
    }
}

impl Model for Limited {
    fn device(&mut self) -> &mut Device {
        unreachable!()
    }

    fn chunk(&self) -> usize {
        self.model.chunk()
    }

    fn knobs(&self) -> Vec<Knob> {
        let mut knobs = self.model.knobs();
        if self.capacity == 0 {
            knobs[0].read = None;
        }
        knobs
    }

    fn turn(&mut self, name: &str, value: usize) -> Res<()> {
        self.model.turn(name, value)
    }

    fn forward(&mut self, words: &[u32], pos: usize) -> Res<()> {
        assert!(pos + words.len() <= LIMIT);
        self.model.forward(words, pos)
    }

    fn greedy_after(&mut self, count: usize) -> Res<u32> {
        self.model.greedy_after(count)
    }

    fn sum_of_scores(&mut self) -> Res<u64> {
        self.model.sum_of_scores()
    }

    fn most_guesses(&self, pos: usize) -> usize {
        self.capacity.min(LIMIT.saturating_sub(pos + 1))
    }

    fn guessing(&self) -> Guessing {
        Guessing {
            most: self.capacity * usize::from(self.model.drafter),
            ..Guessing::OFF
        }
    }

    fn copying(&self) -> Copying {
        if self.model.copies {
            Copying {
                most: self.capacity,
                ..self.model.copying()
            }
        } else {
            Copying::OFF
        }
    }

    fn set_drafts(&mut self, drafts: usize) -> Res<()> {
        assert!(drafts <= self.guessing().most);
        self.drafts = drafts;
        Ok(())
    }

    fn guess(&mut self, token: u32, pos: usize) -> Res<Option<(u32, f32)>> {
        assert_eq!(self.drafts, 1);
        assert_eq!(self.model.words.len(), pos);
        self.model.guess(token, pos)
    }

    fn check(&mut self, window: &[u32], pos: usize) -> Res<Vec<u32>> {
        assert!(pos + window.len() <= LIMIT);
        assert!(window.len() <= 1 + self.capacity);
        if self.only_single {
            assert_eq!(window.len(), 1);
        }
        let words = self.model.check(window, pos)?;
        self.model.words.truncate(pos + words.len());
        Ok(words)
    }

    fn slots(&self) -> usize {
        self.model.slots()
    }

    fn shipped_together(&self, _: usize) -> Writing {
        if self.plain_together {
            Writing::PLAIN
        } else {
            self.shipped()
        }
    }

    fn tune_crowd(&mut self, rule: Guessing, _: Reading) -> Res<()> {
        assert!(!self.plain_together || rule.most == 0);
        self.set_drafts(rule.most)
    }

    fn start(&mut self, prompts: &[Vec<u32>]) -> Res<Vec<u32>> {
        assert!(prompts.iter().all(|p| p.len() < LIMIT));
        self.model.start(prompts)
    }

    fn beat(&mut self, slots: &[usize], offers: &[Offer]) -> Res<Vec<Res<Vec<u32>>>> {
        assert!(offers.iter().all(|o| o.words.len() <= self.copying().most));
        let words = self.model.beat(slots, offers)?;
        assert!(self.model.texts.iter().all(|p| p.len() <= LIMIT));
        Ok(words)
    }

    fn last_beat(&mut self) -> Beat {
        self.model.last_beat()
    }
}

#[test]
fn short_walks_never_ask_for_past_rows_or_a_second_draft() -> Res<()> {
    for (capacity, draft) in [(0, false), (1, false), (1, true)] {
        let mut model = Limited::new(capacity, draft, capacity == 1);
        model.only_single = true;
        let track = Track::walk(&mut model, ("short", &prompt()), PLACES, u32::MAX, 0.05)?;
        assert_eq!(track.spots.len(), PLACES);
        assert_eq!(Track::parse(&track.write()), [track]);
    }
    Ok(())
}

#[test]
fn eight_slots_tune_with_zero_or_one_draft_in_a_small_context() -> Res<()> {
    for (capacity, draft, copy, plain) in [
        (0, false, false, true),
        (1, true, false, false),
        (1, true, false, true),
        (1, false, true, false),
    ] {
        let mut model = Limited::new(capacity, draft, copy);
        model.plain_together = plain;
        let mut job = job(&format!("limited-{capacity}-{draft}-{plain}"), &made);
        job.context = LIMIT;
        job.at_once = Some(AtOnce {
            most: 8,
            memory: Box::new(|count| count),
        });
        let tuned = run(&mut model, &job)?;
        assert!(tuned.is_done && (1..=8).contains(&tuned.together.unwrap()));
        assert!(
            tuned
                .costs
                .iter()
                .all(|c| c.next == 0.0 && c.check.len() == 1 + capacity)
        );
        assert_eq!(job.path.with_extension("walk").exists(), draft || copy);
        if !draft && !copy {
            assert_eq!(tuned.costs.len(), 1);
            assert!(tuned.writing.is_none());
        }
        for n in [2, 4, 8] {
            let rule = tuned
                .crowds
                .iter()
                .find(|&&(count, _)| count == n)
                .unwrap()
                .1;
            assert!(rule.guessing.most <= usize::from(draft && !plain));
            assert!(rule.copying.most <= usize::from(copy));
        }
        assert!(stored(&job.path, &job.origin).tuned().is_some());
        std::fs::remove_dir_all(job.path.parent().unwrap())?;
    }
    Ok(())
}

#[test]
fn writing_knobs_and_crowd_measurements_reserve_space_after_long_prompts() -> Res<()> {
    let mut model = Limited::new(0, false, false);
    let long = |_: &str| Ok(vec![2; LIMIT + 1]);
    let mut job = job("long-tuning-prompt", &long);
    job.context = LIMIT;
    job.at_once = Some(AtOnce {
        most: 8,
        memory: Box::new(|count| count),
    });
    let tuned = run(&mut model, &job)?;
    assert!(tuned.is_done);
    assert!(tuned.knobs.iter().any(|(name, _)| name == "chunk"));
    let tuned = run_together(&mut model, &job, &[2, 4, 8])?;
    assert!(tuned.crowds.iter().all(|(_, rule)| *rule == Writing::PLAIN));
    assert!(!job.path.with_extension("walk").exists());
    std::fs::remove_dir_all(job.path.parent().unwrap())?;
    Ok(())
}
