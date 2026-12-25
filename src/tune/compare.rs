use super::search::Sum;
use super::walk::{Track, Walk};
use super::{Res, Steps};
use crate::models::{Model, beat_all, start_all};
use crate::rounds::{Writer, Writing, read};
use crate::setting::Reading;
use std::time::Instant;

const LOST: f64 = 0.99;
const TURNS: usize = 2;

pub struct Judged {
    pub gains: [f64; 2],
    pub calculated: [f64; 2],
    pub measured: [f64; 2],
}

impl Judged {
    pub fn worth(&self) -> f64 {
        let ratio = |of: &[f64; 2]| of[1] / of[0];
        let unforeseen = ratio(&self.measured) / ratio(&self.calculated);
        (self.gains[1] - self.gains[0]).exp() * unforeseen
    }

    pub fn is_kept(&self) -> bool {
        self.worth() >= LOST
    }

    pub fn write(&self) -> String {
        format!(
            "written {:.1} tokens/s (calculated {:.1}), shipped {:.1} ({:.1}), so on all texts {:.3} times shipped{}",
            self.measured[1],
            self.calculated[1],
            self.measured[0],
            self.calculated[0],
            self.worth(),
            if self.is_kept() { "" } else { ", which stays" }
        )
    }
}

pub fn speed_of(sums: &[Sum]) -> f64 {
    let add = |of: &dyn Fn(&Sum) -> f64| sums.iter().map(of).sum();
    let (words, ms) = (add(&|s| s.words), add(&|s| s.ms));
    Sum { words, ms }.speed()
}

fn write_again(m: &mut dyn Model, rule: Writing, prompt: &[u32], known: &Track) -> Res<Sum> {
    m.tune(rule.guessing.most, Reading::Usual)?;
    let mut out = vec![read(m, prompt)?];
    let mut writer = Writer::new(prompt, out[0], rule);
    let words = known.spots.len();
    let t = Instant::now();
    while out.len() <= words {
        out.extend(writer.round(m)?);
    }
    let ms = t.elapsed().as_secs_f64() * 1e3;
    if out[..words] != known.words[..words] {
        return Err("another way of writing gave other words".into());
    }
    let words = words as f64;
    Ok(Sum { words, ms })
}

fn beat_again(m: &mut dyn Model, rule: Writing, prompts: &[Vec<u32>], walks: &[&Walk]) -> Res<Sum> {
    m.tune_crowd(rule.guessing, Reading::Usual)?;
    let mut writers = start_all(m, prompts)?;
    let mut left: Vec<usize> = walks.iter().map(|walk| walk.places.len()).collect();
    let mut words = 0;
    let t = Instant::now();
    while left.iter().all(|&left| left > 0) {
        let found = beat_all(m, &mut writers, &rule.copying)?;
        for (left, new) in left.iter_mut().zip(found) {
            let new = new.len().min(*left);
            words += new;
            *left -= new;
        }
    }
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let words = words as f64;
    Ok(Sum { words, ms })
}

fn fastest(best: Option<Sum>, now: Sum) -> Option<Sum> {
    Some(best.filter(|best| best.ms <= now.ms).unwrap_or(now))
}

impl Steps<'_> {
    fn turn_all(&self, m: &mut dyn Model, is_own: bool) -> Res<()> {
        for (name, value) in &self.shipped {
            let mut own = self.tuned.knobs.iter();
            let own = own.find(|(own, _)| is_own && own == name);
            m.turn(name, own.map_or(*value, |(_, value)| *value))?;
        }
        Ok(())
    }

    pub fn measure_both(
        &self,
        m: &mut dyn Model,
        found: Writing,
        tracks: &[Track],
    ) -> Res<[f64; 2]> {
        let rules = [m.shipped(), found];
        let again = self.texts.iter().zip(tracks);
        let again = again.filter(|(text, _)| text.is_kept_back);
        let mut sums = [Vec::new(), Vec::new()];
        for (n, (text, track)) in again.enumerate() {
            for own in [n % 2, 1 - n % 2] {
                self.turn_all(m, own == 1)?;
                sums[own].push(write_again(m, rules[own], &text.ids, track)?);
            }
        }
        Ok(sums.map(|sums| speed_of(&sums)))
    }
}

pub fn measure_both_together(
    m: &mut dyn Model,
    found: Writing,
    prompts: &[Vec<u32>],
    walks: &[&Walk],
) -> Res<[f64; 2]> {
    let rules = [m.shipped_together(prompts.len()), found];
    let mut best = [None; 2];
    for _ in 0..TURNS {
        for (best, rule) in best.iter_mut().zip(rules) {
            *best = fastest(*best, beat_again(m, rule, prompts, walks)?);
        }
    }
    Ok(best.map(|best| best.map_or(0.0, |best| best.speed())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_luck_of_a_few_texts_does_not_decide() {
        let judged = |calculated, measured| Judged {
            gains: [0.50, 0.52],
            calculated,
            measured,
        };
        let unlucky = judged([104.0, 100.0], [104.6, 100.5]);
        assert!(unlucky.is_kept() && (unlucky.worth() - 1.02).abs() < 0.002);
        let dearer_than_calculated = judged([104.0, 104.0], [104.0, 100.0]);
        assert!(!dearer_than_calculated.is_kept());
        assert!(!judged([0.0, 0.0], [0.0, 0.0]).is_kept());
    }

    #[test]
    fn the_faster_turn_counts() {
        let sum = |ms| Sum { words: 5.0, ms };
        let best = [9.0, 7.0, 8.0].map(sum).into_iter().fold(None, fastest);
        assert_eq!(best, Some(sum(7.0)));
        let all = [sum(10.0), sum(40.0)];
        assert_eq!(speed_of(&all), 200.0);
    }
}
