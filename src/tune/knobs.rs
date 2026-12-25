use super::walk::SENT;
use crate::models::{Knob, Model};
use crate::rounds::{Guessing, Writer, Writing, read};
use crate::setting::Reading;
use crate::sums;
use std::time::Instant;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const FAR: f64 = 1.1;
const NEAR: f64 = 1.03;
const CLOSE: f64 = 1.015;
const FLAT: f64 = 1.003;
const FINALISTS: usize = 3;
const SEEN: usize = 12;
const TURNS: usize = 3;
const WRITTEN: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tried {
    pub at: usize,
    pub ms: f64,
}

pub struct Chosen {
    pub at: usize,
    pub tried: Vec<Tried>,
}

fn climb(
    count: usize,
    turns: usize,
    mut measure: impl FnMut(usize) -> Res<(f64, u64)>,
) -> Res<Chosen> {
    let mut tried: Vec<Tried> = Vec::new();
    let best = |tried: &[Tried]| tried.iter().map(|t| t.ms).fold(f64::MAX, f64::min);
    let mut first = None;
    let mut run = |at: usize, tried: &mut Vec<Tried>| -> Res<Option<f64>> {
        let (ms, sum) = measure(at)?;
        if *first.get_or_insert(sum) != sum {
            return Ok(None);
        }
        match tried.iter_mut().find(|t| t.at == at) {
            Some(own) => own.ms = own.ms.min(ms),
            None => tried.push(Tried { at, ms }),
        }
        Ok(Some(ms))
    };
    for at in (0..count).step_by(2) {
        let ms = run(at, &mut tried)?;
        if ms.is_some_and(|ms| ms > FAR * best(&tried)) {
            break;
        }
    }
    let middle = tried.iter().min_by(|a, b| a.ms.total_cmp(&b.ms));
    let Some(middle) = middle.map(|t| t.at) else {
        return Ok(Chosen { at: 0, tried });
    };
    for at in [middle.wrapping_sub(1), middle + 1] {
        if at < count {
            run(at, &mut tried)?;
        }
    }
    for _ in 1..turns {
        tried.sort_by(|a, b| a.ms.total_cmp(&b.ms));
        let least = best(&tried);
        let near = tried.iter().filter(|t| t.ms <= NEAR * least);
        let again: Vec<usize> = near.take(FINALISTS).map(|t| t.at).collect();
        if again.len() < 2 {
            break;
        }
        for at in again {
            run(at, &mut tried)?;
        }
    }
    let least = best(&tried);
    let mut flat: Vec<usize> = tried
        .iter()
        .filter(|t| t.ms <= FLAT * least)
        .map(|t| t.at)
        .collect();
    flat.sort_unstable();
    tried.sort_by_key(|t| t.at);
    Ok(Chosen {
        at: flat[flat.len() / 2],
        tried,
    })
}

fn time_reading(m: &mut dyn Model, text: &[u32]) -> Res<(f64, u64)> {
    m.tune(0, Reading::Usual)?;
    let t = Instant::now();
    read(m, text)?;
    let ms = t.elapsed().as_secs_f64() * 1e3;
    Ok((ms, m.sum_of_scores()?))
}

fn written(m: &mut dyn Model, text: &[u32], before: usize) -> Res<u64> {
    m.tune(0, Reading::Usual)?;
    read(m, &text[..before])?;
    let (mut at, mut sum) = (before, sums::START);
    let sizes = m.most_guesses(before) + 1;
    for round in 0..SEEN {
        let found = m.check(&text[at..at + round % sizes + 1], at)?;
        for (row, word) in found.iter().enumerate() {
            m.greedy_after(row + 1)?;
            sum = sums::add(sum, &word.to_le_bytes());
            sum = sums::add(sum, &m.sum_of_scores()?.to_le_bytes());
        }
        at += found.len();
    }
    Ok(sum)
}

fn write_timed(m: &mut dyn Model, prompt: &[u32], rule: Writing, best: &mut Vec<f64>) -> Res<()> {
    m.tune(rule.guessing.most, Reading::Usual)?;
    let first = read(m, prompt)?;
    let (mut writer, mut words) = (Writer::new(prompt, first, rule), 0);
    for round in 0.. {
        if words >= WRITTEN {
            break;
        }
        let t = Instant::now();
        words += writer.round(m)?.len();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        match best.get_mut(round) {
            Some(best) => *best = best.min(ms),
            None => best.push(ms),
        }
    }
    Ok(())
}

fn time_writing(m: &mut dyn Model, knob: &Knob, prompts: &[Vec<u32>]) -> Res<Vec<f64>> {
    let mut rule = Writing::PLAIN;
    if m.guessing().most > 0 {
        rule.guessing = Guessing {
            most: m.most_guesses(0),
            keep: SENT,
            go_on: SENT,
        };
    }
    let count = knob.values.len();
    let mut best = vec![vec![Vec::new(); prompts.len()]; count];
    let mut near: Vec<usize> = (0..count).collect();
    let mut spent = Vec::new();
    for _ in 0..TURNS {
        for &own in &near {
            m.turn(knob.name, knob.values[own])?;
            for (prompt, best) in prompts.iter().zip(&mut best[own]) {
                write_timed(m, prompt, rule, best)?;
            }
        }
        spent = best.iter().map(|own| own.iter().flatten().sum()).collect();
        let least = spent.iter().copied().fold(f64::MAX, f64::min);
        near.retain(|&own| spent[own] <= CLOSE * least);
        near.reverse();
        if near.len() < 2 {
            break;
        }
    }
    Ok(spent)
}

pub fn tune_reading(m: &mut dyn Model, knob: &Knob, text: &[u32]) -> Res<Chosen> {
    climb(knob.values.len(), 2, |at| {
        m.turn(knob.name, knob.values[at])?;
        time_reading(m, text)
    })
}

fn choose(spent: &[f64], mut is_same: impl FnMut(usize) -> Res<bool>) -> Res<Chosen> {
    let mut left: Vec<usize> = (0..spent.len()).collect();
    while !left.is_empty() {
        let least = left.iter().map(|&i| spent[i]).fold(f64::MAX, f64::min);
        let flat = left.iter().filter(|&&i| spent[i] <= FLAT * least);
        let flat: Vec<usize> = flat.copied().collect();
        let own = flat[flat.len() / 2];
        if own == 0 || is_same(own)? {
            let tried = left.iter().map(|&at| Tried { at, ms: spent[at] });
            let tried = tried.collect();
            return Ok(Chosen { at: own, tried });
        }
        left.retain(|&i| i != own);
    }
    Ok(Chosen {
        at: 0,
        tried: Vec::new(),
    })
}

pub fn tune_writing(
    m: &mut dyn Model,
    knob: &Knob,
    (text, before): (&[u32], usize),
    prompts: &[Vec<u32>],
) -> Res<Chosen> {
    let spent = time_writing(m, knob, prompts)?;
    m.turn(knob.name, knob.values[0])?;
    let first = written(m, text, before)?;
    choose(&spent, |own| {
        m.turn(knob.name, knob.values[own])?;
        Ok(written(m, text, before)? == first)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rounds::tests::{Loop, prompt};

    fn climbed(ms: &[f64], sums: &[u64]) -> (usize, usize) {
        let mut runs = 0;
        let found = climb(ms.len(), 2, |at| {
            runs += 1;
            Ok((ms[at], sums[at]))
        });
        (found.unwrap().at, runs)
    }

    #[test]
    fn the_fastest_value_is_found_without_trying_all() {
        let ms = [
            90.0, 70.0, 55.0, 50.0, 42.0, 40.0, 43.0, 60.0, 80.0, 95.0, 99.0,
        ];
        let (found, runs) = climbed(&ms, &[1; 11]);
        assert_eq!(found, 5);
        assert!(runs <= 10, "{runs}");
    }

    #[test]
    fn every_value_writes_the_same_texts() {
        let (mut m, prompt) = (Loop::new(true), prompt());
        let knob = Knob {
            read: None,
            ..m.knobs().remove(0)
        };
        let long: Vec<u32> = prompt.iter().copied().cycle().take(400).collect();
        let prompts = [prompt.clone(), prompt[..50].to_vec()];
        let found = tune_writing(&mut m, &knob, (&long, 60), &prompts).unwrap();
        assert_eq!((found.tried.len(), prompts.len()), (3, 2));
        assert!(found.tried.iter().all(|t| t.ms > 0.0 && t.ms < 1e3));
    }

    #[test]
    fn the_middle_of_a_flat_top_is_taken() {
        let ms = [90.0, 40.05, 40.0, 40.02, 60.0];
        assert_eq!(climbed(&ms, &[1; 5]).0, 2);
        assert_eq!(climbed(&[40.0], &[1]).0, 0);
        assert_eq!(climbed(&[], &[]).0, 0);
    }

    #[test]
    fn a_value_that_changes_the_scores_is_never_taken() {
        let ms = [50.0, 45.0, 30.0, 44.0, 48.0];
        assert_eq!(climbed(&ms, &[1, 1, 2, 1, 1]).0, 3);
        assert_eq!(climbed(&ms, &[1, 2, 2, 2, 2]).0, 0);
        let chosen = |odd: &[usize]| choose(&ms, |own| Ok(!odd.contains(&own))).unwrap().at;
        assert_eq!(
            (chosen(&[]), chosen(&[2]), chosen(&[1, 2, 3, 4])),
            (2, 3, 0)
        );
    }
}
