use crate::models::Model;
use crate::rounds::read;
use crate::setting::Reading;
use std::time::Instant;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const STRAY: f64 = 1.5;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Costs {
    pub before: usize,
    pub check: Vec<f64>,
    pub right: f64,
    pub ask: [f64; 2],
    pub next: f64,
    pub follow: [f64; 2],
}

#[derive(Clone, Copy, Debug)]
struct Sample {
    group: usize,
    steps: usize,
    ms: f64,
}

pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

fn fit(samples: &[Sample], groups: usize) -> (Vec<f64>, f64) {
    let of = |group: usize| samples.iter().filter(move |s| s.group == group);
    let usual: Vec<f64> = (0..groups)
        .map(|group| median(of(group).map(|s| s.ms).collect()))
        .collect();
    let kept = |group: usize| of(group).filter(|s| s.ms < STRAY * usual[s.group]);
    let (mut up, mut down) = (0.0, 0.0);
    for group in 0..groups {
        let count = kept(group).count().max(1) as f64;
        let steps = kept(group).map(|s| s.steps as f64).sum::<f64>() / count;
        let ms = kept(group).map(|s| s.ms).sum::<f64>() / count;
        for s in kept(group) {
            let far = s.steps as f64 - steps;
            up += far * (s.ms - ms);
            down += far * far;
        }
    }
    let slope = if down > 0.0 {
        (up / down).max(0.0)
    } else {
        0.0
    };
    let base = |group: usize| median(of(group).map(|s| s.ms - slope * s.steps as f64).collect());
    ((0..groups).map(base).collect(), slope)
}

pub fn list(values: &[f64]) -> String {
    let values: Vec<String> = values
        .iter()
        .map(|v| {
            if *v > 0.0 && *v < 0.001 {
                v.to_string()
            } else {
                format!("{v:.3}")
            }
        })
        .collect();
    values.join(" ")
}

impl Costs {
    pub fn round(&self, sent: usize, right: usize) -> f64 {
        self.check[sent] + self.right * right as f64
    }

    pub fn asked(&self, owed: usize, tried: usize) -> f64 {
        self.ask[0] + self.ask[1] * (owed - 1) as f64 + self.next * (tried - 1) as f64
    }

    pub fn followed(&self, owed: usize) -> f64 {
        self.follow[0] + self.follow[1] * (owed - 1) as f64
    }

    pub fn write(&self) -> String {
        format!(
            "{} ask {} next {} follow {} right {} check {}",
            self.before,
            list(&self.ask),
            list(&[self.next]),
            list(&self.follow),
            list(&[self.right]),
            list(&self.check)
        )
    }

    pub fn parse(line: &str) -> Option<Self> {
        let words: Vec<&str> = line.split_whitespace().collect();
        let after = |name: &str, count: usize| {
            let at = words.iter().position(|w| *w == name)? + 1;
            let end = if count > 0 { at + count } else { words.len() };
            let values = words.get(at..end)?.iter();
            let values: Option<Vec<f64>> = values.map(|v| v.parse().ok()).collect();
            values.filter(|all| !all.is_empty() && all.iter().all(|v| (0.0..1e6).contains(v)))
        };
        let pair = |name| after(name, 2).map(|v| [v[0], v[1]]);
        Some(Self {
            before: words.first()?.parse().ok()?,
            check: after("check", 0).filter(|all| all.iter().all(|&ms| ms > 0.0))?,
            right: after("right", 1)?[0],
            ask: pair("ask")?,
            next: after("next", 1)?[0],
            follow: pair("follow")?,
        })
    }

    pub fn measure(m: &mut dyn Model, text: &[u32], before: usize, turns: usize) -> Res<Self> {
        let most = if m.guessing().most == 0 && m.copying().is_off() {
            0
        } else {
            m.most_guesses(before)
        };
        let has_drafter = most > 0 && m.guessing().most > 0;
        m.tune(if has_drafter { most } else { 0 }, Reading::Usual)?;
        read(m, &text[..before])?;
        let sizes = most + 1;
        let (mut at, mut owed) = (before, 1);
        let (mut asked, mut nexts) = (Vec::new(), Vec::new());
        let (mut checks, mut follows) = (Vec::new(), Vec::new());
        let cycle = if has_drafter { 2 * sizes } else { sizes };
        for round in 0..(turns + 1) * cycle {
            let size = round % sizes + 1;
            let is_warm = round >= cycle;
            let is_asked = has_drafter && (round / sizes).is_multiple_of(2);
            if is_asked {
                let t = Instant::now();
                let first = m.guess(text[at], at)?;
                let ms = t.elapsed().as_secs_f64() * 1e3;
                let (word, _) = first.ok_or("the drafter gave no guess")?;
                if most > 1 {
                    let t = Instant::now();
                    m.guess_on(word)?;
                    if is_warm {
                        nexts.push(t.elapsed().as_secs_f64() * 1e3);
                    }
                }
                if is_warm {
                    let steps = owed - 1;
                    let group = 0;
                    asked.push(Sample { group, steps, ms });
                }
            }
            let t = Instant::now();
            let found = m.check(&text[at..at + size], at)?.len();
            let ms = t.elapsed().as_secs_f64() * 1e3;
            if is_warm {
                let (group, steps) = (size - 1, found - 1);
                if is_asked || !has_drafter {
                    checks.push(Sample { group, steps, ms });
                } else {
                    follows.push((Sample { group, steps, ms }, owed - 1));
                }
            }
            at += found;
            owed = found;
        }
        let (check, right) = fit(&checks, sizes);
        let rest = |&(s, steps): &(Sample, usize)| Sample {
            group: 0,
            steps,
            ms: s.ms - check[s.group] - right * s.steps as f64,
        };
        let one = |samples: &[Sample]| {
            let (base, slope) = fit(samples, 1);
            [base[0].max(0.0), slope]
        };
        let follow = one(&follows.iter().map(rest).collect::<Vec<_>>());
        Ok(Self {
            before,
            ask: one(&asked),
            next: median(nexts),
            follow,
            right,
            check,
        })
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::rounds::tests::{Loop, after, prompt};

    pub fn known() -> Costs {
        Costs {
            before: 1000,
            check: vec![20.0, 22.0, 24.0, 26.0, 28.0, 30.0, 32.0, 34.0],
            right: 0.0,
            ask: [0.9, 0.05],
            next: 0.8,
            follow: [0.5, 0.05],
        }
    }

    #[test]
    fn a_short_measurement_stays_positive_on_disk() {
        let mut costs = known();
        costs.check[0] = 0.00004;
        assert_eq!(Costs::parse(&costs.write()), Some(costs));
    }

    #[test]
    fn costs_come_back_from_their_line_and_broken_lines_do_not() {
        let line = known().write();
        assert_eq!(Costs::parse(&line).unwrap(), known());
        for (from, to) in [
            ("ask 0.900", "ask NaN"),
            ("check 20.000", "check 0.000"),
            ("next 0.800", "next"),
            ("follow", "fellow"),
            ("1000", "many"),
        ] {
            let broken = line.replace(from, to);
            assert_ne!(broken, line);
            assert!(Costs::parse(&broken).is_none(), "{broken}");
        }
    }

    #[test]
    fn a_line_is_found_under_stray_values() {
        let sample = |n: usize| {
            let (group, steps) = (n % 3, n / 3 % 5);
            let ms = 20.0 + 2.0 * group as f64 + 0.3 * steps as f64;
            let ms = if n % 17 == 0 { 3.0 * ms } else { ms };
            Sample { group, steps, ms }
        };
        let samples: Vec<Sample> = (0..150).map(sample).collect();
        let (base, slope) = fit(&samples, 3);
        assert!((slope - 0.3).abs() < 1e-9);
        let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
        assert!(near(base[0], 20.0) && near(base[1], 22.0) && near(base[2], 24.0));
        assert_eq!(fit(&samples[..1], 1).1, 0.0);
    }

    #[test]
    fn every_length_the_model_offers_is_measured() {
        let mut text = prompt();
        while text.len() < 3000 {
            text.push(if text.len() % 9 == 0 { 5 } else { after(&text) });
        }
        for drafter in [false, true] {
            let costs = Costs::measure(&mut Loop::new(drafter), &text, 100, 3).unwrap();
            assert_eq!((costs.before, costs.check.len()), (100, 8));
            assert_eq!(costs.next > 0.0, drafter);
        }
    }
}
