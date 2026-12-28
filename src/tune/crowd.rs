use super::costs::{list, median};
use super::search::{Found, PARTS, WORTH, copies_of, guesses_of, middle, parts_of, planned};
use super::walk::{Place, Walk, sure_of};
use crate::models::{Beat, Model, beat_with, start_all};
use crate::rounds::{Copying, Guessing, Offer, ROWS_TOGETHER, Writing, chances, share_out};
use crate::setting::Reading;
use crate::threads::in_parallel;
use std::collections::BTreeMap;
use std::time::Instant;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const NEVER: f32 = 2.0;
const BLOCKS: usize = 2;
const BEATS: usize = 3;
const LIMITS: [f32; 2] = [0.5, 0.8];
const POINTS: usize = 8;

#[derive(Clone, Debug, PartialEq)]
pub struct Shared {
    pub agents: usize,
    pub most: usize,
    pub plain: f64,
    pub rows: Vec<(f64, f64)>,
    pub accepted: f64,
    pub step: [f64; 2],
}

struct Sample {
    is_guessing: bool,
    ms: f64,
    accepted: usize,
    beat: Beat,
}

fn plane(points: &[(f64, f64, f64)]) -> [f64; 2] {
    let sum = |of: &dyn Fn(&(f64, f64, f64)) -> f64| points.iter().map(of).sum::<f64>();
    let (aa, ab, bb) = (
        sum(&|p| p.0 * p.0),
        sum(&|p| p.0 * p.1),
        sum(&|p| p.1 * p.1),
    );
    let (az, bz) = (sum(&|p| p.0 * p.2), sum(&|p| p.1 * p.2));
    let size = aa * bb - ab * ab;
    if size > 1e-6 * aa * bb {
        let both = [(az * bb - bz * ab) / size, (bz * aa - az * ab) / size];
        if both.iter().all(|&v| v >= 0.0) {
            return both;
        }
    }
    [if aa > 0.0 { az / aa } else { 0.0 }, 0.0]
}

impl Shared {
    fn of(agents: usize, most: usize, samples: &[Sample]) -> Self {
        let steps: Vec<_> = samples
            .iter()
            .filter(|s| s.beat.steps > 0)
            .map(|s| {
                (
                    s.beat.steps as f64,
                    s.beat.drafted as f64,
                    1e3 * s.beat.ahead,
                )
            })
            .collect();
        let rest = |s: &Sample| s.ms - 1e3 * s.beat.ahead;
        let (alone, guessing): (Vec<&Sample>, Vec<_>) =
            samples.iter().partition(|s| !s.is_guessing);
        let mut by_rows: BTreeMap<usize, Vec<&Sample>> = BTreeMap::new();
        for sample in guessing {
            by_rows.entry(sample.beat.rows).or_default().push(sample);
        }
        let (mut up, mut down) = (0.0, 0.0);
        for own in by_rows.values() {
            let mean = |value: &dyn Fn(&Sample) -> f64| {
                own.iter().map(|s| value(s)).sum::<f64>() / own.len() as f64
            };
            let (words, ms) = (mean(&|s| s.accepted as f64), mean(&rest));
            for s in own {
                let far = s.accepted as f64 - words;
                up += far * (rest(s) - ms);
                down += far * far;
            }
        }
        let accepted = if down > 0.0 {
            (up / down).max(0.0)
        } else {
            0.0
        };
        let mut points: BTreeMap<usize, Vec<(f64, f64)>> = BTreeMap::new();
        for (rows, own) in by_rows {
            let base = |s: &&Sample| rest(s) - accepted * (s.accepted - agents) as f64;
            let own = own.iter().map(|s| (rows as f64, base(s)));
            let point = rows.div_ceil(agents.div_ceil(POINTS));
            points.entry(point).or_default().extend(own);
        }
        let mut least = 0.0f64;
        let rows = points.into_values().map(|own| {
            let (rows, ms): (Vec<_>, Vec<_>) = own.into_iter().unzip();
            least = least.max(median(ms));
            (median(rows), least)
        });
        Self {
            agents,
            most,
            rows: rows.collect(),
            plain: median(alone.iter().map(|s| rest(s)).collect()),
            accepted,
            step: plane(&steps),
        }
    }

    pub fn measure(m: &mut dyn Model, prompts: &[Vec<u32>]) -> Res<Self> {
        let agents = prompts.len();
        let shipped = m.shipped_together(agents);
        let most = shipped.guessing.most;
        let copied = if shipped.copying.is_off() {
            0
        } else {
            (shipped.copying.most * agents).min(ROWS_TOGETHER.saturating_sub(agents))
        };
        let all = |most, keep, go_on| Guessing { most, keep, go_on };
        let mut rules = vec![(Guessing::OFF, 0)];
        let probe = (most > 0).then_some(all(1, NEVER, NEVER));
        rules.extend(probe.map(|rule| (rule, 0)));
        rules.extend((1..=most).map(|n| (all(n, 0.0, 0.0), 0)));
        let limited = |&v: &f32| (1..=most).map(move |n| (all(n, v, v), 0));
        rules.extend(LIMITS.iter().flat_map(limited));
        let more = (most + 1..=copied / agents).map(|n| n * agents);
        let rest = (!copied.is_multiple_of(agents)).then_some(copied);
        rules.extend(
            more.chain(rest)
                .map(|rows| (probe.unwrap_or(Guessing::OFF), rows)),
        );
        let mut samples = Vec::new();
        let split = rules.partition_point(|(rule, _)| rule.most == 0);
        for rules in [&rules[..split], &rules[split..]] {
            let Some(&(warm, _)) = rules.first() else {
                continue;
            };
            m.tune_crowd(warm, Reading::Usual)?;
            start_all(m, prompts)?;
            beat_with(m, &vec![Offer::default(); agents])?;
            for &(rule, copied) in (0..BLOCKS).flat_map(|_| rules) {
                m.tune_crowd(rule, Reading::Usual)?;
                let offer = |text| {
                    let words = vec![0; copied / agents + usize::from(text < copied % agents)];
                    Offer {
                        is_alone: !words.is_empty(),
                        words,
                        sure: 1.0,
                    }
                };
                let offers: Vec<Offer> = (0..agents).map(offer).collect();
                for n in 0..=BEATS {
                    m.last_beat();
                    let t = Instant::now();
                    let found = beat_with(m, &offers)?;
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    if n > 0 {
                        samples.push(Sample {
                            is_guessing: rule.most > 0 || copied > 0,
                            ms,
                            accepted: found.iter().map(Vec::len).sum(),
                            beat: m.last_beat(),
                        });
                    }
                }
            }
        }
        Ok(Self::of(agents, most, &samples))
    }

    pub fn between(low: &Self, high: &Self, agents: usize) -> Self {
        let far = (agents - low.agents) as f64 / (high.agents - low.agents) as f64;
        let mix = |a: f64, b: f64| a + (b - a) * far;
        let first = low.check(low.agents);
        let base = mix(first, high.check(high.agents));
        let more = |rows: usize| low.check(rows - agents + low.agents) - first;
        let rows = agents..=ROWS_TOGETHER;
        Self {
            agents,
            most: low.most,
            plain: mix(low.plain, high.plain),
            rows: rows.map(|rows| (rows as f64, base + more(rows))).collect(),
            accepted: mix(low.accepted, high.accepted),
            step: [0, 1].map(|i| mix(low.step[i], high.step[i])),
        }
    }

    pub fn total(&self, walks: &[&Walk], rule: &Writing) -> f64 {
        if *rule == Writing::PLAIN {
            return if self.plain > 0.0 {
                1e3 * self.agents as f64 / self.plain
            } else {
                0.0
            };
        }
        let many = walks.len().max(4 * self.agents);
        let walks: Vec<&Walk> = walks.iter().copied().cycle().take(many).collect();
        self.drive(&walks, rule)
    }

    pub fn write(&self) -> String {
        format!(
            "{} agents plain {} step {} right {} check {}",
            self.agents,
            list(&[self.plain]),
            list(&self.step),
            list(&[self.accepted]),
            self.rows
                .iter()
                .map(|(rows, ms)| format!("{rows}: {ms:.1}"))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }

    fn check(&self, rows: usize) -> f64 {
        let rows = rows as f64;
        let above = self.rows.partition_point(|(own, _)| *own < rows);
        let at = above.clamp(1, self.rows.len().max(2) - 1);
        match self.rows[..] {
            [] => self.plain,
            [(_, ms)] => ms,
            ref all => {
                let ((low, from), (high, to)) = (all[at - 1], all[at]);
                from + (to - from) * ((rows - low) / (high - low)).max(0.0)
            }
        }
    }

    pub fn drive(&self, walks: &[&Walk], rule: &Writing) -> f64 {
        let most = rule.guessing.most;
        let mut waiting = walks.iter();
        let mut agents: Vec<(&Walk, usize)> = Vec::new();
        let (mut words, mut ms) = (0, 0.0);
        loop {
            while agents.len() < self.agents {
                match waiting.next() {
                    Some(walk) if walk.places.is_empty() => (),
                    Some(walk) => agents.push((walk, 0)),
                    None => {
                        return if ms > 0.0 {
                            1e3 * words as f64 / ms
                        } else {
                            0.0
                        };
                    }
                }
            }
            let mut steps = vec![0; most.max(1) - 1];
            let place = |(walk, at): &(&Walk, usize)| window_of(&walk.places[*at], rule);
            let windows: Vec<Window> = agents.iter().map(place).collect();
            let sent: Vec<Vec<f32>> = windows.iter().map(|w| w.chances.clone()).collect();
            let sent = share_out(ROWS_TOGETHER.saturating_sub(agents.len()), &sent);
            let rows = agents.len() + sent.iter().sum::<usize>();
            let mut accepted = 0;
            for (((walk, at), window), sent) in agents.iter_mut().zip(&windows).zip(sent) {
                let ahead = steps.iter_mut().take(window.steps);
                ahead.for_each(|rows| *rows += 1);
                let right = window.right.min(sent).min(walk.places.len() - *at - 1);
                accepted += 1 + right;
                *at += 1 + right;
            }
            agents.retain(|(walk, at)| *at < walk.places.len());
            words += accepted;
            ms += match most == 0 && rows <= self.agents {
                true => self.plain,
                false => {
                    let made = steps.iter().filter(|&&rows| rows > 0);
                    let ahead = made.map(|&rows| self.step[0] + self.step[1] * rows as f64);
                    let more = self.accepted * accepted.saturating_sub(self.agents) as f64;
                    self.check(rows) + more + ahead.sum::<f64>()
                }
            };
        }
    }
}

struct Window {
    chances: Vec<f32>,
    right: usize,
    steps: usize,
}

fn window_of(place: &Place, rule: &Writing) -> Window {
    let Writing { guessing, copying } = rule;
    if place.is_copied(rule) {
        return Window {
            chances: chances(copying.sure, copying.most),
            right: place.copied,
            steps: 0,
        };
    }
    let (kept, tried) = match guessing.most {
        0 => (0, 1),
        _ => planned(place, guessing),
    };
    Window {
        chances: place.sure[..kept].to_vec(),
        right: place.right,
        steps: tried - 1,
    }
}

fn gain_of(walks: &[&Walk], costs: &Shared, rule: &Writing) -> f64 {
    let [own, plain] = [rule, &Writing::PLAIN].map(|rule| costs.total(walks, rule));
    if plain > 0.0 { (own / plain).ln() } else { 0.0 }
}

pub fn gain_of_all(walks: &[Walk], costs: &Shared, rule: &Writing) -> f64 {
    gain_of(&walks.iter().collect::<Vec<_>>(), costs, rule)
}

pub fn best(walks: &[Walk], costs: &Shared, shipped: &Copying) -> Found<Writing> {
    let parts = parts_of(walks);
    let used = |is_used: &dyn Fn(usize) -> bool| -> Vec<&Walk> {
        let used = walks.iter().enumerate().filter(|(i, _)| is_used(*i));
        used.map(|(_, walk)| walk).collect()
    };
    let gain =
        |rule: &Writing, is_used: &dyn Fn(usize) -> bool| gain_of(&used(is_used), costs, rule);
    let guessed = guesses_of(costs.most).into_iter().map(|(guessing, at)| {
        let copying = *shipped;
        (Writing { guessing, copying }, at)
    });
    let guessed: Vec<_> = guessed.collect();
    let choose = |is_used: &dyn Fn(usize) -> bool| {
        let walks = used(is_used);
        let best = |rules: &[(Writing, Vec<usize>)]| {
            let gains = in_parallel(rules.len(), |range| {
                let gains = range.map(|i| gain_of(&walks, costs, &rules[i].0));
                gains.collect::<Vec<_>>()
            });
            let gains: Vec<f64> = gains.into_iter().flatten().collect();
            middle(rules, &gains).unwrap_or(Writing::PLAIN)
        };
        let first = best(&guessed);
        let copied = copies_of(shipped.most, first.guessing).into_iter();
        let copied = copied.map(|(mut rule, at)| {
            rule.copying.sure = sure_of(&walks, &rule);
            (rule, at)
        });
        let copied: Vec<_> = copied.collect();
        match copied.is_empty() {
            true => first,
            false => [first, best(&copied)]
                .into_iter()
                .max_by(|a, b| gain_of(&walks, costs, a).total_cmp(&gain_of(&walks, costs, b)))
                .unwrap_or(first),
        }
    };
    let unseen = |part: usize| gain(&choose(&|i| parts[i] != part), &|i| parts[i] == part);
    let unseen = (0..PARTS).map(unseen).sum::<f64>() / PARTS as f64;
    let (rule, unseen) = match unseen > WORTH {
        true => (choose(&|_| true), unseen),
        false => (Writing::PLAIN, 0.0),
    };
    Found {
        rule,
        gain: gain(&rule, &|_| true).exp(),
        unseen: unseen.exp(),
    }
}

#[cfg(test)]
mod tests {
    use super::super::walk::Place;
    use super::*;

    fn shared() -> Shared {
        Shared {
            agents: 2,
            most: 2,
            plain: 30.0,
            rows: vec![(2.0, 32.0), (4.0, 40.0), (6.0, 50.0)],
            accepted: 0.5,
            step: [1.0, 0.25],
        }
    }

    fn walk(rights: &[usize], sure: &[f32]) -> Walk {
        let place = |&right: &usize| Place {
            right,
            sure: sure.to_vec(),
            ..Place::default()
        };
        Walk {
            kind: "text".into(),
            places: rights.iter().map(place).collect(),
        }
    }

    #[test]
    fn agents_are_driven_beat_by_beat() {
        let (a, b) = (walk(&[2, 0, 0, 0], &[0.9, 0.6]), walk(&[0, 0, 0], &[0.4]));
        let costs = shared();
        assert_eq!(costs.drive(&[&a, &b], &Writing::PLAIN), 1e3 * 6.0 / 90.0);
        let rule = Writing {
            guessing: Guessing {
                most: 2,
                keep: 0.3,
                go_on: 0.5,
            },
            ..Writing::PLAIN
        };
        let first = 45.0 + 0.5 * 2.0 + 1.25;
        let second = 45.0 + 1.25;
        let speed = costs.drive(&[&a, &b], &rule);
        assert!(
            (speed - 1e3 * 6.0 / (first + second)).abs() < 1e-9,
            "{speed}"
        );
    }

    #[test]
    fn times_come_back_from_beats() {
        let known = shared();
        let mut samples = Vec::new();
        for group in 0..4 {
            for n in 0..8 {
                let (steps, drafted) = (group / 2 + n % 2, (group / 2 + n % 2) * (1 + n % 3));
                let accepted = 2 + n % (group + 1);
                let ahead = known.step[0] * steps as f64 + known.step[1] * drafted as f64;
                let ms = match group {
                    0 => known.plain,
                    _ => known.rows[group - 1].1 + known.accepted * (accepted - 2) as f64,
                };
                let beat = Beat {
                    rows: 2 * group,
                    steps,
                    drafted,
                    ahead: ahead / 1e3,
                };
                samples.push(Sample {
                    is_guessing: group > 0,
                    ms: ms + ahead,
                    accepted: if group == 0 { 2 } else { accepted },
                    beat,
                });
            }
        }
        let found = Shared::of(2, 2, &samples);
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-6, "{found:?}");
        near(found.plain, known.plain);
        near(found.accepted, known.accepted);
        assert_eq!(found.rows.len(), 3);
        for (a, b) in found.rows.iter().zip(&known.rows) {
            near(a.0, b.0);
            near(a.1, b.1);
        }
        found
            .step
            .iter()
            .zip(&known.step)
            .for_each(|(a, b)| near(*a, *b));
    }

    #[test]
    fn a_jump_between_two_lengths_is_seen() {
        let mut costs = shared();
        costs.rows = vec![(2.0, 30.0), (3.0, 45.0), (4.0, 47.0)];
        let times = [2, 3, 4, 5].map(|rows| costs.check(rows));
        assert_eq!(times, [30.0, 45.0, 47.0, 49.0]);
        costs.rows.truncate(1);
        assert_eq!(costs.check(4), 30.0);
    }

    #[test]
    fn times_between_two_numbers_lie_on_the_line_between_them() {
        let line = |agents: usize| Shared {
            agents,
            most: 1,
            plain: 20.0 + agents as f64,
            rows: [agents, 40, 64]
                .map(|rows| (rows as f64, 25.0 + 0.5 * agents as f64 + 1.5 * rows as f64))
                .to_vec(),
            accepted: 0.01 * agents as f64,
            step: [1.0, 0.02 * agents as f64],
        };
        let alone = |agents| Shared {
            rows: vec![(agents as f64, line(agents).check(agents))],
            ..line(agents)
        };
        for (low, high) in [(16, 32), (32, 64)] {
            for agents in low + 1..high {
                let found = Shared::between(&line(low), &alone(high), agents);
                let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} {b} {agents}");
                let known = line(agents);
                (agents..=64).for_each(|rows| near(found.check(rows), known.check(rows)));
                near(found.plain, known.plain);
                near(found.accepted, known.accepted);
                near(found.step[1], known.step[1]);
            }
        }
    }

    #[test]
    fn agents_guess_only_where_it_pays() {
        let good: Vec<Walk> = (0..20).map(|_| walk(&[2; 30], &[0.95, 0.9])).collect();
        let best = |walks: &[Walk]| best(walks, &shared(), &Copying::OFF).rule;
        assert!(best(&good).guessing.most > 0);
        let bad: Vec<Walk> = (0..20).map(|_| walk(&[0; 30], &[0.95, 0.9])).collect();
        assert_eq!(best(&bad), Writing::PLAIN);
    }

    #[test]
    fn copies_are_shared_out_with_the_guesses() {
        let costs = Shared {
            agents: 20,
            rows: vec![(20.0, 32.0), (64.0, 60.0)],
            ..shared()
        };
        let copied = |copied: usize| Walk {
            places: vec![
                Place {
                    long: 20,
                    copied,
                    ..Place::default()
                };
                80
            ],
            ..walk(&[], &[])
        };
        let (good, bad) = (vec![copied(7); 20], vec![copied(0); 20]);
        let shipped = Copying {
            alone: 16,
            agreed: 0,
            most: 7,
            sure: 0.9,
        };
        let rule = Writing {
            copying: shipped,
            ..Writing::PLAIN
        };
        let all: Vec<&Walk> = good.iter().collect();
        let (plain, own) = (1e3 * 20.0 / 30.0, costs.drive(&all, &rule));
        let beat = costs.check(64) + 0.5 * 44.0;
        assert!(
            own > plain && (own / (1e3 * 64.0 / beat) - 1.0).abs() < 0.05,
            "{own}"
        );
        let found = best(&good, &costs, &shipped).rule;
        assert!(found.copying.sure > 0.99 && found.copying.is_alone(20));
        assert_eq!(best(&bad, &costs, &shipped).rule, Writing::PLAIN);
    }
}
