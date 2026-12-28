use super::compare::{Judged, measure_both_together, speed_of};
use super::crowd::{self, Shared, gain_of_all};
use super::file::Tuned;
use super::search::drive;
use super::walk::Walk;
use super::{Job, Steps, apply, read_file, texts};
use crate::models::Model;
use crate::rounds::Writing;
use crate::setting::Usual;
use std::time::Instant;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const ENOUGH: f64 = 0.98;
const UNCHECKED: f64 = 1.03;
const NARROW: usize = 8;

pub struct AtOnce<'a> {
    pub most: usize,
    pub memory: Box<dyn Fn(usize) -> usize + 'a>,
}

struct Point {
    costs: Shared,
    own: Writing,
    rule: Writing,
    total: f64,
}

fn first_numbers(most: usize) -> Vec<usize> {
    let doubled = std::iter::successors(Some(2), |count| Some(2 * count));
    let doubled = doubled.take_while(|&count| count < most);
    doubled.chain([most]).collect()
}

fn middle(totals: &[(usize, f64)]) -> Option<usize> {
    let best = (0..totals.len()).max_by(|&a, &b| totals[a].1.total_cmp(&totals[b].1))?;
    let gap = |at: usize| Some((totals.get(at)?.0, totals.get(at + 1)?.0));
    let gaps = [best.checked_sub(1).and_then(gap), gap(best)];
    let (low, high) = gaps.into_iter().flatten().max_by_key(|gap| gap.1 - gap.0)?;
    let is_wide = high - low > 1 + low / NARROW;
    is_wide.then_some((low + high) / 2)
}

fn enough(totals: &[(usize, f64)]) -> usize {
    let best = totals.iter().map(|total| total.1).fold(0.0, f64::max);
    let mut good = totals.iter().filter(|total| total.1 >= ENOUGH * best);
    good.next().map_or(1, |total| total.0)
}

fn confirmed(
    points: &mut [Point],
    walks: &[&Walk],
    alone: f64,
    mut judge: impl FnMut(&Point) -> Res<Writing>,
) -> Res<usize> {
    let mut seen = vec![false; points.len()];
    loop {
        let totals =
            std::iter::once((1, alone)).chain(points.iter().map(|p| (p.costs.agents, p.total)));
        let count = enough(&totals.collect::<Vec<_>>());
        let Some(i) = points.iter().position(|p| p.costs.agents == count) else {
            return Ok(count);
        };
        if seen[i] {
            return Ok(count);
        }
        seen[i] = true;
        let point = &mut points[i];
        let rule = judge(point)?;
        if point.rule == rule {
            return Ok(count);
        }
        point.rule = rule;
        point.total = point.costs.total(walks, &rule);
    }
}

fn calculated(
    points: &[Point],
    walks: &[&Walk],
    most_guesses: &dyn Fn(usize) -> usize,
) -> Vec<(usize, f64)> {
    let between = |pair: &[Point]| {
        let (low, high) = (&pair[0], &pair[1]);
        let total = |count| {
            let mut rule = low.rule;
            rule.guessing.most = rule.guessing.most.min(most_guesses(count));
            let costs = Shared::between(&low.costs, &high.costs, count);
            (count, costs.total(walks, &rule))
        };
        let inner = (low.costs.agents + 1..high.costs.agents).map(total);
        inner
            .chain([(high.costs.agents, high.total)])
            .collect::<Vec<_>>()
    };
    let first = points
        .first()
        .map(|point| (point.costs.agents, point.total));
    first
        .into_iter()
        .chain(points.windows(2).flat_map(between))
        .collect()
}

impl Steps<'_> {
    fn choose(&self, m: &mut dyn Model, walks: &[Walk], count: usize) -> Res<(Shared, Writing)> {
        let prompt = |i: usize| self.texts[i % self.texts.len()].ids.clone();
        let costs = Shared::measure(m, &(0..count).map(prompt).collect::<Vec<_>>())?;
        self.say(&costs.write());
        if m.shipped_together(count) == Writing::PLAIN {
            return Ok((costs, Writing::PLAIN));
        }
        let used = self.texts.iter().filter(|t| !t.is_kept_back).count();
        let own = crowd::best(&walks[..used], &costs, &m.shipped_together(count).copying);
        self.say(&format!(
            "{count} agents write {}, calculated {:.3} times no guesses, {:.3} on texts not used for choosing",
            own.rule, own.gain, own.unseen
        ));
        Ok((costs, own.rule))
    }

    fn judge(
        &self,
        m: &mut dyn Model,
        walks: &[Walk],
        costs: &Shared,
        own: Writing,
    ) -> Res<Writing> {
        let count = costs.agents;
        let used = self.texts.iter().filter(|t| !t.is_kept_back).count();
        let of = || (used..used + count).map(|i| i % walks.len());
        let rules = [m.shipped_together(count), own];
        if rules[0] == own {
            return Ok(own);
        }
        let prompts: Vec<_> = of().map(|i| self.texts[i].ids.clone()).collect();
        let own_walks: Vec<&Walk> = of().map(|i| &walks[i]).collect();
        let judged = Judged {
            gains: rules.map(|rule| gain_of_all(walks, costs, &rule)),
            calculated: rules.map(|rule| costs.drive(&own_walks, &rule)),
            measured: measure_both_together(m, own, &prompts, &own_walks)?,
        };
        self.say(&judged.write());
        Ok(if judged.is_kept() { own } else { rules[0] })
    }

    fn set_rule(&mut self, count: usize, rule: Writing) -> Res<()> {
        let crowds = &mut self.tuned.crowds;
        crowds.retain(|(known, _)| *known != count);
        crowds.push((count, rule));
        crowds.sort_by_key(|(count, _)| *count);
        self.save()
    }

    fn point(&mut self, m: &mut dyn Model, walks: &[Walk], count: usize) -> Res<Point> {
        let (costs, own) = self.choose(m, walks, count)?;
        let rules = [m.shipped_together(count), own];
        let [shipped, gain] = rules.map(|rule| gain_of_all(walks, &costs, &rule));
        let is_better = gain - shipped > UNCHECKED.ln();
        let rule = rules[usize::from(is_better)];
        self.set_rule(count, rule)?;
        Ok(Point {
            total: costs.total(&walks.iter().collect::<Vec<_>>(), &rule),
            costs,
            own,
            rule,
        })
    }

    pub fn find_together(&mut self, m: &mut dyn Model, at_once: &AtOnce) -> Res<()> {
        let most = at_once.most.min(m.slots());
        if most < 2 {
            return Ok(());
        }
        let alone = apply(m, Some(&self.tuned))?.now;
        let walks = if alone == Writing::PLAIN
            && (2..=most).all(|n| m.shipped_together(n) == Writing::PLAIN)
        {
            Vec::new()
        } else {
            self.behind(&self.walk(m)?, 0, m.shipped_together(2).copying.most)
        };
        let all: Vec<&Walk> = walks.iter().collect();
        let alone = self.tuned.costs.first().map_or(0.0, |costs| {
            if alone == Writing::PLAIN {
                return 1e3 / costs.round(0, 0);
            }
            let sums = walks.iter().map(|walk| drive(walk, &alone, costs));
            speed_of(&sums.collect::<Vec<_>>())
        });
        let mut points = Vec::new();
        for count in first_numbers(most) {
            points.push(self.point(m, &walks, count)?);
        }
        let measured = |points: &[Point]| {
            let totals = points.iter().map(|p| (p.costs.agents, p.total));
            [(1, alone)].into_iter().chain(totals).collect::<Vec<_>>()
        };
        for is_first in [true, false] {
            let most_guesses = |count| m.shipped_together(count).guessing.most;
            let next = match is_first {
                true => middle(&measured(&points)),
                false => {
                    let totals = calculated(&points, &all, &most_guesses);
                    Some(enough(&[&[(1, alone)], &totals[..]].concat()))
                }
            };
            let is_known = |count| points.iter().any(|p| p.costs.agents == count);
            if let Some(count) = next.filter(|&count| count > 1 && !is_known(count)) {
                let at = points.partition_point(|point| point.costs.agents < count);
                let point = self.point(m, &walks, count)?;
                points.insert(at, point);
            }
        }
        let together = confirmed(&mut points, &all, alone, |point| {
            let rule = self.judge(m, &walks, &point.costs, point.own)?;
            self.set_rule(point.costs.agents, rule)?;
            Ok(rule)
        })?;
        let measured = measured(&points);
        self.tuned.together = Some(together);
        self.say("requests at once | all together | each | memory");
        for (count, total) in measured {
            self.say(&format!(
                "{count:>16} | {total:>5.0} tokens/s | {:>4.0} | {:>5.1} GB{}",
                total / count as f64,
                (at_once.memory)(count) as f64 / 1e9,
                if count == together { " <- stored" } else { "" }
            ));
        }
        self.say(&format!(
            "{together} requests at once: the smallest number within 2 % of the highest total; --together at the start of the server sets another one"
        ));
        Ok(())
    }
}

pub fn run_together(m: &mut dyn Model, job: &Job, agents: &[usize]) -> Res<Tuned> {
    let alone = read_file(&job.path, &job.origin)?.filter(|tuned| tuned.is_done);
    let texts = texts(job.encode, job.context)?;
    let mut steps = Steps {
        long: Vec::new(),
        shipped: Vec::new(),
        texts,
        tuned: alone.ok_or("tune the model for one agent first, without --agents")?,
        job,
        start: Instant::now(),
    };
    apply(m, Some(&steps.tuned))?;
    let walks = if agents
        .iter()
        .any(|&n| n > 1 && m.shipped_together(n) != Writing::PLAIN)
    {
        steps.behind(&steps.walk(m)?, 0, m.shipped_together(2).copying.most)
    } else {
        Vec::new()
    };
    for &count in agents.iter().filter(|&&count| count > 1) {
        let shipped = m.shipped_together(count);
        let rule = match shipped == Writing::PLAIN {
            true => shipped,
            false => {
                let (costs, own) = steps.choose(m, &walks, count)?;
                steps.judge(m, &walks, &costs, own)?
            }
        };
        steps.set_rule(count, rule)?;
    }
    steps.say(&format!("stored in {}", job.path.display()));
    Ok(steps.tuned)
}

pub fn together(m: &dyn Model, usual: &Usual, tuned: Option<&Tuned>, agents: usize) -> Usual {
    Usual {
        knobs: usual.knobs.clone(),
        ..usual_of(m.shipped_together(agents), tuned, agents)
    }
}

fn usual_of(shipped: Writing, tuned: Option<&Tuned>, agents: usize) -> Usual {
    let known = tuned.map_or(&[][..], |tuned| &tuned.crowds);
    let below = known.iter().rev().find(|(count, _)| *count <= agents);
    let own = below.or(known.first()).map(|(_, rule)| *rule);
    let mut now = own.filter(|_| shipped != Writing::PLAIN).unwrap_or(shipped);
    now.guessing.most = now.guessing.most.min(shipped.guessing.most);
    if shipped.copying.is_off() {
        now.copying = shipped.copying;
    }
    Usual {
        now,
        ..Usual::untuned(shipped)
    }
}

#[cfg(test)]
mod tests {
    use super::super::file::Origin;
    use super::super::walk::Place;
    use super::*;
    use crate::rounds::Guessing;

    #[test]
    fn numbers_are_measured_from_coarse_to_the_most_that_fits() {
        assert_eq!(first_numbers(2), [2]);
        assert_eq!(first_numbers(16), [2, 4, 8, 16]);
        assert_eq!(first_numbers(35), [2, 4, 8, 16, 32, 35]);
        assert_eq!(first_numbers(64), [2, 4, 8, 16, 32, 64]);
    }

    #[test]
    fn the_smallest_number_near_the_highest_total_is_enough() {
        assert_eq!(enough(&[(1, 100.0), (2, 180.0), (3, 260.0)]), 3);
        assert_eq!(enough(&[(1, 100.0), (2, 250.0), (3, 254.0)]), 2);
        assert_eq!(enough(&[(1, 100.0), (2, 90.0), (3, 80.0)]), 1);
        assert_eq!(enough(&[(1, 0.0)]), 1);
    }

    #[test]
    fn a_slower_final_rule_changes_the_stored_concurrency() {
        let point = |agents, total| Point {
            costs: Shared {
                agents,
                most: 1,
                plain: 100.0,
                rows: Vec::new(),
                accepted: 0.0,
                step: [0.0; 2],
            },
            rule: Writing {
                guessing: crate::rounds::Guessing {
                    most: 1,
                    keep: 0.0,
                    go_on: 1.0,
                },
                ..Writing::PLAIN
            },
            own: Writing::PLAIN,
            total,
        };
        let mut points = [point(2, 80.0), point(4, 70.0)];
        let mut tested = Vec::new();
        let n = confirmed(&mut points, &[], 30.0, |p| {
            tested.push(p.costs.agents);
            Ok(p.own)
        })
        .unwrap();
        assert_eq!(tested, [2, 4]);
        assert_eq!(n, 4);
        assert_eq!([points[0].total, points[1].total], [20.0, 40.0]);
    }

    #[test]
    fn every_whole_number_between_the_measured_ones_has_a_total() {
        let walk = Walk {
            kind: "text".into(),
            places: vec![Place::default(); 50],
        };
        let walks = [&walk; 8];
        let time = |agents: usize| 30.0 + agents as f64 + 0.05 * agents.pow(2) as f64;
        let point = |agents: usize| {
            let costs = Shared {
                agents,
                most: 0,
                plain: time(agents),
                rows: vec![(agents as f64, time(agents))],
                accepted: 0.0,
                step: [0.0; 2],
            };
            let rule = Writing::PLAIN;
            let total = costs.total(&walks, &rule);
            Point {
                costs,
                own: rule,
                rule,
                total,
            }
        };
        let points = [2, 4, 8, 16, 35].map(point);
        let totals = calculated(&points, &walks, &|_| 0);
        let counts: Vec<usize> = totals.iter().map(|total| total.0).collect();
        assert_eq!(counts, (2..=35).collect::<Vec<_>>());
        for (count, total) in &totals[..15] {
            let known = 1e3 * *count as f64 / time(*count);
            assert!(
                (total / known - 1.0).abs() < 0.05,
                "{count} {total} {known}"
            );
        }
        let measured = points.iter().map(|p| (p.costs.agents, p.total));
        assert_eq!(middle(&measured.collect::<Vec<_>>()), Some(25));
    }

    #[test]
    fn the_wider_gap_beside_the_best_number_is_looked_into() {
        let totals =
            |best: usize| [1usize, 2, 4, 8, 16, 28].map(|n| (n, -(n.abs_diff(best) as f64)));
        assert_eq!(
            [28, 16, 8, 2].map(|best| middle(&totals(best))),
            [Some(22), Some(22), Some(12), Some(3)]
        );
        assert_eq!(middle(&totals(1)), None);
        assert_eq!(middle(&[(1, 1.0), (2, 2.0), (3, 3.0)]), None);
        assert_eq!(middle(&[(1, 1.0), (16, 2.0), (18, 3.0)]), None);
    }

    #[test]
    fn the_nearest_smaller_number_of_agents_gives_the_rule() {
        let rule = |keep| Writing {
            guessing: Guessing {
                most: 2,
                keep,
                go_on: 0.5,
            },
            ..Writing::PLAIN
        };
        let named = || String::from("same");
        let mut tuned = Tuned::new(&Origin {
            gpu: named(),
            driver: named(),
            engine: named(),
            model: named(),
        });
        let shipped = rule(0.9);
        let keep = |tuned: Option<&Tuned>, agents| {
            let own = usual_of(shipped, tuned, agents);
            assert_eq!(own.shipped, shipped);
            own.now.guessing.keep
        };
        assert_eq!((keep(None, 4), keep(Some(&tuned), 4)), (0.9, 0.9));
        tuned.crowds = vec![(4, rule(0.4)), (16, rule(0.6))];
        let found = [1, 4, 15, 16, 40].map(|agents| keep(Some(&tuned), agents));
        assert_eq!(found, [0.4, 0.4, 0.4, 0.6, 0.6]);
        let off = usual_of(Writing::PLAIN, Some(&tuned), 4);
        assert_eq!(off.now, Writing::PLAIN);
    }
}
