use super::costs::Costs;
use super::walk::{Place, Walk, sure_of};
use crate::rounds::{Copying, Guessing, Writing};
use crate::threads::in_parallel;

const FLAT: f64 = 0.002;
pub const WORTH: f64 = 0.005;
pub const PARTS: usize = 5;
const TURNS: usize = 3;
const REPEATED: [usize; 12] = [4, 5, 6, 8, 11, 16, 20, 24, 32, 48, 64, 0];
const LIMITS: usize = 19;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sum {
    pub words: f64,
    pub ms: f64,
}

impl Sum {
    pub fn speed(&self) -> f64 {
        1e3 * self.words / self.ms
    }
}

#[derive(Clone, Debug)]
pub struct Found<R> {
    pub rule: R,
    pub gain: f64,
    pub unseen: f64,
}

pub fn lowest_limit() -> f32 {
    limit(0)
}

fn limit(step: usize) -> f32 {
    (step + 1) as f32 * 0.05
}

pub fn guesses_of(most: usize) -> Vec<(Guessing, Vec<usize>)> {
    let mut rules = Vec::new();
    for most in 1..=most {
        for keep in 0..LIMITS {
            for go_on in keep..LIMITS {
                let rule = Guessing {
                    most,
                    keep: limit(keep),
                    go_on: limit(go_on),
                };
                rules.push((rule, vec![most, keep, go_on]));
            }
        }
    }
    rules
}

pub fn copies_of(offered: usize, guessing: Guessing) -> Vec<(Writing, Vec<usize>)> {
    let mut rules = Vec::new();
    for (i, &alone) in REPEATED.iter().enumerate() {
        for (j, &agreed) in REPEATED.iter().enumerate() {
            let is_same = j >= i && agreed > 0 || alone == 0 && agreed == 0;
            if is_same || guessing.most == 0 && agreed > 0 {
                continue;
            }
            for most in 1..=offered {
                let copying = Copying {
                    alone,
                    agreed,
                    most,
                    ..Copying::OFF
                };
                rules.push((Writing { guessing, copying }, vec![i, j, most]));
            }
        }
    }
    rules
}

pub fn parts_of(walks: &[Walk]) -> Vec<usize> {
    let before = |i: usize| walks[..i].iter().filter(move |w| w.kind == walks[i].kind);
    (0..walks.len())
        .map(|i| before(i).count() % PARTS)
        .collect()
}

pub fn middle<R: Copy>(rules: &[(R, Vec<usize>)], gains: &[f64]) -> Option<R> {
    let best = gains.iter().copied().fold(f64::MIN, f64::max);
    let flat = || (0..gains.len()).filter(|&i| gains[i] >= best - FLAT);
    let far = |i: usize| -> usize {
        let to = |j: usize| -> usize {
            let pairs = rules[i].1.iter().zip(&rules[j].1);
            pairs.map(|(a, b)| a.abs_diff(*b)).sum()
        };
        flat().map(to).sum()
    };
    flat().min_by_key(|&i| far(i)).map(|i| rules[i].0)
}

pub fn planned(place: &Place, rule: &Guessing) -> (usize, usize) {
    let (mut kept, mut tried) = (0, 0);
    for &sure in &place.sure {
        tried += 1;
        if sure < rule.keep {
            break;
        }
        kept += 1;
        if sure < rule.go_on || kept == rule.most {
            break;
        }
    }
    (kept, tried.max(1))
}

pub fn drive(walk: &Walk, rule: &Writing, costs: &Costs) -> Sum {
    let (places, most) = (&walk.places, costs.check.len() - 1);
    let copies = rule.copying.most.min(most);
    let is_guessing = rule.guessing.most > 0;
    let (mut sum, mut at, mut owed) = (Sum::default(), 0, 1);
    while let Some(place) = places.get(at) {
        let is_alone = copies > 0 && rule.copying.is_alone(place.long);
        let is_copied = copies > 0 && place.is_copied(rule);
        let (sent, right) = if is_copied {
            (copies, place.copied.min(copies))
        } else if is_guessing {
            let kept = planned(place, &rule.guessing).0.min(most);
            (kept, place.right.min(kept))
        } else {
            (0, 0)
        };
        if is_guessing && is_alone {
            sum.ms += costs.followed(owed);
        } else if is_guessing {
            let tried = if is_copied {
                1
            } else {
                planned(place, &rule.guessing).1
            };
            sum.ms += costs.asked(owed, tried);
        }
        sum.ms += costs.round(sent, right);
        let right = right.min(places.len() - at - 1);
        sum.words += (right + 1) as f64;
        at += right + 1;
        owed = right + 1;
    }
    sum
}

struct Bench<'a> {
    walks: &'a [Vec<Walk>],
    costs: &'a [Costs],
    kinds: Vec<usize>,
    parts: Vec<usize>,
    plain: Vec<Sum>,
}

struct Grid {
    rules: Vec<(Writing, Vec<usize>)>,
    sums: Vec<Vec<Sum>>,
}

impl<'a> Bench<'a> {
    fn new(walks: &'a [Vec<Walk>], costs: &'a [Costs]) -> Self {
        let mut names: Vec<&str> = Vec::new();
        let mut kinds = Vec::new();
        for walk in &walks[0] {
            let at = names.iter().position(|name| *name == walk.kind);
            kinds.push(at.unwrap_or(names.len()));
            if at.is_none() {
                names.push(&walk.kind);
            }
        }
        let mut bench = Self {
            walks,
            costs,
            kinds,
            parts: parts_of(&walks[0]),
            plain: Vec::new(),
        };
        bench.plain = bench.sums(&Writing::PLAIN);
        bench
    }

    fn sums(&self, rule: &Writing) -> Vec<Sum> {
        let at = |text: usize| {
            let lengths = self.walks.iter().zip(self.costs);
            lengths.map(move |(walks, costs)| drive(&walks[text], rule, costs))
        };
        (0..self.kinds.len()).flat_map(at).collect()
    }

    fn gain(&self, sums: &[Sum], is_used: &dyn Fn(usize) -> bool) -> f64 {
        let lengths = self.costs.len();
        let kinds = self.kinds.iter().max().map_or(0, |last| last + 1);
        let (mut total, mut count) = (0.0, 0);
        for kind in 0..kinds {
            for length in 0..lengths {
                let mut both = [Sum::default(); 2];
                for text in (0..self.kinds.len()).filter(|&t| self.kinds[t] == kind && is_used(t)) {
                    for (to, from) in both.iter_mut().zip([sums, &self.plain]) {
                        let own = from[text * lengths + length];
                        to.words += own.words;
                        to.ms += own.ms;
                    }
                }
                if both[1].ms > 0.0 {
                    total += (both[0].speed() / both[1].speed()).ln();
                    count += 1;
                }
            }
        }
        total / count.max(1) as f64
    }

    fn grid(&self, rules: Vec<(Writing, Vec<usize>)>) -> Grid {
        let sums = in_parallel(rules.len(), |range| {
            range.map(|i| self.sums(&rules[i].0)).collect::<Vec<_>>()
        });
        let sums = sums.into_iter().flatten().collect();
        Grid { rules, sums }
    }

    fn guessing(&self, offered: usize, copying: Copying) -> Grid {
        let with = |(guessing, at)| (Writing { guessing, copying }, at);
        self.grid(guesses_of(offered).into_iter().map(with).collect())
    }

    fn copying(&self, offered: usize, guessing: Guessing) -> Grid {
        let mut rules = copies_of(offered, guessing);
        let walks: Vec<&Walk> = self.walks[0].iter().collect();
        for (rule, _) in &mut rules {
            rule.copying.sure = sure_of(&walks, rule);
        }
        self.grid(rules)
    }

    fn middle(&self, grid: &Grid, is_used: &dyn Fn(usize) -> bool) -> Writing {
        let gains: Vec<f64> = grid.sums.iter().map(|s| self.gain(s, is_used)).collect();
        middle(&grid.rules, &gains).unwrap_or(Writing::PLAIN)
    }

    fn careful(&self, grid: &Grid, is_used: &dyn Fn(usize) -> bool) -> Writing {
        let gains: Vec<f64> = grid.sums.iter().map(|s| self.gain(s, is_used)).collect();
        let best = gains.iter().copied().fold(f64::MIN, f64::max);
        let flat = grid.rules.iter().zip(&gains);
        let flat = flat.filter(|(_, gain)| **gain >= best - FLAT);
        let longest = flat.map(|((_, at), _)| at[0]).max();
        let is_longest = |rule: &(Writing, Vec<usize>)| Some(rule.1[0]) == longest;
        let own = grid.rules.iter().cloned().zip(gains);
        let (rules, gains): (Vec<_>, Vec<_>) = own.filter(|(rule, _)| is_longest(rule)).unzip();
        middle(&rules, &gains).unwrap_or(Writing::PLAIN)
    }

    fn choose(
        &self,
        first: Option<&Grid>,
        copies: usize,
        is_used: &(dyn Fn(usize) -> bool + Sync),
    ) -> Writing {
        let mut rule = first.map_or(Writing::PLAIN, |grid| self.middle(grid, is_used));
        if copies == 0 {
            return rule;
        }
        for _ in 0..TURNS {
            let before = rule;
            rule = self.careful(&self.copying(copies, rule.guessing), is_used);
            if first.is_none() {
                break;
            }
            let guesses = first.map_or(0, |grid| grid.rules.last().map_or(0, |r| r.1[0]));
            rule = self.middle(&self.guessing(guesses, rule.copying), is_used);
            if rule == before {
                break;
            }
        }
        rule
    }
}

pub fn gain_of(walks: &[Vec<Walk>], costs: &[Costs], rule: &Writing) -> f64 {
    let bench = Bench::new(walks, costs);
    bench.gain(&bench.sums(rule), &|_| true)
}

pub fn best(walks: &[Vec<Walk>], costs: &[Costs], guesses: usize, copies: usize) -> Found<Writing> {
    let bench = Bench::new(walks, costs);
    let guessing = (guesses > 0).then(|| bench.guessing(guesses, Copying::OFF));
    let ways = [
        (None, 0),
        (None, copies),
        (guessing.as_ref(), 0),
        (guessing.as_ref(), copies),
    ];
    let mut found = Found {
        rule: Writing::PLAIN,
        gain: 0.0,
        unseen: 0.0,
    };
    for (first, copies) in ways {
        if first.is_none() && copies == 0 {
            continue;
        }
        let unseen = |part: usize| {
            let rule = bench.choose(first, copies, &|text| bench.parts[text] != part);
            bench.gain(&bench.sums(&rule), &|text| bench.parts[text] == part)
        };
        let unseen = (0..PARTS).map(unseen).sum::<f64>() / PARTS as f64;
        if unseen > found.unseen + WORTH {
            let rule = bench.choose(first, copies, &|_| true);
            let gain = bench.gain(&bench.sums(&rule), &|_| true);
            found = Found { rule, gain, unseen };
        }
    }
    found.gain = found.gain.exp();
    found.unseen = found.unseen.exp();
    found
}

#[cfg(test)]
mod tests {
    use super::super::costs::tests::known;
    use super::*;

    fn random(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 40) as f32 / (1u64 << 24) as f32
    }

    fn made(kind: &str, seed: u64, easy: f32, repeats: bool) -> Walk {
        let mut state = seed;
        let mut place = || {
            let (mut sure, mut right, mut is_right) = (1.0, 0, true);
            let mut all = Vec::new();
            for _ in 0..7 {
                let chance = (easy + 0.5 * random(&mut state)).min(1.0);
                sure *= chance;
                is_right &= random(&mut state) < chance;
                right += is_right as usize;
                all.push(sure);
            }
            let long = if repeats { 40 } else { 0 };
            Place {
                long,
                copied: long.min(7),
                agrees: repeats,
                right,
                sure: all,
            }
        };
        Walk {
            kind: kind.into(),
            places: (0..60).map(|_| place()).collect(),
        }
    }

    fn texts(repeats: bool) -> Vec<Vec<Walk>> {
        let easy = (0..10).map(|n| made("easy", 100 + n, 0.7, repeats));
        vec![
            easy.chain((0..10).map(|n| made("hard", 200 + n, 0.3, false)))
                .collect(),
        ]
    }

    #[test]
    fn a_text_is_driven_like_the_writer_drives_it() {
        let place = |long, copied, agrees, right, sure: &[f32]| Place {
            long,
            copied,
            agrees,
            right,
            sure: sure.to_vec(),
        };
        let places = vec![
            place(0, 0, false, 1, &[0.9, 0.6, 0.1]),
            place(0, 0, false, 0, &[0.1]),
            place(5, 2, true, 1, &[0.9, 0.8, 0.7]),
            place(0, 0, false, 0, &[0.9]),
            place(0, 0, false, 0, &[0.9]),
            place(20, 7, false, 0, &[0.2]),
            place(0, 0, false, 0, &[0.1]),
        ];
        let walk = Walk {
            kind: "text".into(),
            places,
        };
        let costs = known();
        let plain = drive(&walk, &Writing::PLAIN, &costs);
        assert_eq!((plain.words, plain.ms), (7.0, 140.0));
        let mut rule = Writing {
            guessing: Guessing {
                most: 3,
                keep: 0.2,
                go_on: 0.5,
            },
            copying: Copying::OFF,
        };
        let sum = drive(&walk, &rule, &costs);
        let rounds = [
            0.9 + 1.6 + 24.0,
            0.95 + 1.6 + 26.0,
            0.95 + 22.0,
            0.9 + 22.0,
            0.9 + 20.0,
        ];
        assert_eq!(sum.words, 7.0);
        assert!((sum.ms - rounds.iter().sum::<f64>()).abs() < 1e-9);
        rule.copying = Copying {
            alone: 16,
            agreed: 4,
            most: 4,
            sure: 0.97,
        };
        let sum = drive(&walk, &rule, &costs);
        let rounds = [0.9 + 1.6 + 24.0, 0.95 + 28.0, 0.5 + 0.1 + 28.0];
        assert_eq!(sum.words, 7.0);
        assert!((sum.ms - rounds.iter().sum::<f64>()).abs() < 1e-9);
    }

    #[test]
    fn guesses_are_only_made_where_they_pay() {
        let walks = texts(false);
        let found = best(&walks, &[known()], 7, 7);
        assert!(found.rule.guessing.most > 0 && found.rule.copying.is_off());
        assert!(found.unseen > 1.1 && found.gain > 1.1, "{found:?}");
        let mut dear = known();
        dear.ask = [300.0, 0.0];
        let found = best(&walks, &[dear], 7, 7);
        assert_eq!(found.rule, Writing::PLAIN);
        assert_eq!(best(&walks, &[known()], 0, 7).rule, Writing::PLAIN);
    }

    #[test]
    fn copying_comes_on_with_repeats_and_never_uninvited() {
        let walks = texts(true);
        let found = best(&walks, &[known()], 7, 7);
        assert_eq!(found.rule.copying.most, 7, "{found:?}");
        assert!(found.rule.copying.alone.max(found.rule.copying.agreed) <= 40);
        assert!(best(&walks, &[known()], 7, 0).rule.copying.is_off());
        let alone = best(&walks, &[known()], 0, 7).rule;
        assert_eq!((alone.guessing, alone.copying.agreed), (Guessing::OFF, 0));
        assert_eq!(alone.copying.alone, 32, "the longest of equally fast ones");
    }

    #[test]
    fn cheaper_rounds_never_guess_less() {
        let walks = texts(false);
        let most = |step: f64| {
            let mut costs = known();
            costs.check = (0..8).map(|n| 20.0 + step * n as f64).collect();
            let rule = best(&walks, &[costs], 7, 0).rule.guessing;
            (rule.most, rule.keep)
        };
        let (cheap, dear) = (most(0.2), most(6.0));
        assert!(cheap.0 >= dear.0 && cheap.1 <= dear.1, "{cheap:?} {dear:?}");
        assert!(cheap != dear);
    }
}
