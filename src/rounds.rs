use crate::models::Model;
use crate::repeats::Repeats;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Guessing {
    pub most: usize,
    pub keep: f32,
    pub go_on: f32,
}

impl Guessing {
    pub const OFF: Self = Self {
        most: 0,
        keep: 1.0,
        go_on: 1.0,
    };

    fn guesses(
        &self,
        m: &mut dyn Model,
        (token, pos): (u32, usize),
        most: usize,
        copied: &[u32],
    ) -> Res<Vec<u32>> {
        let (most, mut found) = (self.most.min(most), Vec::new());
        if most == 0 {
            return Ok(found);
        }
        let Some((mut next, mut sure)) = m.guess(token, pos)? else {
            return Ok(found);
        };
        if copied.first() == Some(&next) {
            return Ok(copied.to_vec());
        }
        while sure >= self.keep {
            found.push(next);
            if sure < self.go_on || found.len() == most {
                break;
            }
            let (after, chance) = m.guess_on(next)?;
            (next, sure) = (after, sure * chance);
        }
        Ok(found)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Copying {
    pub alone: usize,
    pub agreed: usize,
    pub most: usize,
    pub sure: f32,
}

impl Copying {
    pub const OFF: Self = Self {
        alone: 0,
        agreed: 0,
        most: 0,
        sure: 0.0,
    };

    pub fn is_off(&self) -> bool {
        self.most == 0 || self.alone.max(self.agreed) == 0
    }

    pub fn is_alone(&self, long: usize) -> bool {
        self.alone > 0 && long >= self.alone
    }

    pub fn is_agreed(&self, long: usize) -> bool {
        self.agreed > 0 && long >= self.agreed
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Writing {
    pub guessing: Guessing,
    pub copying: Copying,
}

impl Writing {
    pub const PLAIN: Self = Self {
        guessing: Guessing::OFF,
        copying: Copying::OFF,
    };
}

pub const ROWS_TOGETHER: usize = 64;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Offer {
    pub words: Vec<u32>,
    pub is_alone: bool,
    pub sure: f32,
}

impl Offer {
    pub fn chances(&self, most: usize) -> Vec<f32> {
        chances(self.sure, self.words.len().min(most))
    }
}

pub fn chances(sure: f32, count: usize) -> Vec<f32> {
    let next = |chance: &f32| Some(chance * sure);
    std::iter::successors(Some(sure), next)
        .take(count)
        .collect()
}

pub fn share_out(room: usize, chances: &[Vec<f32>]) -> Vec<usize> {
    let own = |(text, own): (usize, &Vec<f32>)| {
        let own = own.iter().enumerate();
        own.map(|(place, &chance)| (chance, place, text))
            .collect::<Vec<_>>()
    };
    let mut all: Vec<_> = chances.iter().enumerate().flat_map(own).collect();
    all.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
    let own = room / chances.len().max(1);
    let mut counts: Vec<usize> = chances.iter().map(|all| all.len().min(own)).collect();
    let left = room - counts.iter().sum::<usize>();
    let others = all.iter().filter(|&&(_, place, _)| place >= own);
    let taken = others.take(left);
    taken.for_each(|&(_, _, text)| counts[text] += 1);
    counts
}

pub fn read_while(
    m: &mut dyn Model,
    ids: &[u32],
    is_wanted: &mut dyn FnMut() -> bool,
) -> Res<Option<u32>> {
    let chunk = m.chunk();
    for (i, part) in ids.chunks(chunk).enumerate() {
        m.forward(part, i * chunk)?;
        if !is_wanted() {
            return Ok(None);
        }
    }
    m.greedy_after((ids.len() - 1) % chunk + 1).map(Some)
}

pub fn read(m: &mut dyn Model, ids: &[u32]) -> Res<u32> {
    let first = read_while(m, ids, &mut || true)?;
    first.ok_or("the prompt was not read to its end".into())
}

pub struct Writer {
    words: Repeats,
    rule: Writing,
}

impl Writer {
    pub fn new(prompt: &[u32], first: u32, rule: Writing) -> Self {
        let mut words = Repeats::default();
        words.set(0, prompt);
        words.set(prompt.len(), &[first]);
        Self { words, rule }
    }

    pub fn last(&self) -> u32 {
        self.words.words().last().copied().unwrap_or(0)
    }

    pub fn took(&mut self, new: &[u32]) {
        self.words.set(self.words.words().len(), new);
    }

    pub fn offer(&self, copying: &Copying) -> Offer {
        let (long, words) = self.copy(copying, copying.most);
        let is_alone = copying.is_alone(long);
        match is_alone || copying.is_agreed(long) {
            true => Offer {
                words,
                is_alone,
                sure: copying.sure,
            },
            false => Offer::default(),
        }
    }

    fn copy(&self, copying: &Copying, most: usize) -> (usize, Vec<u32>) {
        let found = (!copying.is_off()).then(|| self.words.longest());
        found.flatten().map_or((0, Vec::new()), |repeat| {
            let most = most.min(copying.most);
            (repeat.long, self.words.after(&repeat, most))
        })
    }

    pub fn round(&mut self, m: &mut dyn Model) -> Res<Vec<u32>> {
        let (&token, before) = self.words.words().split_last().ok_or("nothing to go on")?;
        let (pos, most) = (before.len(), m.most_guesses(before.len()));
        let (long, copied) = self.copy(&self.rule.copying, most);
        let Writing { guessing, copying } = self.rule;
        let guesses = if copying.is_alone(long) {
            copied
        } else if copying.is_agreed(long) {
            guessing.guesses(m, (token, pos), most, &copied)?
        } else {
            guessing.guesses(m, (token, pos), most, &[])?
        };
        let window: Vec<u32> = [token].into_iter().chain(guesses).collect();
        let found = m.check(&window, pos)?;
        self.words.set(pos + 1, &found);
        Ok(found)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::device::Device;
    use crate::models::{Beat, Knob};
    use crate::sums;
    use std::time::{Duration, Instant};

    #[derive(Default)]
    pub struct Loop {
        pub words: Vec<u32>,
        pub ahead: Vec<u32>,
        pub from: usize,
        pub rounds: usize,
        pub drafter: bool,
        pub copies: bool,
        pub chunk: usize,
        pub texts: Vec<Vec<u32>>,
        pub times: [u64; 2],
        pub rows: usize,
    }

    pub fn after(words: &[u32]) -> u32 {
        let n = words.len();
        match n % 50 {
            0 => 1000 + n as u32,
            _ => words[n - 23],
        }
    }

    pub fn prompt() -> Vec<u32> {
        (0..60).map(|n| n * n % 31).collect()
    }

    impl Loop {
        pub fn new(drafter: bool) -> Self {
            Self {
                drafter,
                copies: true,
                chunk: 64,
                ..Self::default()
            }
        }

        fn spend(&self, start: Instant, rows: usize) {
            let [fixed, row] = self.times;
            let time = Duration::from_micros(fixed + row * rows as u64);
            while start.elapsed() < time {}
        }

        fn next(&self) -> (u32, f32) {
            match self.ahead.len() % 7 {
                0 => (7, 0.25),
                _ => (after(&self.ahead), 0.75),
            }
        }
    }

    impl Model for Loop {
        fn device(&mut self) -> &mut Device {
            unreachable!()
        }

        fn chunk(&self) -> usize {
            self.chunk
        }

        fn knobs(&self) -> Vec<Knob> {
            vec![Knob {
                name: "chunk",
                read: Some(600),
                values: vec![16, 32, 64],
                now: self.chunk,
            }]
        }

        fn turn(&mut self, _: &str, value: usize) -> Res<()> {
            self.chunk = value;
            Ok(())
        }

        fn forward(&mut self, tokens: &[u32], pos: usize) -> Res<()> {
            assert!(pos <= self.words.len());
            self.words.truncate(pos);
            self.words.extend(tokens);
            self.from = pos;
            self.rounds += 1;
            self.spend(Instant::now(), tokens.len());
            Ok(())
        }

        fn greedy_after(&mut self, count: usize) -> Res<u32> {
            Ok(after(&self.words[..self.from + count]))
        }

        fn sum_of_scores(&mut self) -> Res<u64> {
            Ok(sums::START)
        }

        fn most_guesses(&self, _: usize) -> usize {
            7
        }

        fn copying(&self) -> Copying {
            match self.copies {
                true => Copying {
                    alone: 16,
                    agreed: 0,
                    most: 7,
                    sure: 0.97,
                },
                false => Copying::OFF,
            }
        }

        fn guessing(&self) -> Guessing {
            let most = 7 * self.drafter as usize;
            Guessing {
                most,
                ..Guessing::OFF
            }
        }

        fn set_drafts(&mut self, _: usize) -> Res<()> {
            Ok(())
        }

        fn slots(&self) -> usize {
            self.texts.len().max(1)
        }

        fn shipped_together(&self, agents: usize) -> Writing {
            let mut shipped = self.shipped();
            shipped.guessing.most = 2.min(ROWS_TOGETHER / agents - 1);
            shipped
        }

        fn start(&mut self, prompts: &[Vec<u32>]) -> Res<Vec<u32>> {
            let first = prompts.iter().map(|prompt| after(prompt));
            let first: Vec<u32> = first.collect();
            for ((text, prompt), first) in self.texts.iter_mut().zip(prompts).zip(&first) {
                *text = [&prompt[..], &[*first]].concat();
            }
            Ok(first)
        }

        fn beat(&mut self, slots: &[usize], offers: &[Offer]) -> Res<Vec<Res<Vec<u32>>>> {
            let start = Instant::now();
            self.rows = slots.len();
            let mut news = Vec::new();
            for (&slot, offer) in slots.iter().zip(offers) {
                let text = &mut self.texts[slot];
                let before = text.len();
                self.rows += offer.words.len();
                text.push(after(text));
                for &word in &offer.words {
                    if text.last() != Some(&word) {
                        break;
                    }
                    text.push(after(text));
                }
                news.push(Ok(text[before..].to_vec()));
            }
            self.spend(start, self.rows);
            Ok(news)
        }

        fn last_beat(&mut self) -> Beat {
            Beat {
                rows: self.rows,
                ..Beat::default()
            }
        }

        fn guess(&mut self, token: u32, pos: usize) -> Res<Option<(u32, f32)>> {
            self.ahead = [&self.words[..pos], &[token]].concat();
            Ok(self.drafter.then(|| self.next()))
        }

        fn guess_on(&mut self, token: u32) -> Res<(u32, f32)> {
            self.ahead.push(token);
            Ok(self.next())
        }
    }

    fn write(rule: Writing, drafter: bool) -> (Vec<u32>, usize) {
        let (prompt, mut m) = (prompt(), Loop::new(drafter));
        let first = read(&mut m, &prompt).unwrap();
        let before = m.rounds;
        let (mut writer, mut out) = (Writer::new(&prompt, first, rule), vec![first]);
        while out.len() < 400 {
            out.extend(writer.round(&mut m).unwrap());
        }
        out.truncate(400);
        (out, m.rounds - before)
    }

    fn rule(most: usize, alone: usize, agreed: usize, copied: usize) -> Writing {
        Writing {
            guessing: Guessing {
                most,
                keep: 0.3,
                go_on: 0.5,
            },
            copying: Copying {
                alone,
                agreed,
                most: copied,
                sure: 0.97,
            },
        }
    }

    #[test]
    fn copying_writes_the_same_words_in_fewer_rounds() {
        let (plain, rounds) = write(Writing::PLAIN, false);
        assert_eq!(rounds, 399);
        let (copied, fewer) = write(rule(0, 4, 0, 7), false);
        assert_eq!(copied, plain);
        assert!(fewer < 150);
        let (few, more) = write(rule(0, 4, 0, 2), false);
        assert_eq!(few, plain);
        assert!(more > fewer);
        let (both, least) = write(rule(1, 16, 4, 7), true);
        assert_eq!(both, plain);
        assert!(least < fewer);
    }

    #[test]
    fn guessing_stops_below_its_limits() {
        let (plain, _) = write(Writing::PLAIN, false);
        let with = |most, keep, go_on| {
            let guessing = Guessing { most, keep, go_on };
            let (out, rounds) = write(
                Writing {
                    guessing,
                    ..Writing::PLAIN
                },
                true,
            );
            assert_eq!(out, plain);
            rounds
        };
        let one = with(1, 0.3, 0.5);
        assert!((210..230).contains(&one), "{one}");
        assert_eq!(with(7, 0.3, 0.8), one);
        assert!(with(7, 0.3, 0.5) < one);
        assert!(with(7, 0.0, 0.0) < with(7, 0.3, 0.5));
        assert_eq!(with(7, 0.9, 0.0), 399);
    }

    #[test]
    fn a_text_offers_only_repeats_that_are_long_enough() {
        let words = [1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5];
        let writer = Writer::new(&words, 6, Writing::PLAIN);
        let offer = |alone, agreed, most| writer.offer(&rule(0, alone, agreed, most).copying);
        let found = offer(6, 4, 2);
        assert_eq!((found.words, found.is_alone), (vec![7, 8], true));
        let found = offer(7, 6, 7);
        let words = vec![7, 8, 9, 1, 2, 3, 4];
        assert_eq!((found.words, found.is_alone), (words, false));
        assert_eq!(offer(7, 7, 7), Offer::default());
        assert_eq!(offer(0, 0, 7), Offer::default());
        assert_eq!(writer.offer(&Copying::OFF), Offer::default());
    }

    #[test]
    fn rows_go_to_the_words_most_likely_right() {
        let copy = |count, sure| Offer {
            words: vec![1; count],
            is_alone: true,
            sure,
        };
        let long = copy(7, 0.9).chances(7);
        assert_eq!((long.len(), copy(7, 0.9).chances(3).len()), (7, 3));
        assert!((long[6] - 0.9f32.powi(7)).abs() < 1e-6);
        let chances = [long.clone(), vec![0.95, 0.5, 0.4], Vec::new(), long];
        assert_eq!(share_out(64, &chances), [7, 3, 0, 7]);
        assert_eq!(share_out(3, &chances), [1, 1, 0, 1]);
        assert_eq!(share_out(2, &chances), [1, 1, 0, 0]);
        assert_eq!(share_out(12, &chances), [5, 3, 0, 4]);
        assert_eq!(share_out(9, &chances), [4, 2, 0, 3]);
        assert_eq!(share_out(0, &chances), [0; 4]);
        assert!(share_out(9, &[]).is_empty());
    }

    #[test]
    fn a_copy_never_takes_the_rows_of_a_guess() {
        let copies = vec![0.9; 7];
        for texts in 2..=ROWS_TOGETHER {
            let room = ROWS_TOGETHER - texts;
            let own = ROWS_TOGETHER / texts - 1;
            let mut chances = vec![copies.clone(); texts];
            chances[0] = vec![0.5; own.min(3)];
            let counts = share_out(room, &chances);
            assert_eq!(counts[0], own.min(3), "{texts}");
            assert!(counts.iter().sum::<usize>() <= room);
        }
    }
}
