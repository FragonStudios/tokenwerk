use crate::models::Model;
use crate::repeats::Repeats;
use crate::rounds::{Writing, read};
use crate::setting::Reading;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

pub const SENT: f32 = 0.3;
const COPIED: usize = 16;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Place {
    pub long: usize,
    pub copied: usize,
    pub agrees: bool,
    pub right: usize,
    pub sure: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Walk {
    pub kind: String,
    pub places: Vec<Place>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Spot {
    guess: Option<u32>,
    right: usize,
    sure: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    pub kind: String,
    pub words: Vec<u32>,
    pub spots: Vec<Spot>,
}

struct Seen {
    copied: Vec<u32>,
    guesses: Vec<(u32, f32)>,
}

impl Seen {
    fn sent(&self) -> Vec<u32> {
        if !self.copied.is_empty() {
            return self.copied.clone();
        }
        let sure = self.guesses.iter().take_while(|(_, sure)| *sure >= SENT);
        sure.map(|&(word, _)| word).collect()
    }

    fn judged(self, truth: &[u32]) -> Spot {
        let guesses = self.guesses.iter().map(|&(word, _)| word);
        Spot {
            guess: guesses.clone().next(),
            right: equal(guesses, truth),
            sure: self.guesses.iter().map(|&(_, sure)| sure).collect(),
        }
    }
}

fn equal(words: impl Iterator<Item = u32>, truth: &[u32]) -> usize {
    let pairs = words.zip(truth);
    pairs.take_while(|(word, own)| word == *own).count()
}

fn look(
    m: &mut dyn Model,
    words: &Repeats,
    has_drafter: bool,
    most: usize,
    lowest: f32,
) -> Res<Seen> {
    let (&token, before) = words.words().split_last().ok_or("nothing to look at")?;
    let repeat = if most > 1 && !m.copying().is_off() {
        words.longest().filter(|repeat| repeat.long >= COPIED)
    } else {
        None
    };
    let mut guesses = Vec::new();
    let first = if has_drafter {
        m.guess(token, before.len())?
    } else {
        None
    };
    if let Some((mut word, mut sure)) = first {
        guesses.push((word, sure));
        while sure >= lowest && guesses.len() < most {
            let (after, chance) = m.guess_on(word)?;
            (word, sure) = (after, sure * chance);
            guesses.push((word, sure));
        }
    }
    Ok(Seen {
        copied: repeat.map_or(Vec::new(), |r| words.after(&r, most)),
        guesses,
    })
}

impl Place {
    pub fn is_copied(&self, rule: &Writing) -> bool {
        let Writing { guessing, copying } = rule;
        let is_agreed = guessing.most > 0 && self.agrees && copying.is_agreed(self.long);
        !copying.is_off() && (copying.is_alone(self.long) || is_agreed)
    }
}

pub fn sure_of(walks: &[&Walk], rule: &Writing) -> f32 {
    let places = walks.iter().flat_map(|walk| &walk.places);
    let copied = places.filter(|place| place.is_copied(rule));
    let (mut right, mut all) = (1, 2);
    for place in copied {
        let own = place.copied.min(rule.copying.most);
        right += own;
        all += own + usize::from(own < rule.copying.most);
    }
    (1e3 * right as f32 / all as f32).round() / 1e3
}

impl Track {
    pub fn walk(
        m: &mut dyn Model,
        (kind, prompt): (&str, &[u32]),
        places: usize,
        end: u32,
        lowest: f32,
    ) -> Res<Self> {
        let most = m.most_guesses(prompt.len());
        let has_drafter = most > 0 && m.guessing().most > 0;
        m.tune(if has_drafter { most } else { 0 }, Reading::Usual)?;
        let mut words = Repeats::default();
        words.set(0, prompt);
        words.set(prompt.len(), &[read(m, prompt)?]);
        let mut seen = vec![look(m, &words, has_drafter, most, lowest)?];
        while seen.len() < places + most.max(1) {
            let pos = words.words().len() - 1;
            let sent = if most > 1 {
                seen.last().map_or(Vec::new(), Seen::sent)
            } else {
                Vec::new()
            };
            let window = [&words.words()[pos..], &sent].concat();
            for word in m.check(&window, pos)? {
                words.set(words.words().len(), &[word]);
                seen.push(look(m, &words, has_drafter, most, lowest)?);
            }
        }
        let own = &words.words()[prompt.len()..];
        let ended = own.iter().take(places).position(|&word| word == end);
        let judged = seen.into_iter().take(ended.unwrap_or(places)).enumerate();
        Ok(Self {
            kind: kind.into(),
            spots: judged.map(|(i, s)| s.judged(&own[i + 1..])).collect(),
            words: own.to_vec(),
        })
    }

    pub fn behind(&self, before: &[u32], prompt: &[u32], most: usize) -> Walk {
        let mut seen = Repeats::default();
        seen.set(0, before);
        seen.set(before.len(), prompt);
        let mut place = |(i, spot): (usize, &Spot)| {
            seen.set(seen.words().len(), &self.words[i..=i]);
            let repeat = seen.longest();
            let copied = repeat.as_ref().map_or(Vec::new(), |r| seen.after(r, most));
            Place {
                long: repeat.map_or(0, |r| r.long),
                agrees: spot.guess.is_some() && copied.first().copied() == spot.guess,
                copied: equal(copied.into_iter(), &self.words[i + 1..]),
                right: spot.right,
                sure: spot.sure.clone(),
            }
        };
        let spots = self.spots.iter().enumerate();
        Walk {
            kind: self.kind.clone(),
            places: spots.map(&mut place).collect(),
        }
    }

    pub fn write(&self) -> String {
        let words: String = self.words.iter().map(|word| format!(" {word}")).collect();
        let spot = |s: &Spot| {
            let sure: String = s.sure.iter().map(|s| format!(" {s:.4}")).collect();
            let guess = s.guess.map_or("-".into(), |guess| guess.to_string());
            format!("{guess} {}{sure}\n", s.right)
        };
        let spots: String = self.spots.iter().map(spot).collect();
        format!(
            "text {} {}\nwords{words}\n{spots}",
            self.spots.len(),
            self.kind
        )
    }

    fn take<'a>(lines: &mut impl Iterator<Item = &'a str>) -> Option<Self> {
        let (count, kind) = lines.next()?.strip_prefix("text ")?.split_once(' ')?;
        let words = lines.next()?.strip_prefix("words ")?.split(' ');
        let words: Vec<u32> = words.map(|v| v.parse().ok()).collect::<Option<_>>()?;
        let count: usize = count.parse().ok()?;
        let spots: Option<Vec<Spot>> = lines.take(count).map(Spot::parse).collect();
        let spots = spots.filter(|all| all.len() == count && count < words.len())?;
        Some(Self {
            kind: kind.into(),
            words,
            spots,
        })
    }

    pub fn parse(all: &str) -> Vec<Self> {
        let mut lines = all.lines();
        std::iter::from_fn(|| Self::take(&mut lines)).collect()
    }
}

impl Spot {
    fn parse(line: &str) -> Option<Self> {
        let mut words = line.split(' ');
        let guess = match words.next()? {
            "-" => None,
            guess => Some(guess.parse().ok()?),
        };
        let right = words.next()?.parse().ok()?;
        let sure: Option<Vec<f32>> = words.map(|v| v.parse().ok()).collect();
        let sure = sure.filter(|all| all.iter().all(|v| (0.0..=1.0).contains(v)))?;
        Some(Self { guess, right, sure })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rounds::tests::{Loop, after, prompt};

    fn walk(m: &mut Loop, places: usize, end: u32) -> Track {
        Track::walk(m, ("kind", &prompt()), places, end, 0.05).unwrap()
    }

    #[test]
    fn a_walk_sees_every_place_once() {
        let (mut m, prompt) = (Loop::new(true), prompt());
        let track = walk(&mut m, 90, u32::MAX);
        let places = track.behind(&[], &prompt, 7).places;
        assert_eq!(places.len(), 90);
        assert!(m.rounds < 60);
        let mut words = prompt.clone();
        words.push(after(&words));
        for (n, place) in places.iter().enumerate() {
            let mut own = words.clone();
            let mut right = 0;
            for _ in 0..7 {
                if own.len() % 7 == 0 && after(&own) != 7 {
                    break;
                }
                own.push(after(&own));
                right += 1;
            }
            let right = right.min(place.sure.len());
            assert_eq!(place.right, right, "place {n}");
            let sure = if words.len() % 7 == 0 { 0.25 } else { 0.75 };
            assert_eq!(place.sure[0], sure);
            words.push(after(&words));
        }
        assert!(places.iter().any(|p| p.long > 16 && p.copied == 7));
        assert!(places.iter().any(|p| p.long == 0 && p.copied == 0));
    }

    #[test]
    fn a_walk_ends_with_the_text() {
        let prompt = prompt();
        let track = walk(&mut Loop::new(true), 90, after(&prompt));
        assert!(track.spots.is_empty());
        let track = walk(&mut Loop::new(false), 60, 1100);
        let places = track.behind(&[], &prompt, 7).places;
        assert_eq!(places.len(), 40);
        assert!(places.iter().all(|p| p.sure.is_empty() && !p.agrees));
    }

    #[test]
    fn repeats_in_the_words_before_count() {
        let spot = Spot {
            guess: Some(6),
            right: 0,
            sure: vec![0.5],
        };
        let track = Track {
            kind: "kind".into(),
            words: vec![5, 9, 9],
            spots: vec![spot],
        };
        let place = |before: &[u32]| track.behind(before, &[1, 2, 3, 4], 2).places[0].clone();
        assert_eq!((place(&[]).long, place(&[]).agrees), (0, false));
        let far = place(&[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!((far.long, far.copied, far.agrees), (5, 0, true));
        assert_eq!(place(&[2, 3, 4, 5, 9, 9]).copied, 2);
    }

    #[test]
    fn walks_come_back_and_a_torn_end_is_left_out() {
        let spot = |guess, sure: &[f32]| Spot {
            guess,
            right: 1,
            sure: sure.to_vec(),
        };
        let track = |kind: &str| Track {
            kind: kind.into(),
            words: vec![3, 4, 5],
            spots: vec![spot(Some(4), &[0.5, 0.25]), spot(None, &[])],
        };
        let all = [track("code"), track("two words")];
        let text: String = all.iter().map(Track::write).collect();
        assert_eq!(Track::parse(&text), all);
        assert_eq!(Track::parse(&text[..text.len() - 5]), all[..1]);
        assert_eq!(Track::parse(&text.replace("0.5000", "NaN")).len(), 0);
        assert!(Track::parse("text 99 code\n").is_empty());
        assert!(Track::parse("text 9 code\nwords 1 2\n- 0\n- 0\n").is_empty());
    }
}
