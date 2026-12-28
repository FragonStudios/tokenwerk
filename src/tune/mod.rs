mod compare;
mod costs;
mod crowd;
mod file;
mod knobs;
mod search;
#[cfg(test)]
mod short;
mod together;
mod walk;

use self::compare::{Judged, speed_of};
use self::costs::Costs;
use self::file::read_file;
pub use self::file::{Origin, Stored, Tuned, folder, stored};
use self::search::drive;
pub use self::together::{AtOnce, run_together, together};
use self::walk::{Track, Walk};
use crate::models::Model;
use crate::rounds::{Writing, read};
use crate::setting::{Reading, Turned, Usual};
use crate::sums;
use std::path::PathBuf;
use std::time::Instant;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const TEXTS: &str = include_str!("texts.txt");
const LONG: [&str; 11] = [
    include_str!("search.rs"),
    include_str!("crowd.rs"),
    include_str!("file.rs"),
    include_str!("../models/decoder.rs"),
    include_str!("../outline.rs"),
    include_str!("../device.rs"),
    include_str!("../main.rs"),
    include_str!("../clusters.rs"),
    include_str!("../matrix.rs"),
    include_str!("../setting.rs"),
    include_str!("../rounds.rs"),
];
const LENGTHS: [usize; 3] = [128, 4096, 32768];
pub const ROOM: usize = 1024;
pub const CONTEXT: usize = LENGTHS[2] + ROOM;
const WARM: usize = 1024;
const TURNS: usize = 8;
const FAR: usize = 2048;
const PLACES: usize = 56;
pub const CONTEXT_TOGETHER: usize = 2048;

pub struct Job<'a> {
    pub path: PathBuf,
    pub origin: Origin,
    pub encode: &'a dyn Fn(&str) -> Res<Vec<u32>>,
    pub end: u32,
    pub context: usize,
    pub at_once: Option<AtOnce<'a>>,
}

struct Text {
    kind: String,
    ids: Vec<u32>,
    is_kept_back: bool,
}

fn split(all: &str) -> Vec<(&str, &str)> {
    let parts = all.split("=== ").filter(|part| !part.is_empty());
    let parts = parts.filter_map(|part| part.split_once('\n'));
    parts
        .map(|(kind, text)| (kind.trim(), text.trim_end()))
        .collect()
}

fn texts(encode: &dyn Fn(&str) -> Res<Vec<u32>>, context: usize) -> Res<Vec<Text>> {
    let all = split(TEXTS);
    let text = |(i, &(kind, text)): (usize, &(&str, &str))| {
        let mut ids = encode(text)?;
        ids.truncate(context.saturating_sub(ROOM));
        if ids.is_empty() {
            return Err("tuning needs a nonempty prompt and room for writing".into());
        }
        Ok(Text {
            kind: kind.into(),
            ids,
            is_kept_back: all[i + 1..].iter().all(|(other, _)| *other != kind),
        })
    };
    let mut texts: Vec<Text> = all.iter().enumerate().map(text).collect::<Res<_>>()?;
    texts.sort_by_key(|text| text.is_kept_back);
    Ok(texts)
}

fn long_text(encode: &dyn Fn(&str) -> Res<Vec<u32>>, tokens: usize) -> Res<Vec<u32>> {
    let all: Vec<Vec<u32>> = LONG.iter().map(|text| encode(text)).collect::<Res<_>>()?;
    Ok(all.into_iter().flatten().cycle().take(tokens).collect())
}

pub fn apply(m: &mut dyn Model, tuned: Option<&Tuned>) -> Res<Usual> {
    let shipped = m.shipped();
    let Some(tuned) = tuned else {
        return Ok(Usual::untuned(shipped));
    };
    let mut knobs = Vec::new();
    for knob in m.knobs() {
        let own = tuned.knobs.iter().find(|(name, _)| name == knob.name);
        if let Some(&(_, now)) = own.filter(|(_, value)| knob.values.contains(value)) {
            m.turn(knob.name, now)?;
            knobs.push(Turned {
                knob: knob.name,
                shipped: knob.now,
                now,
            });
        }
    }
    let mut now = tuned.writing.unwrap_or(shipped);
    if shipped.guessing.most == 0 {
        now.guessing = shipped.guessing;
    }
    if shipped.copying.is_off() {
        now.copying = shipped.copying;
    }
    now.guessing.most = now.guessing.most.min(m.most_guesses(0));
    Ok(Usual {
        shipped,
        now,
        knobs,
    })
}

struct Steps<'a> {
    job: &'a Job<'a>,
    tuned: Tuned,
    texts: Vec<Text>,
    long: Vec<u32>,
    shipped: Vec<(&'static str, usize)>,
    start: Instant,
}

impl Steps<'_> {
    fn say(&self, what: &str) {
        eprintln!("{:>6.1} s  {what}", self.start.elapsed().as_secs_f64());
    }

    fn save(&self) -> Res<()> {
        self.tuned.save(&self.job.path)
    }

    fn turn_knobs(&mut self, m: &mut dyn Model) -> Res<()> {
        let known = |tuned: &Tuned, name: &str| {
            let own = tuned.knobs.iter().find(|(own, _)| own == name);
            own.map(|(_, value)| *value)
        };
        for knob in m.knobs() {
            m.turn(
                knob.name,
                known(&self.tuned, knob.name).unwrap_or(knob.values[0]),
            )?;
        }
        let used: Vec<&Text> = self.texts.iter().filter(|t| !t.is_kept_back).collect();
        let far = &self.long[..FAR.min(self.job.context - ROOM)];
        let written = [used.first().zip(Some(&[][..])), used.last().zip(Some(far))];
        let written = written.into_iter().flatten();
        let written: Vec<_> = written
            .map(|(text, before)| {
                let room = self.job.context - ROOM - text.ids.len();
                [&before[..before.len().min(room)], &text.ids[..]].concat()
            })
            .collect();
        for knob in m.knobs() {
            if known(&self.tuned, knob.name).is_some() {
                continue;
            }
            let found = match knob.read {
                Some(tokens) => {
                    let tokens = tokens.min(self.job.context - ROOM);
                    knobs::tune_reading(m, &knob, &self.long[..tokens])?
                }
                None => knobs::tune_writing(m, &knob, (&self.long, LENGTHS[0]), &written)?,
            };
            let value = knob.values[found.at];
            m.turn(knob.name, value)?;
            let each = found.tried.iter();
            let each = each.map(|t| format!(" {} {:.2}", knob.values[t.at], t.ms));
            let each: String = each.collect();
            self.say(&format!("{} {value} | milliseconds with{each}", knob.name));
            self.tuned.knobs.push((knob.name.into(), value));
            self.save()?;
        }
        Ok(())
    }

    fn measure_costs(&mut self, m: &mut dyn Model, writing: bool) -> Res<()> {
        let mut lengths = LENGTHS.map(|n| n.min(self.job.context - ROOM)).to_vec();
        if !writing {
            lengths.truncate(1);
        }
        lengths.dedup();
        for before in lengths {
            if self.tuned.costs.iter().any(|c| c.before == before) {
                continue;
            }
            let costs = Costs::measure(m, &self.long, before, TURNS)?;
            self.say(&format!("behind {}", costs.write()));
            self.tuned.costs.push(costs);
            self.save()?;
        }
        Ok(())
    }

    fn walk(&self, m: &mut dyn Model) -> Res<Vec<Track>> {
        let path = self.job.path.with_extension("walk");
        let sum = self
            .texts
            .iter()
            .fold(sums::add(sums::START, TEXTS.as_bytes()), |sum, text| {
                sums::add(sum, &text.ids.len().to_le_bytes())
            });
        let Origin {
            driver,
            engine,
            model,
            ..
        } = &self.job.origin;
        let head = format!("tokenwerk walk 3 {model} {engine} {driver} {sum:016x} {PLACES}");
        let most = m.most_guesses(0);
        let known = std::fs::read(&path).unwrap_or_default();
        let known = String::from_utf8_lossy(&known);
        let known = known
            .strip_prefix(&head)
            .and_then(|l| l.trim_start().split_once('\n'));
        let known = known.filter(|(reach, _)| reach.parse().is_ok_and(|n: usize| n >= most));
        let mut walks = known.map_or(Vec::new(), |(_, all)| Track::parse(all));
        let is_known = walks.len() == self.texts.len();
        for text in &self.texts[walks.len().min(self.texts.len())..] {
            let lowest = search::lowest_limit();
            let own = (text.kind.as_str(), &text.ids[..]);
            walks.push(Track::walk(m, own, PLACES, self.job.end, lowest)?);
            let all: String = walks.iter().map(Track::write).collect();
            file::store(&path, &format!("{head} {most}\n{all}"))?;
        }
        let places: usize = walks.iter().map(|w| w.spots.len()).sum();
        let origin = if is_known {
            "known from before"
        } else {
            "walked"
        };
        self.say(&format!(
            "{places} places in {} texts {origin}",
            walks.len()
        ));
        Ok(walks)
    }

    fn behind(&self, tracks: &[Track], length: usize, most: usize) -> Vec<Walk> {
        let behind = |(own, track): (usize, &Track)| {
            let others = self.texts.iter().zip(tracks).enumerate();
            let others = others.filter(|(other, _)| *other != own);
            let others = others.flat_map(|(_, (text, track))| [&text.ids[..], &track.words]);
            let others = others.collect::<Vec<_>>().concat();
            let others = &others[others.len().saturating_sub(length)..];
            let far = self.long.len().min(length - others.len());
            track.behind(
                &[&self.long[..far], others].concat(),
                &self.texts[own].ids,
                most,
            )
        };
        tracks.iter().enumerate().map(behind).collect()
    }

    fn compare(&mut self, m: &mut dyn Model, found: Writing, tracks: &[Track]) -> Res<Writing> {
        let shipped = m.shipped();
        let rules = [shipped, found];
        let most = shipped.copying.most.max(found.copying.most);
        let costs = &self.tuned.costs;
        let walks = costs.iter().map(|c| self.behind(tracks, c.before, most));
        let walks: Vec<Vec<Walk>> = walks.collect();
        let alone = self.behind(tracks, 0, most);
        let kept_back = self.texts.iter().zip(&alone);
        let kept_back: Vec<&Walk> = kept_back
            .filter(|(text, _)| text.is_kept_back)
            .map(|(_, walk)| walk)
            .collect();
        let calculated = rules.map(|rule| {
            let sums = kept_back.iter().map(|walk| drive(walk, &rule, &costs[0]));
            speed_of(&sums.collect::<Vec<_>>())
        });
        let judged = Judged {
            gains: rules.map(|rule| search::gain_of(&walks, costs, &rule)),
            calculated,
            measured: self.measure_both(m, found, tracks)?,
        };
        self.say(&judged.write());
        if judged.is_kept() {
            return Ok(found);
        }
        for (name, value) in &mut self.tuned.knobs {
            if let Some((_, own)) = self.shipped.iter().find(|(own, _)| own == name) {
                *value = *own;
            }
        }
        Ok(shipped)
    }
}

fn writing_knobs(m: &dyn Model) -> Vec<(&'static str, usize)> {
    let own = m.knobs().into_iter().filter(|knob| knob.read.is_none());
    own.map(|knob| (knob.name, knob.now)).collect()
}

pub fn run(m: &mut dyn Model, job: &Job) -> Res<Tuned> {
    if job.context <= ROOM {
        return Err(format!("tuning needs more than {ROOM} tokens of context").into());
    }
    let begun = read_file(&job.path, &job.origin).ok().flatten();
    let texts = texts(job.encode, job.context)?;
    let mut steps = Steps {
        long: long_text(job.encode, job.context)?,
        texts,
        tuned: begun
            .filter(|t| !t.is_done)
            .unwrap_or(Tuned::new(&job.origin)),
        shipped: writing_knobs(m),
        job,
        start: Instant::now(),
    };
    steps.save()?;
    m.tune(0, Reading::Usual)?;
    read(m, &steps.long[..WARM.min(job.context - ROOM)])?;
    steps.turn_knobs(m)?;
    let offered = m.shipped();
    let most = m.most_guesses(0);
    let guesses = if offered.guessing.most > 0 { most } else { 0 };
    let copies = if offered.copying.is_off() { 0 } else { most };
    let writing = guesses + copies > 0;
    if writing
        || job
            .at_once
            .as_ref()
            .is_some_and(|a| a.most.min(m.slots()) > 1)
    {
        steps.measure_costs(m, writing)?;
    }
    if writing && steps.tuned.writing.is_none() {
        let tracks = steps.walk(m)?;
        let lengths = steps.tuned.costs.iter().map(|costs| costs.before);
        let used = steps.texts.iter().filter(|t| !t.is_kept_back).count();
        let walks = lengths.map(|length| {
            let mut walks = steps.behind(&tracks, length, copies);
            walks.truncate(used);
            walks
        });
        let walks: Vec<Vec<Walk>> = walks.collect();
        let found = search::best(&walks, &steps.tuned.costs, guesses, copies);
        steps.say(&format!(
            "write {}, calculated {:.3} times one word a round, {:.3} on texts not used for choosing",
            found.rule, found.gain, found.unseen
        ));
        let writing = steps.compare(m, found.rule, &tracks)?;
        steps.tuned.writing = Some(writing);
        steps.save()?;
    }
    if let Some(at_once) = &job.at_once {
        steps.find_together(m, at_once)?;
    }
    steps.tuned.is_done = true;
    steps.save()?;
    steps.say(&format!("stored in {}", job.path.display()));
    Ok(steps.tuned)
}

#[cfg(test)]
mod tests {
    use super::costs::tests::known;
    use super::*;
    use crate::rounds::tests::{Loop, prompt};
    use crate::rounds::{Copying, Guessing};
    use crate::setting::Setting;

    fn origin() -> Origin {
        Origin {
            gpu: "a".into(),
            driver: "b".into(),
            engine: "c".into(),
            model: "d".into(),
        }
    }

    pub(super) fn job<'a>(name: &str, encode: &'a dyn Fn(&str) -> Res<Vec<u32>>) -> Job<'a> {
        let folder = std::env::temp_dir().join(format!("tokenwerk-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        Job {
            path: folder.join("own.tuned"),
            origin: origin(),
            encode,
            end: u32::MAX,
            context: 3000,
            at_once: None,
        }
    }

    pub(super) fn made(text: &str) -> Res<Vec<u32>> {
        let add = text.len() as u32 % 5;
        Ok(prompt().iter().map(|word| word + add).collect())
    }

    #[test]
    fn short_context_rejects_tuning_before_measuring() {
        let mut job = job("small", &made);
        job.context = ROOM;
        assert!(run(&mut Loop::new(true), &job).is_err());
        assert!(!job.path.exists());
    }

    #[test]
    fn there_are_five_kinds_and_one_text_of_each_is_kept_back() {
        let all = texts(&made, CONTEXT).unwrap();
        assert_eq!(all.len(), 45);
        assert_eq!(all.iter().filter(|t| t.is_kept_back).count(), 5);
        for kind in ["code", "prose", "guide", "talk", "edit"] {
            assert_eq!(all.iter().filter(|t| t.kind == kind).count(), 9);
        }
    }

    #[test]
    fn walks_stand_behind_the_other_texts_and_never_behind_their_own() {
        let job = job("behind", &made);
        let text = |start: u32| Text {
            kind: "kind".into(),
            ids: (start..start + 20).collect(),
            is_kept_back: false,
        };
        let steps = Steps {
            job: &job,
            tuned: Tuned::new(&job.origin),
            texts: vec![text(100), text(200)],
            long: (90..125).collect(),
            shipped: Vec::new(),
            start: Instant::now(),
        };
        let tracks = Track::parse("text 1 kind\nwords 120 7\n- 0\ntext 1 kind\nwords 7 8\n- 0\n");
        let place = |length| steps.behind(&tracks, length, 2)[0].places[0].clone();
        assert_eq!([0, 22, 5000].map(|n| place(n).long), [0, 0, 21]);
        assert_eq!(place(5000).copied, 0);
    }

    #[test]
    fn server_measures_once_then_reads_its_profile() {
        let job = job("startup", &made);
        let numbers = || crate::numbers::Numbers {
            origin: job.origin.clone(),
            place: Some(job.path.clone()),
        };
        let measure = |path, origin| {
            assert_eq!(path, job.path);
            assert_eq!(origin, job.origin);
            run(&mut Loop::new(true), &job)
        };
        let first = numbers().for_server(measure);
        let next = numbers().for_server(|_, _| panic!("unnecessary tuning"));
        assert!(first.tuned().is_some());
        assert_eq!(first.tuned(), next.tuned());
        let mut missing = numbers();
        missing.place = None;
        assert!(
            missing
                .for_server(|_, _| panic!("no cache"))
                .tuned()
                .is_none()
        );
        let incomplete = Tuned::new(&job.origin);
        incomplete.save(&job.path).unwrap();
        assert!(numbers().for_server(measure).tuned().is_some());
        let mut other = numbers();
        other.origin.model = "different".into();
        let fallback = other.for_server(|_, _| Err("measurement failed".into()));
        assert!(fallback.tuned().is_none() && fallback.told().contains("measurement failed"));
        std::fs::remove_dir_all(job.path.parent().unwrap()).unwrap();
    }

    #[test]
    fn a_model_tunes_itself_stores_it_and_goes_on_where_it_stopped() {
        let job = job("whole", &made);
        let tuned = run(&mut Loop::new(true), &job).unwrap();
        assert!(tuned.is_done && tuned.writing.is_some());
        let own = stored(&job.path, &job.origin);
        let own = own.tuned().expect("a file");
        assert_eq!(own.writing.unwrap().copying, tuned.writing.unwrap().copying);
        let mut begun = Tuned {
            is_done: false,
            ..tuned
        };
        for (n, costs) in begun.costs.iter_mut().enumerate() {
            let before = costs.before;
            *costs = known();
            (costs.before, costs.next) = (before, 0.5 + n as f64);
        }
        begun.save(&job.path).unwrap();
        assert!(matches!(stored(&job.path, &job.origin), Stored::Begun(_)));
        let whole = run(&mut Loop::new(true), &job).unwrap();
        begun.is_done = true;
        assert_eq!((whole.costs.len(), whole), (2, begun));
        std::fs::remove_dir_all(job.path.parent().unwrap()).unwrap();
    }

    #[test]
    fn the_number_of_requests_at_once_is_found_and_stored() {
        for (times, good) in [([300, 1], 5..=7), ([1, 30], 1..=4)] {
            let mut job = job(&format!("many{}", times[0]), &made);
            job.at_once = Some(AtOnce {
                most: 7,
                memory: Box::new(|count| count),
            });
            let mut m = Loop::new(true);
            (m.texts, m.times) = (vec![Vec::new(); 9], times);
            let tuned = run(&mut m, &job).unwrap();
            let together = tuned.together.expect("a number");
            assert!(good.contains(&together), "{together}");
            let known: Vec<usize> = tuned.crowds.iter().map(|crowd| crowd.0).collect();
            assert!([2, 4, 7].iter().all(|count| known.contains(count)));
            assert!(together == 1 || known.contains(&together));
            let own = stored(&job.path, &job.origin);
            assert_eq!(own.tuned().unwrap().together, Some(together));
            std::fs::remove_dir_all(job.path.parent().unwrap()).unwrap();
        }
    }

    #[test]
    fn a_walk_of_another_engine_is_walked_again() {
        let mut job = job("engines", &made);
        run(&mut Loop::new(true), &job).unwrap();
        let path = job.path.with_extension("walk");
        let known = std::fs::read_to_string(&path).unwrap();
        let word = |v: &str| v.parse().map_or(v.into(), |v: u32| (v + 1).to_string());
        let other = |line: &str| match line.strip_prefix("words ") {
            Some(words) => format!(
                "words {}",
                words.split(' ').map(word).collect::<Vec<_>>().join(" ")
            ),
            None => line.to_string(),
        };
        let other: Vec<String> = known.lines().map(other).collect();
        std::fs::write(&path, other.join("\n") + "\n").unwrap();
        job.origin.engine = "another".into();
        assert!(run(&mut Loop::new(true), &job).unwrap().is_done);
        std::fs::remove_dir_all(job.path.parent().unwrap()).unwrap();
    }

    #[test]
    fn the_file_never_switches_on_what_a_model_refuses() {
        let mut tuned = Tuned::new(&origin());
        let writing = Writing {
            guessing: Guessing {
                most: 100,
                keep: 0.1,
                go_on: 0.2,
            },
            copying: Copying {
                alone: 4,
                agreed: 0,
                most: 7,
                sure: 0.97,
            },
        };
        tuned.writing = Some(writing);
        let mut plain = Loop::new(false);
        plain.copies = false;
        assert_eq!(apply(&mut plain, Some(&tuned)).unwrap().now, Writing::PLAIN);
        let own = apply(&mut Loop::new(true), Some(&tuned)).unwrap().now;
        assert_eq!((own.guessing.most, own.copying), (7, writing.copying));
        let usual = apply(&mut Loop::new(true), None).unwrap();
        assert_eq!(usual, Usual::untuned(usual.shipped));
    }

    #[test]
    fn a_setting_turns_the_knobs_it_stands_for() {
        let mut tuned = Tuned::new(&origin());
        tuned.knobs = vec![("chunk".into(), 32), ("other".into(), 7)];
        let mut m = Loop::new(true);
        let usual = apply(&mut m, Some(&tuned)).unwrap();
        assert_eq!((m.chunk, usual.knobs.len()), (32, 1));
        for (setting, chunk) in [("shipped", 64), ("usual", 32), ("3:0.2", 32)] {
            let setting = Setting::read(setting).unwrap();
            setting.turn(&mut m, &usual).unwrap();
            assert_eq!(m.chunk, chunk);
        }
        tuned.knobs = vec![("chunk".into(), 33)];
        let mut m = Loop::new(true);
        assert!(apply(&mut m, Some(&tuned)).unwrap().knobs.is_empty());
        assert_eq!(m.chunk, 64);
    }
}
