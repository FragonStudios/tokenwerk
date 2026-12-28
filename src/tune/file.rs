use super::costs::Costs;
use crate::rounds::{Copying, Guessing, Writing};
use std::path::{Path, PathBuf};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const HEAD: &str = "tokenwerk tuned numbers 1";
const DONE: &str = "done";

#[derive(Clone, Debug, PartialEq)]
pub struct Origin {
    pub gpu: String,
    pub driver: String,
    pub engine: String,
    pub model: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tuned {
    pub origin: Origin,
    pub knobs: Vec<(String, usize)>,
    pub costs: Vec<Costs>,
    pub writing: Option<Writing>,
    pub crowds: Vec<(usize, Writing)>,
    pub together: Option<usize>,
    pub is_done: bool,
    pub ignored: usize,
}

impl Origin {
    pub fn filename(&self) -> String {
        let mut gpu = self.gpu.to_ascii_lowercase();
        gpu.retain(|c| c.is_ascii_alphanumeric());
        let version = format!("{}\n{}\n{}", self.gpu, self.driver, self.engine);
        let id = crate::sums::add(crate::sums::START, version.as_bytes());
        format!("{}-{gpu}-{id:016x}.tuned", self.model)
    }

    fn parts(&self) -> [(&'static str, &str); 4] {
        [
            ("gpu", &self.gpu),
            ("driver", &self.driver),
            ("engine", &self.engine),
            ("model", &self.model),
        ]
    }
}

fn numbers<const N: usize>(text: &str) -> Option<[f64; N]> {
    let all: Option<Vec<f64>> = text.split_whitespace().map(|v| v.parse().ok()).collect();
    let all = all.filter(|all| all.iter().all(|v| (0.0..1e9).contains(v)))?;
    all.try_into().ok()
}

fn guessing(most: f64, keep: f64, go_on: f64) -> Option<Guessing> {
    let is_limit = |v: f64| (0.0..=1.0).contains(&v);
    (is_limit(keep) && is_limit(go_on)).then_some(Guessing {
        most: most as usize,
        keep: keep as f32,
        go_on: go_on as f32,
    })
}

fn writing(text: &str) -> Option<Writing> {
    let [most, keep, go_on, alone, agreed, copied, sure] = numbers(text)?;
    Some(Writing {
        guessing: guessing(most, keep, go_on)?,
        copying: Copying {
            alone: alone as usize,
            agreed: agreed as usize,
            most: copied as usize,
            sure: (sure <= 1.0).then_some(sure as f32)?,
        },
    })
}

fn written(writing: &Writing) -> String {
    let Writing { guessing, copying } = writing;
    format!(
        "{} {:.3} {:.3} {} {} {} {:.3}",
        guessing.most,
        guessing.keep,
        guessing.go_on,
        copying.alone,
        copying.agreed,
        copying.most,
        copying.sure
    )
}

impl Tuned {
    pub fn new(origin: &Origin) -> Self {
        Self {
            origin: origin.clone(),
            knobs: Vec::new(),
            costs: Vec::new(),
            writing: None,
            crowds: Vec::new(),
            together: None,
            is_done: false,
            ignored: 0,
        }
    }

    pub fn write(&self) -> String {
        let mut out = format!(
            "{HEAD}\n# measured by `tokenwerk --tune`, only good for what the next four lines name\n"
        );
        for (name, value) in self.origin.parts() {
            out += &format!("{name} {value}\n");
        }
        if self.writing.is_some() || !self.crowds.is_empty() {
            out += "# write: guesses at most, chance to keep one, chance to try another, repeated words to copy\n";
            out += "# without the drafter and with its consent (0 never), words to copy, chance of a copied word\n";
            out += "# crowd: the same for so many texts at once\n";
        }
        if let Some(writing) = &self.writing {
            out += &format!("write {}\n", written(writing));
        }
        for (agents, writing) in &self.crowds {
            out += &format!("crowd {agents} {}\n", written(writing));
        }
        if let Some(together) = self.together {
            out += "# together: so many requests at once, more bring hardly more or do not fit\n";
            out += &format!("together {together}\n");
        }
        for (name, value) in &self.knobs {
            out += &format!("knob {name} {value}\n");
        }
        if !self.costs.is_empty() {
            out += "# cost: milliseconds behind so many words, check has one number per length of a round\n";
        }
        for costs in &self.costs {
            out += &format!("cost {}\n", costs.write());
        }
        if self.is_done {
            out += &format!("{DONE}\n");
        }
        out
    }

    fn take(&mut self, key: &str, rest: &str) -> Option<()> {
        match key {
            "write" => {
                self.writing = Some(writing(rest)?);
            }
            "crowd" => {
                let (agents, rest) = rest.split_once(' ')?;
                self.crowds.push((agents.parse().ok()?, writing(rest)?));
            }
            "together" => {
                let together = rest.trim().parse().ok();
                self.together = Some(together.filter(|&count: &usize| count > 0)?);
            }
            "knob" => {
                let (name, value) = rest.split_once(' ')?;
                self.knobs.push((name.into(), value.trim().parse().ok()?));
            }
            "cost" => self.costs.push(Costs::parse(rest)?),
            DONE => self.is_done = true,
            _ => return None,
        }
        Some(())
    }

    pub fn parse(text: &str, origin: &Origin) -> Result<Self, String> {
        let mut lines = text.lines().map(str::trim);
        if lines.next() != Some(HEAD) {
            return Err("it is no file of tuned numbers this engine knows".into());
        }
        let lines: Vec<(&str, &str)> = lines
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(|l| l.split_once(' ').unwrap_or((l, "")))
            .collect();
        for (name, own) in origin.parts() {
            match lines.iter().find(|(key, _)| *key == name) {
                Some((_, found)) if *found == own => (),
                Some((_, found)) => {
                    return Err(format!(
                        "it was measured with {name} {found}, here is {own}"
                    ));
                }
                None => return Err(format!("it does not say its {name}")),
            }
        }
        let mut tuned = Self::new(origin);
        for (key, rest) in lines {
            let is_origin = origin.parts().iter().any(|(name, _)| *name == key);
            if !is_origin && tuned.take(key, rest).is_none() {
                tuned.ignored += 1;
            }
        }
        Ok(tuned)
    }

    pub fn save(&self, path: &Path) -> Res<()> {
        store(path, &self.write())
    }
}

pub fn read_file(path: &Path, origin: &Origin) -> Result<Option<Tuned>, String> {
    match std::fs::read(path) {
        Ok(text) => Tuned::parse(&String::from_utf8_lossy(&text), origin).map(Some),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

pub enum Stored {
    None,
    Unknown(String),
    Missing(PathBuf),
    Begun(PathBuf),
    Unfit(PathBuf, String),
    Ready(PathBuf, Tuned),
}

impl Stored {
    pub fn tuned(&self) -> Option<&Tuned> {
        match self {
            Self::Ready(_, tuned) => Some(tuned),
            _ => None,
        }
    }

    pub fn told(&self) -> String {
        match self {
            Self::None => "shipped numbers".into(),
            Self::Unknown(why) => format!("shipped numbers, looking for tuned ones failed: {why}"),
            Self::Missing(path) => format!("shipped numbers, there is no {}", path.display()),
            Self::Begun(path) => {
                format!("shipped numbers, {} is not finished", path.display())
            }
            Self::Unfit(path, why) => {
                format!("shipped numbers, {} is not used: {why}", path.display())
            }
            Self::Ready(path, tuned) => {
                let left_out = match tuned.ignored {
                    0 => String::new(),
                    count => format!(", {count} lines make no sense and are left out"),
                };
                format!("tuned numbers of {}{left_out}", path.display())
            }
        }
    }
}

pub fn stored(path: &Path, origin: &Origin) -> Stored {
    let path = path.to_path_buf();
    match read_file(&path, origin) {
        Ok(None) => Stored::Missing(path),
        Ok(Some(tuned)) if tuned.is_done => Stored::Ready(path, tuned),
        Ok(Some(_)) => Stored::Begun(path),
        Err(why) => Stored::Unfit(path, why),
    }
}

pub fn store(path: &Path, text: &str) -> Res<()> {
    let named = |e: std::io::Error| format!("{}: {e}", path.display());
    if let Some(folder) = path.parent() {
        std::fs::create_dir_all(folder).map_err(named)?;
    }
    let part = path.with_extension(format!("{}.part", std::process::id()));
    std::fs::write(&part, text).map_err(named)?;
    Ok(std::fs::rename(&part, path).map_err(named)?)
}

pub fn folder() -> Option<PathBuf> {
    let set = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty());
    let home = || set("HOME").map(|home| PathBuf::from(home).join(".cache"));
    set("TW_TUNED").map(PathBuf::from).or_else(|| {
        let cache = set("XDG_CACHE_HOME").map(PathBuf::from).or_else(home);
        cache.map(|cache| cache.join("tokenwerk"))
    })
}

#[cfg(test)]
mod tests {
    use super::super::costs::tests::known;
    use super::*;

    fn origin() -> Origin {
        Origin {
            gpu: "Some GPU 10".into(),
            driver: "1.2".into(),
            engine: "0.1.0 abc".into(),
            model: "0123".into(),
        }
    }

    fn full() -> Tuned {
        Tuned {
            knobs: vec![("read_megabytes".into(), 8), ("other".into(), 512)],
            costs: vec![known(), known()],
            writing: Some(Writing {
                guessing: Guessing {
                    most: 5,
                    keep: 0.3,
                    go_on: 0.75,
                },
                copying: Copying {
                    alone: 16,
                    agreed: 4,
                    most: 7,
                    sure: 0.97,
                },
            }),
            crowds: vec![(
                16,
                Writing {
                    guessing: Guessing {
                        most: 2,
                        keep: 0.5,
                        go_on: 0.55,
                    },
                    copying: Copying {
                        alone: 11,
                        agreed: 5,
                        most: 3,
                        sure: 0.985,
                    },
                },
            )],
            together: Some(27),
            is_done: true,
            ..Tuned::new(&origin())
        }
    }

    #[test]
    fn a_start_uses_only_a_finished_file_that_fits_and_says_so() {
        let folder = std::env::temp_dir().join(format!("tokenwerk-{}-start", std::process::id()));
        let path = folder.join("own.tuned");
        let told = |origin: &Origin| {
            let stored = stored(&path, origin);
            (stored.tuned().is_some(), stored.told())
        };
        let is_shipped = |(is_used, line): (bool, String), why: &str| {
            !is_used && line.starts_with("shipped") && line.contains(why)
        };
        assert!(is_shipped(told(&origin()), "there is no"));
        let mut tuned = Tuned::new(&origin());
        tuned.save(&path).unwrap();
        assert!(is_shipped(told(&origin()), "not finished"));
        tuned.is_done = true;
        tuned.save(&path).unwrap();
        let (is_used, line) = told(&origin());
        assert!(is_used && line.starts_with("tuned") && line.contains("own.tuned"));
        let other = Origin {
            driver: "another".into(),
            ..origin()
        };
        assert!(is_shipped(told(&other), "here is another"));
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_file_another_process_is_writing_is_left_alone() {
        let folder = std::env::temp_dir().join(format!("tokenwerk-{}-two", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("own.part"), "half").unwrap();
        store(&folder.join("own.tuned"), "whole").unwrap();
        let read = |name: &str| std::fs::read_to_string(folder.join(name)).unwrap();
        assert_eq!(
            (read("own.part"), read("own.tuned")),
            ("half".into(), "whole".into())
        );
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn what_is_stored_comes_back() {
        assert_eq!(Tuned::parse(&full().write(), &origin()).unwrap(), full());
        let empty = Tuned::new(&origin());
        assert_eq!(Tuned::parse(&empty.write(), &origin()).unwrap(), empty);
    }

    #[test]
    fn a_file_from_somewhere_else_is_refused_with_a_reason() {
        let text = full().write();
        for (name, other) in [
            ("gpu", "gpu Other"),
            ("driver", "driver 1.3"),
            ("engine", "engine 0.1.0 abd"),
            ("model", "model 0124"),
        ] {
            let change = |line: &str| match line.starts_with(name) {
                true => other.into(),
                false => line.to_string(),
            };
            let changed: Vec<String> = text.lines().map(change).collect();
            let why = Tuned::parse(&changed.join("\n"), &origin()).unwrap_err();
            assert!(why.contains(other), "{why}");
        }
        let without = text.replace("driver 1.2\n", "");
        assert!(Tuned::parse(&without, &origin()).is_err());
        assert!(Tuned::parse("", &origin()).is_err());
        assert!(Tuned::parse(&text[10..], &origin()).is_err());
    }

    #[test]
    fn unknown_keys_and_broken_values_are_left_out() {
        let text = full().write();
        let more = format!("{text}colour blue\n\nknob\nknob x\nwrite 1 2\n");
        let read = Tuned::parse(&more, &origin()).unwrap();
        assert_eq!(
            read,
            Tuned {
                ignored: 4,
                ..full()
            }
        );
        for (from, to) in [
            ("write 5 0.300", "write 5 NaN"),
            ("write 5 0.300", "write 5 1.3"),
            ("write 5", "write -5"),
            ("write 5", "write five"),
        ] {
            let read = Tuned::parse(&text.replace(from, to), &origin()).unwrap();
            assert_eq!((read.writing, read.ignored), (None, 1), "{to}");
        }
        for end in 0..text.len() {
            let _ = Tuned::parse(&text[..end], &origin());
        }
    }

    #[test]
    fn cache_paths_are_separate_for_each_weight_format_and_machine() {
        let own = origin();
        let key = own.filename();
        assert!(key.starts_with("0123-somegpu10-") && key.ends_with(".tuned"));
        for other in [
            Origin {
                model: "0123-Int8".into(),
                ..own.clone()
            },
            Origin {
                model: "0124".into(),
                ..own.clone()
            },
            Origin {
                driver: "2".into(),
                ..own.clone()
            },
            Origin {
                engine: "other".into(),
                ..own.clone()
            },
            Origin {
                gpu: "Some GPU 20".into(),
                ..own.clone()
            },
        ] {
            assert_ne!(other.filename(), key);
        }
    }
}
