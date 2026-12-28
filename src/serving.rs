use crate::device::memory_of;
use crate::kept::{COPIES, Kept, Prompt};
use crate::models::Model;
use crate::numbers::Numbers;
use crate::server::work::Speaker;
use crate::server::{Engine, serve};
use crate::setting::Reading;
use crate::sharing::{PART, PAUSE, Rules, Sharing};
use crate::space::{CONTEXT, Space, parse_spare};
use crate::{source, tune};
use cuda_core::CudaContext;
use std::net::TcpListener;
use std::path::PathBuf;
use std::time::Duration;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const USAGE: &str = "usage: tokenwerk --serve ADDRESS [--context N] [--together N] [--spare GIGABYTES] [--part N] [--pause SECONDS] [--keep MINUTES] [--no-images] [--name NAME] [--reading exact|usual] MODEL";
const TOGETHER: usize = 16;
const KEEP: f64 = 30.0;

fn copies_for(minutes: f64) -> usize {
    if minutes > 0.0 { COPIES } else { 0 }
}

struct Trial {
    model: Box<dyn Model>,
    defaults: Vec<crate::models::Knob>,
}

impl Trial {
    fn new(model: Box<dyn Model>) -> Self {
        Self {
            defaults: model.knobs(),
            model,
        }
    }

    fn reuse(mut self, slots: usize) -> Res<Option<Box<dyn Model>>> {
        if self.model.slots() != slots {
            return Ok(None);
        }
        for slot in 0..slots {
            self.model.wipe(slot)?;
        }
        for knob in self.defaults {
            self.model.turn(knob.name, knob.now)?;
        }
        Ok(Some(self.model))
    }
}

struct Running {
    model: Box<dyn Model>,
    context: usize,
    sharing: Sharing,
    memory: usize,
}

impl Running {
    fn new(mut model: Box<dyn Model>, context: usize, rules: Rules, minutes: f64) -> Res<Self> {
        model.tune(rules.drafts(model.slots()), rules.reading)?;
        let holding = model.hold_copies(copies_for(minutes))?;
        let kept = Kept::new(model.slots(), holding, 60.0 * minutes);
        Ok(Self {
            sharing: Sharing::new(model.slots(), rules, kept),
            model,
            context,
            memory: 0,
        })
    }
}

impl Engine for Running {
    fn context(&self) -> usize {
        self.context
    }

    fn has_room(&self) -> bool {
        self.sharing.has_room()
    }

    fn begin(&mut self, prompt: Prompt) -> Result<(usize, usize), String> {
        let begun = self.sharing.begin(self.model.as_mut(), prompt);
        begun.map_err(|e| e.to_string())
    }

    fn step(&mut self) -> Vec<(usize, Result<Vec<u32>, String>)> {
        let news = self.sharing.step(self.model.as_mut()).into_iter();
        news.map(|(slot, new)| (slot, new.map_err(|e| e.to_string())))
            .collect()
    }

    fn end(&mut self, slot: usize) {
        self.sharing.end(self.model.as_mut(), slot);
    }

    fn tidy(&mut self) -> Option<Duration> {
        self.sharing.tidy(self.model.as_mut())
    }

    fn slots(&self) -> usize {
        self.model.slots()
    }

    fn kept(&self) -> usize {
        self.sharing.kept()
    }

    fn memory(&self) -> usize {
        self.memory
    }
}

pub fn main(args: impl Iterator<Item = String>) -> Res<()> {
    let mut args = args;
    let mut images = true;
    let (mut address, mut name, mut path) = (None, None, None);
    let (mut context, mut reading) = (CONTEXT, Reading::Exact);
    let (mut asked, mut spare) = (None, None);
    let (mut part, mut pause, mut minutes) = (PART, PAUSE, KEEP);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--no-images" => images = false,
            "--serve" => address = args.next(),
            "--context" => context = args.next().ok_or(USAGE)?.parse()?,
            "--together" => asked = Some(args.next().ok_or(USAGE)?.parse()?),
            "--spare" => spare = Some(parse_spare(&args.next().ok_or(USAGE)?)?),
            "--part" => part = args.next().ok_or(USAGE)?.parse()?,
            "--pause" => pause = args.next().ok_or(USAGE)?.parse()?,
            "--keep" => minutes = args.next().ok_or(USAGE)?.parse()?,
            "--name" => name = args.next(),
            "--reading" => {
                reading = match args.next().as_deref() {
                    Some("exact") => Reading::Exact,
                    Some("usual") => Reading::Usual,
                    _ => return Err(USAGE.into()),
                };
            }
            _ if path.is_none() && !a.starts_with("--") => path = Some(PathBuf::from(a)),
            _ => return Err(USAGE.into()),
        }
    }
    let (Some(address), Some(path)) = (address, path) else {
        return Err(USAGE.into());
    };
    let is_time = |time| (0.0..=1e6).contains(&time);
    if asked == Some(0) || part == 0 || !is_time(minutes) || !is_time(pause) {
        return Err(USAGE.into());
    }
    let source = source::open(&path)?;
    let images = images && source.has_vision();
    let recipe = source.recipe()?;
    let form = recipe.form().ok_or("no chat form for this model yet")?;
    let last = recipe.last_token();
    let name = name.unwrap_or_else(|| {
        let stem = path.file_stem().unwrap_or(path.as_os_str());
        stem.to_string_lossy().into_owned()
    });
    let limit = recipe.most_context();
    if !(1..=limit).contains(&context) {
        return Err(format!("context must be in 1..={limit}").into());
    }
    let whole = context
        .checked_next_multiple_of(256)
        .ok_or("context length overflow")?
        .min(limit);
    let mut endings = vec![last];
    endings.extend(recipe.extra_stops());
    let mut speaker = Speaker::new(images, source.tokenizer()?, form, endings)?;
    let file = source::size_of(&path)? + source.expansion(images);
    if images {
        source.check_vision()?;
    }
    let room = |length| -> Res<Space> {
        let space = Space::of(&recipe, file, length, copies_for(minutes), spare)?;
        Ok(match speaker.image_format() {
            Some(format) => space.with_images(format),
            None => space,
        })
    };
    let space = room(whole)?;
    eprintln!("{}", space.told());
    let most = space.most()?;
    let mut measured = None;
    let stored = match Numbers::of(source.as_ref(), None) {
        Ok(numbers) => numbers.for_server(|path, origin| {
            let context = tune::CONTEXT.min(recipe.most_context());
            let most = if whole < context {
                room(context)?.most()?.min(most)
            } else {
                most
            };
            let capacity = if most == 1 {
                whole.max(context)
            } else {
                context
            };
            let mut trial =
                Trial::new(
                    source
                        .recipe()?
                        .load(source.as_ref(), None, capacity, None, most)?,
                );
            let encode =
                |text: &str| source::encode(&speaker.tokenizer, recipe.first_token(), text);
            let tuned = tune::run(
                trial.model.as_mut(),
                &tune::Job {
                    path,
                    origin,
                    encode: &encode,
                    end: last,
                    context,
                    at_once: Some(tune::AtOnce {
                        most,
                        memory: Box::new(|count| space.taken(count)),
                    }),
                },
            )?;
            if capacity == whole {
                measured = Some(trial);
            }
            Ok(tuned)
        }),
        Err(why) => tune::Stored::Unknown(why.to_string()),
    };
    speaker.tokenizer.set_encode_special_tokens(true);
    let found = stored.tuned().and_then(|tuned| tuned.together);
    let (slots, line) = space.lowered(asked.or(found).unwrap_or(TOGETHER))?;
    line.iter().for_each(|line| eprintln!("{line}"));
    let ready = measured
        .filter(|_| stored.tuned().is_some())
        .map(|trial| trial.reuse(slots))
        .transpose()?
        .flatten();
    let mut model = match ready {
        Some(model) => {
            eprintln!("reusing the model loaded for automatic tuning");
            model
        }
        None => recipe.load(source.as_ref(), None, whole, None, slots)?,
    };
    if images {
        model.enable_images(source.as_ref())?;
    }
    let usual = tune::apply(model.as_mut(), stored.tuned())?;
    let rule = |count| tune::together(model.as_ref(), &usual, stored.tuned(), count).now;
    let rules = Rules {
        alone: usual.now,
        together: (1..=slots).map(rule).collect(),
        reading,
        part,
        pause,
    };
    let listener = TcpListener::bind(&address)?;
    eprintln!(
        "serving {name} on {address}, images {images}, context {context}, up to {} requests at once, {}",
        model.slots(),
        stored.told()
    );
    let mut running = Running::new(model, context, rules, minutes)?;
    let left = memory_of(&*CudaContext::new(0)?)?.free;
    running.memory = space.free.saturating_sub(left);
    serve(listener, name, speaker, &mut running);
    Err("the engine failed several times in a row".into())
}

#[test]
fn reuse_requires_matching_slots_and_restores_factory_settings() -> Res<()> {
    let make = || Trial::new(Box::new(crate::rounds::tests::Loop::new(false)));
    assert!(make().reuse(2)?.is_none());
    let mut trial = make();
    let initial = trial.model.chunk();
    trial.model.turn("chunk", 16)?;
    assert_ne!(trial.model.chunk(), initial);
    assert_eq!(trial.reuse(1)?.unwrap().chunk(), initial);
    Ok(())
}
