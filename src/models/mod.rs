mod block;
pub mod decoder;
pub mod gated_attention;
pub mod hybrid;
mod images;
pub mod mistral5;
mod projection;
pub mod qwen3;
pub mod recurrent;

use crate::device::{Device, Res};
use crate::kept::Holding;
use crate::kernels::MAX_KEYS;
use crate::matrix::Storage;
use crate::rounds::{Copying, Guessing, Offer, Writer, Writing};
use crate::server::chat::Form;
use crate::setting::Reading;
use crate::source::Source;

pub enum Recipe {
    Qwen3(qwen3::Config),
    Hybrid(hybrid::Config),
    Mistral5(mistral5::Config),
}

#[derive(Debug)]
pub struct Room {
    pub weights: usize,
    pub slot: usize,
    pub copy: usize,
    pub most: usize,
}

impl Room {
    pub fn with_copies(self, copies: usize) -> Self {
        Self {
            slot: self.slot + copies * self.copy,
            ..self
        }
    }
}

pub struct Knob {
    pub name: &'static str,
    pub read: Option<usize>,
    pub values: Vec<usize>,
    pub now: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Beat {
    pub rows: usize,
    pub steps: usize,
    pub drafted: usize,
    pub ahead: f64,
}

pub trait Model {
    fn device(&mut self) -> &mut Device;
    fn chunk(&self) -> usize;
    fn forward(&mut self, tokens: &[u32], pos: usize) -> Res<()>;
    fn greedy_after(&mut self, count: usize) -> Res<u32>;

    fn sum_of_scores(&mut self) -> Res<u64> {
        self.device().sum_of_scores()
    }

    fn most_guesses(&self, pos: usize) -> usize;

    fn copying(&self) -> Copying {
        Copying::OFF
    }

    fn guessing(&self) -> Guessing {
        Guessing::OFF
    }

    fn shipped(&self) -> Writing {
        Writing {
            guessing: self.guessing(),
            copying: self.copying(),
        }
    }

    fn guess(&mut self, _token: u32, _pos: usize) -> Res<Option<(u32, f32)>> {
        Ok(None)
    }

    fn guess_on(&mut self, _token: u32) -> Res<(u32, f32)> {
        Err("this model has no drafter".into())
    }

    fn check(&mut self, window: &[u32], pos: usize) -> Res<Vec<u32>> {
        self.forward(window, pos)?;
        let mut found = Vec::new();
        for count in 1..=window.len() {
            let next = self.greedy_after(count)?;
            found.push(next);
            if window.get(count) != Some(&next) {
                break;
            }
        }
        Ok(found)
    }

    fn knobs(&self) -> Vec<Knob> {
        Vec::new()
    }

    fn turn(&mut self, knob: &str, _value: usize) -> Res<()> {
        Err(format!("this model has no {knob}").into())
    }

    fn slots(&self) -> usize {
        1
    }

    fn enable_images(&mut self, _source: &dyn Source) -> Res<()> {
        Err("images unavailable for this model".into())
    }
    fn place_image(&mut self, _slot: usize, _image: &crate::picture::Placed) -> Res<()> {
        Err("images disabled".into())
    }

    fn begin(&mut self, _slot: usize) -> Res<()> {
        Ok(())
    }

    fn read_part(
        &mut self,
        _slot: usize,
        part: &[u32],
        pos: usize,
        after: Option<u32>,
    ) -> Res<Option<u32>> {
        self.forward(part, pos)?;
        match after {
            Some(_) => Ok(None),
            None => self.greedy_after(part.len()).map(Some),
        }
    }

    fn alone(&mut self, _slot: usize) -> Res<()> {
        Ok(())
    }

    fn pause(&mut self) -> Res<()> {
        Ok(())
    }

    fn end(&mut self, _slot: usize) {}

    fn hold_copies(&mut self, _copies: usize) -> Res<Holding> {
        Ok(Holding::NOTHING)
    }

    fn keep(&mut self, _slot: usize, _copy: usize, _place: usize) -> Res<()> {
        Err("this model keeps no copies of a text".into())
    }

    fn go_back(&mut self, _slot: usize, _copy: usize, _words: &[u32]) -> Res<()> {
        Err("this model keeps no copies of a text".into())
    }

    fn share(&mut self, _from: usize, _to: usize, _words: usize) -> Res<()> {
        Err("this model keeps no copies of a text".into())
    }

    fn wipe(&mut self, _slot: usize) -> Res<()> {
        Ok(())
    }

    fn start(&mut self, _: &[Vec<u32>]) -> Res<Vec<u32>> {
        Err("this model serves one request at a time".into())
    }

    fn last_beat(&mut self) -> Beat {
        Beat::default()
    }

    fn shipped_together(&self, _agents: usize) -> Writing {
        Writing::PLAIN
    }

    fn tune_crowd(&mut self, _: Guessing, _: Reading) -> Res<()> {
        Ok(())
    }

    fn beat(&mut self, _slots: &[usize], _offers: &[Offer]) -> Res<Vec<Res<Vec<u32>>>> {
        Err("this model serves one request at a time".into())
    }

    fn set_drafts(&mut self, drafts: usize) -> Res<()> {
        match drafts {
            0 => Ok(()),
            _ => Err("this model has no drafter".into()),
        }
    }

    fn tune(&mut self, drafts: usize, reading: Reading) -> Res<()> {
        if let Reading::Rounded { .. } = reading {
            return Err("this model has one way of reading".into());
        }
        self.set_drafts(drafts)
    }

    fn trace(&mut self) -> Res<&mut Option<Vec<f32>>> {
        Err("this model has no trace".into())
    }
}

impl Recipe {
    pub fn first_token(&self) -> Option<u32> {
        match self {
            Recipe::Qwen3(_) | Recipe::Hybrid(_) => None,
            Recipe::Mistral5(c) => Some(c.bos),
        }
    }

    pub fn most_context(&self) -> usize {
        match self {
            Recipe::Qwen3(_) => MAX_KEYS,
            Recipe::Hybrid(c) => c.context,
            Recipe::Mistral5(_) => usize::MAX,
        }
    }

    pub fn context_for(&self, prompt: usize, ahead: usize, least: usize) -> Res<usize> {
        let limit = self.most_context();
        let used = prompt.checked_add(ahead).ok_or("context length overflow")?;
        if used > limit {
            return Err(format!("{used} tokens exceed the context of {limit}").into());
        }
        let padded = used
            .checked_add(8)
            .and_then(|n| n.max(least).checked_next_multiple_of(256))
            .ok_or("context length overflow")?;
        Ok(padded.min(limit))
    }

    pub fn room(&self, file: usize, context: usize, slots: usize) -> Room {
        match self {
            Recipe::Qwen3(_) => Room {
                weights: file,
                slot: 0,
                copy: 0,
                most: 1,
            },
            Recipe::Hybrid(c) => c.room(file, context),
            Recipe::Mistral5(c) => c.room(file, context, slots),
        }
    }

    pub fn last_token(&self) -> u32 {
        match self {
            Recipe::Qwen3(c) => c.eos,
            Recipe::Hybrid(c) => c.stops[0],
            Recipe::Mistral5(c) => c.eos,
        }
    }

    pub fn extra_stops(&self) -> Vec<u32> {
        match self {
            Recipe::Hybrid(c) => c.stops[1..].to_vec(),
            _ => Vec::new(),
        }
    }

    pub fn form(&self) -> Option<Box<dyn Form>> {
        match self {
            Recipe::Qwen3(_) => None,
            Recipe::Hybrid(_) => Some(Box::new(hybrid::chat::QwenForm)),
            Recipe::Mistral5(_) => Some(Box::new(mistral5::chat::MistralForm)),
        }
    }

    pub fn load(
        self,
        source: &dyn Source,
        target: Option<Storage>,
        context: usize,
        layers: Option<usize>,
        agents: usize,
    ) -> Res<Box<dyn Model>> {
        Ok(match self {
            Recipe::Qwen3(_) | Recipe::Hybrid(_) if layers.is_some() => {
                return Err("--steps works with Mistral 5 Nano only".into());
            }
            Recipe::Qwen3(c) => Box::new(decoder::Decoder::load(c, source, target, context)?),
            Recipe::Hybrid(_) if target.is_some() => {
                return Err("hybrid decoder uses the checkpoint's stored precision".into());
            }
            Recipe::Hybrid(c) => Box::new(hybrid::Decoder::load(c, source, context, agents)?),
            Recipe::Mistral5(_) if target.is_some() => {
                return Err("this model keeps the formats of its file".into());
            }
            Recipe::Mistral5(c) => Box::new(mistral5::Mistral5::load(
                c, source, context, layers, agents,
            )?),
        })
    }
}

pub fn read_all(m: &mut dyn Model, prompts: &[Vec<u32>]) -> Res<Vec<u32>> {
    if prompts.len() > m.slots() {
        return Err(format!("room for {} texts", m.slots()).into());
    }
    let mut first = Vec::new();
    for (slot, prompt) in prompts.iter().enumerate() {
        m.begin(slot)?;
        let (chunk, mut pos) = (m.chunk(), 0);
        for part in prompt.chunks(chunk) {
            let after = prompt.get(pos + part.len()).copied();
            first.extend(m.read_part(slot, part, pos, after)?);
            pos += part.len();
        }
    }
    Ok(first)
}

pub fn beat_all(
    m: &mut dyn Model,
    writers: &mut [Writer],
    copying: &Copying,
) -> Res<Vec<Vec<u32>>> {
    let offers: Vec<Offer> = writers.iter().map(|w| w.offer(copying)).collect();
    let found = beat_with(m, &offers)?;
    let each = writers.iter_mut().zip(&found);
    each.for_each(|(writer, new)| writer.took(new));
    Ok(found)
}

pub fn beat_with(m: &mut dyn Model, offers: &[Offer]) -> Res<Vec<Vec<u32>>> {
    let slots: Vec<usize> = (0..offers.len()).collect();
    m.beat(&slots, offers)?.into_iter().collect()
}

pub fn start_all(m: &mut dyn Model, prompts: &[Vec<u32>]) -> Res<Vec<Writer>> {
    let first = m.start(prompts)?;
    let each = prompts.iter().zip(first);
    Ok(each
        .map(|(prompt, first)| Writer::new(prompt, first, Writing::PLAIN))
        .collect())
}

fn accepted(window: &[(u32, f32)], found: &[u32], vocab: usize) -> Res<Vec<u32>> {
    let guesses = window.iter().zip(found);
    let right = guesses.take_while(|(guess, own)| guess.0 == **own).count();
    let new = &found[..right + 1];
    match new.iter().any(|&id| id as usize >= vocab) {
        true => Err("no finite logit".into()),
        false => Ok(new.to_vec()),
    }
}

fn check_tokens(tokens: &[u32], pos: usize, chunk: usize, context: usize, vocab: usize) -> Res<()> {
    let count = tokens.len();
    if count == 0 || count > chunk || pos + count > context {
        return Err(format!("{count} tokens at {pos}: outside the chunk or the context").into());
    }
    match tokens.iter().find(|&&id| id as usize >= vocab) {
        Some(id) => Err(format!("token {id}: outside the vocabulary").into()),
        None => Ok(()),
    }
}
