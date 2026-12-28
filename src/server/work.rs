use super::api::Asked;
use super::chat::{Form, Part, Piece, Reader, Role, Segment, Stops};
use super::{Event, Job};
use crate::kept::Prompt;
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::time::Duration;
use tokenizers::tokenizer::DecodeStream;
use tokenizers::{
    DecoderWrapper, ModelWrapper, NormalizerWrapper, PostProcessorWrapper, PreTokenizerWrapper,
    Tokenizer,
};

pub struct Speaker {
    pub images: bool,
    pub tokenizer: Tokenizer,
    form: Box<dyn Form>,
    endings: Vec<u32>,
}

#[derive(Default)]
struct Calls {
    any: bool,
    bare: bool,
}

impl Calls {
    fn pass(&mut self, parts: Vec<Part>) -> Vec<Part> {
        let mut out = Vec::new();
        for part in parts {
            match &part {
                Part::Call(_) => {
                    out.extend(self.complete());
                    (self.any, self.bare) = (true, true);
                }
                Part::Arguments(text) if !text.is_empty() => self.bare = false,
                _ => {}
            }
            out.push(part);
        }
        out
    }

    fn complete(&mut self) -> Option<Part> {
        std::mem::take(&mut self.bare).then(|| Part::Arguments("{}".into()))
    }
}

pub fn encode(
    tok: &Tokenizer,
    segments: &[Segment],
    ends: &mut Vec<usize>,
) -> Result<Vec<u32>, String> {
    let (mut ids, mut text) = (Vec::new(), String::new());
    let flush = |text: &mut String, ids: &mut Vec<u32>| -> Result<(), String> {
        if !text.is_empty() {
            let found = tok
                .encode(text.as_str(), false)
                .map_err(|e| e.to_string())?;
            ids.extend_from_slice(found.get_ids());
            text.clear();
        }
        Ok(())
    };
    for segment in segments {
        match segment {
            Segment::Text(part) => text.push_str(part),
            Segment::Control(name) => {
                flush(&mut text, &mut ids)?;
                let id = tok.token_to_id(name);
                ids.push(id.ok_or_else(|| format!("the model has no token {name}"))?);
                if matches!(*name, crate::picture::IMG_END | crate::picture::qwen::END) {
                    ends.push(ids.len());
                }
            }
        }
    }
    flush(&mut text, &mut ids)?;
    Ok(ids)
}

fn keep(parts: Vec<Part>, stops: &mut Stops, job: &Job) {
    for part in parts {
        if stops.stopped {
            return;
        }
        let part = match part {
            Part::Content(text) => Part::Content(stops.push(&text)),
            other => {
                let held = stops.end();
                if !held.is_empty() {
                    let _ = job.events.send(Event::Part(Part::Content(held)));
                }
                other
            }
        };
        if !matches!(&part, Part::Content(t) | Part::Reasoning(t) if t.is_empty()) {
            let _ = job.events.send(Event::Part(part));
        }
    }
}

impl Speaker {
    pub fn new(
        images: bool,
        tokenizer: Tokenizer,
        form: Box<dyn Form>,
        mut endings: Vec<u32>,
    ) -> Result<Self, String> {
        if let Some(word) = form.end_of_turn() {
            let id = tokenizer
                .token_to_id(word)
                .ok_or_else(|| format!("the model has no token {word}"))?;
            if !endings.contains(&id) {
                endings.push(id);
            }
        }
        let speaker = Self {
            images,
            tokenizer,
            form,
            endings,
        };
        speaker.known(speaker.form.required())?;
        if let Some(format) = speaker.image_format() {
            speaker.known(format.controls())?;
        }
        Ok(speaker)
    }

    pub fn image_format(&self) -> Option<crate::picture::Format> {
        self.images.then(|| self.form.image_format())
    }

    fn known(&self, words: &[&str]) -> Result<(), String> {
        let missing = words
            .iter()
            .find(|w| self.tokenizer.token_to_id(w).is_none());
        match missing {
            Some(word) => Err(format!("the model has no token {word}")),
            None => Ok(()),
        }
    }

    pub fn prepare(&self, asked: &Asked, context: usize) -> Result<(Prompt, usize), String> {
        let chat = &asked.chat;
        if !chat.tools.is_empty() || chat.messages.iter().any(|m| !m.calls.is_empty()) {
            self.known(self.form.tool_controls())?;
        }
        let segments = self.form.prompt(chat)?;
        let open = segments.len().saturating_sub(self.form.opening(chat));
        let mut ends = Vec::new();
        let mut prompt = encode(&self.tokenizer, &segments[..open], &mut ends)?;
        let mut images = Vec::with_capacity(ends.len());
        let mut ends = ends.into_iter();
        for image in chat.messages.iter().flat_map(|m| &m.images) {
            let start = ends
                .next()
                .and_then(|end| end.checked_sub(image.picture.plan.tokens()))
                .ok_or("missing image controls")?;
            images.push(crate::picture::Placed {
                start,
                picture: image.picture.clone(),
            });
        }
        if ends.next().is_some() {
            return Err("unexpected image controls".into());
        }
        let opening = encode(&self.tokenizer, &segments[open..], &mut Vec::new())?;
        prompt.extend(&opening);
        if prompt.is_empty() || prompt.len() >= context {
            return Err(format!(
                "the prompt has {} tokens, the context length is {context}",
                prompt.len()
            ));
        }
        let room = context - prompt.len();
        let prompt = Prompt {
            images,
            words: prompt,
            opening: opening.len(),
            is_turn: chat.messages.last().is_some_and(|m| m.role == Role::User),
            owner: None,
        };
        Ok((prompt, asked.most.unwrap_or(context).min(room)))
    }

    pub fn answer(&self, job: Job) -> Answer<'_> {
        let known = |&name: &&'static str| Some((self.tokenizer.token_to_id(name)?, name));
        Answer {
            controls: self.form.controls().iter().filter_map(known).collect(),
            reader: self.form.reader(&job.asked.chat),
            stops: Stops::new(job.asked.stops.clone()),
            decoder: self.tokenizer.decode_stream(false),
            calls: Calls::default(),
            count: 0,
            has_ended: false,
            speaker: self,
            job,
        }
    }
}

type Decoder<'a> = DecodeStream<
    'a,
    ModelWrapper,
    NormalizerWrapper,
    PreTokenizerWrapper,
    PostProcessorWrapper,
    DecoderWrapper,
>;

pub struct Answer<'a> {
    speaker: &'a Speaker,
    job: Job,
    controls: HashMap<u32, &'static str>,
    reader: Box<dyn Reader>,
    stops: Stops,
    decoder: Decoder<'a>,
    calls: Calls,
    count: usize,
    has_ended: bool,
}

impl Answer<'_> {
    pub fn is_left(&self) -> bool {
        self.job.gone.load(Ordering::Relaxed)
    }

    pub fn words(&self) -> usize {
        self.count
    }

    pub fn age(&self) -> Duration {
        self.job.came.elapsed()
    }

    fn is_done(&self) -> bool {
        self.has_ended || self.stops.stopped || self.count == self.job.most
    }

    pub fn take(&mut self, tokens: &[u32]) -> bool {
        for &token in tokens {
            if self.is_done() {
                break;
            }
            self.count += 1;
            if self.speaker.endings.contains(&token) {
                self.has_ended = true;
                break;
            }
            let parts = match self.controls.get(&token) {
                Some(name) => {
                    self.decoder = self.speaker.tokenizer.decode_stream(false);
                    self.reader.read(Piece::Control(name))
                }
                None => match self.decoder.step(token) {
                    Ok(Some(text)) => self.reader.read(Piece::Text(&text)),
                    _ => Vec::new(),
                },
            };
            keep(self.calls.pass(parts), &mut self.stops, &self.job);
        }
        !self.is_done()
    }

    pub fn finish(&mut self) -> &'static str {
        let mut parts = self.calls.pass(self.reader.end());
        if self.has_ended {
            parts.extend(self.calls.complete());
        }
        keep(parts, &mut self.stops, &self.job);
        let held = self.stops.end();
        if !held.is_empty() {
            let _ = self.job.events.send(Event::Part(Part::Content(held)));
        }
        let finish = match () {
            _ if !(self.has_ended || self.stops.stopped) => "length",
            _ if self.calls.any => "tool_calls",
            _ => "stop",
        };
        let _ = self.job.events.send(Event::End(finish, self.count));
        finish
    }

    pub fn fail(&self, message: String) {
        let _ = self.job.events.send(Event::Failed(500, message));
    }
}
