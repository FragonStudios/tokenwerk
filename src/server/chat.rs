use crate::picture::Picture;
use serde_json::Value;
use serde_json::ser::Formatter;
use std::io::{self, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug)]
pub struct Call {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug)]
pub struct Image {
    pub at: usize,
    pub picture: std::sync::Arc<Picture>,
}

#[derive(Debug)]
pub struct Message {
    pub role: Role,
    pub content: String,
    pub images: Vec<Image>,
    pub reasoning: String,
    pub calls: Vec<Call>,
}

#[derive(Debug, Default)]
pub struct Chat {
    pub messages: Vec<Message>,
    pub tools: Vec<Value>,
    pub effort: Option<String>,
    pub thinking: Option<bool>,
}

#[derive(Debug, PartialEq)]
pub enum Segment {
    Control(&'static str),
    Text(String),
}

pub fn segments(message: &Message) -> Result<Vec<Segment>, String> {
    if message.images.is_empty() {
        return Ok(vec![Segment::Text(message.content.clone())]);
    }
    let mut out = Vec::new();
    let mut at = 0;
    for image in &message.images {
        if image.at < at
            || image.at > message.content.len()
            || !message.content.is_char_boundary(image.at)
        {
            return Err("image position is not a text boundary".into());
        }
        if at < image.at {
            out.push(Segment::Text(message.content[at..image.at].into()));
        }
        out.extend(image.picture.markers().into_iter().map(Segment::Control));
        at = image.at;
    }
    if at < message.content.len() {
        out.push(Segment::Text(message.content[at..].into()));
    }
    Ok(out)
}

pub enum Piece<'a> {
    Control(&'a str),
    Text(&'a str),
}

#[derive(Debug, PartialEq)]
pub enum Part {
    Reasoning(String),
    Content(String),
    Call(String),
    Arguments(String),
}

pub trait Reader {
    fn read(&mut self, piece: Piece) -> Vec<Part>;

    fn end(&mut self) -> Vec<Part> {
        Vec::new()
    }
}

pub trait Form: Send + Sync {
    fn image_format(&self) -> crate::picture::Format {
        crate::picture::Format::Mistral
    }

    fn controls(&self) -> &'static [&'static str];

    fn end_of_turn(&self) -> Option<&'static str> {
        None
    }

    fn required(&self) -> &'static [&'static str] {
        &[]
    }

    fn tool_controls(&self) -> &'static [&'static str] {
        &[]
    }

    fn prompt(&self, chat: &Chat) -> Result<Vec<Segment>, String>;

    fn opening(&self, _chat: &Chat) -> usize {
        0
    }

    fn reader(&self, chat: &Chat) -> Box<dyn Reader>;
}

pub struct Stops {
    words: Vec<String>,
    held: String,
    pub stopped: bool,
}

impl Stops {
    pub fn new(words: Vec<String>) -> Self {
        Self {
            words,
            held: String::new(),
            stopped: false,
        }
    }

    pub fn push(&mut self, text: &str) -> String {
        if self.stopped {
            return String::new();
        }
        self.held.push_str(text);
        let found = self.words.iter().filter_map(|w| self.held.find(w.as_str()));
        if let Some(at) = found.min() {
            self.stopped = true;
            self.held.truncate(at);
            return std::mem::take(&mut self.held);
        }
        let keep = |&at: &usize| {
            let tail = &self.held[at..];
            self.words.iter().any(|w| w.starts_with(tail))
        };
        let at = (0..self.held.len())
            .filter(|&at| self.held.is_char_boundary(at))
            .find(keep)
            .unwrap_or(self.held.len());
        let rest = self.held.split_off(at);
        std::mem::replace(&mut self.held, rest)
    }

    pub fn end(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

struct Spaced;

fn comma<W: ?Sized + Write>(out: &mut W, first: bool) -> io::Result<()> {
    match first {
        true => Ok(()),
        false => out.write_all(b", "),
    }
}

impl Formatter for Spaced {
    fn begin_array_value<W: ?Sized + Write>(&mut self, out: &mut W, first: bool) -> io::Result<()> {
        comma(out, first)
    }

    fn begin_object_key<W: ?Sized + Write>(&mut self, out: &mut W, first: bool) -> io::Result<()> {
        comma(out, first)
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, out: &mut W) -> io::Result<()> {
        out.write_all(b": ")
    }
}

pub fn spaced<T: serde::Serialize + ?Sized>(values: &T) -> Result<String, String> {
    let mut out = Vec::new();
    let mut writer = serde_json::Serializer::with_formatter(&mut out, Spaced);
    serde::Serialize::serialize(values, &mut writer).map_err(|e| e.to_string())?;
    String::from_utf8(out).map_err(|e| e.to_string())
}
