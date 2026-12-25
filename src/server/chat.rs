use serde_json::Value;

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
pub struct Message {
    pub role: Role,
    pub content: String,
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
    fn controls(&self) -> &'static [&'static str];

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
