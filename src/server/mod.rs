pub mod api;
pub mod chat;
mod counts;
mod http;
mod line;
mod table;
pub mod work;

#[cfg(test)]
mod image_tests;
#[cfg(test)]
mod tests;

use crate::kept::Prompt;
use api::{Asked, Header};
use chat::Part;
use counts::{Counts, Fixed};
use line::Line;
use serde_json::{Value, json};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use work::Speaker;

const PATIENCE: Duration = Duration::from_secs(60);
const LOOK: Duration = Duration::from_millis(100);
const MOST_WAITING: usize = 64;
const MOST_OPEN: usize = 256;

#[derive(Debug)]
struct Reservation {
    counter: &'static AtomicUsize,
    amount: usize,
}

impl Reservation {
    fn take(counter: &'static AtomicUsize, amount: usize, limit: usize) -> Option<Self> {
        counter
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(amount).filter(|&n| n <= limit)
            })
            .ok()?;
        Some(Self { counter, amount })
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        self.counter.fetch_sub(self.amount, Ordering::Relaxed);
    }
}
const METRICS: &str = "text/plain; version=0.0.4; charset=utf-8";

pub trait Engine {
    fn context(&self) -> usize;

    fn has_room(&self) -> bool;
    fn begin(&mut self, prompt: Prompt) -> Result<(usize, usize), String>;
    fn step(&mut self) -> Vec<(usize, Result<Vec<u32>, String>)>;
    fn end(&mut self, slot: usize);

    fn tidy(&mut self) -> Option<Duration> {
        None
    }

    fn slots(&self) -> usize;

    fn kept(&self) -> usize {
        0
    }

    fn memory(&self) -> usize {
        0
    }
}

pub enum Event {
    Start(usize, usize),
    Part(Part),
    End(&'static str, usize),
    Failed(u16, String),
}

pub struct Job {
    pub asked: Arc<Asked>,
    pub prompt: Prompt,
    pub most: usize,
    pub events: Sender<Event>,
    pub gone: Arc<AtomicBool>,
    pub came: Instant,
}

struct Desk {
    name: String,
    speaker: Arc<Speaker>,
    context: usize,
    line: Arc<Line>,
    counts: Arc<Counts>,
    fixed: Fixed,
    served: AtomicUsize,
    open: AtomicUsize,
    started: u64,
}

fn now() -> u64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    since.map_or(0, |d| d.as_secs())
}

pub fn serve(listener: TcpListener, name: String, speaker: Speaker, engine: &mut dyn Engine) {
    let counts = Arc::new(Counts::default());
    let line = Arc::new(Line::new(MOST_WAITING, counts.clone()));
    let speaker = Arc::new(speaker);
    let desk = Arc::new(Desk {
        name,
        speaker: speaker.clone(),
        context: engine.context(),
        line: line.clone(),
        counts: counts.clone(),
        fixed: Fixed {
            slots: engine.slots(),
            memory: engine.memory(),
        },
        served: AtomicUsize::new(0),
        open: AtomicUsize::new(0),
        started: now(),
    });
    std::thread::spawn(move || accept(listener, desk));
    table::work_off(&line, &speaker, engine, &counts);
    line.close();
}

fn accept(listener: TcpListener, desk: Arc<Desk>) {
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else {
            std::thread::sleep(LOOK);
            continue;
        };
        if desk.open.fetch_add(1, Ordering::SeqCst) >= MOST_OPEN {
            desk.open.fetch_sub(1, Ordering::SeqCst);
            desk.counts.refused.add(1);
            let _ = refuse(&mut stream, 503, "too many connections");
            continue;
        }
        let desk = desk.clone();
        std::thread::spawn(move || {
            connection(stream, &desk);
            desk.open.fetch_sub(1, Ordering::SeqCst);
        });
    }
}

fn refuse(stream: &mut TcpStream, status: u16, message: &str) -> std::io::Result<()> {
    http::respond(stream, status, &api::error(status, message))
}

fn connection(mut stream: TcpStream, desk: &Desk) {
    let _ = stream.set_write_timeout(Some(PATIENCE));
    let _ = stream.set_nodelay(true);
    let request = match http::read(&mut stream, PATIENCE, desk.speaker.images) {
        Ok(request) => request,
        Err(http::Refusal(status, message)) => {
            let _ = refuse(&mut stream, status, message);
            http::part(&mut stream);
            return;
        }
    };
    let model = json!({"id": desk.name, "object": "model", "created": desk.started, "owned_by": "tokenwerk"});
    let _ = match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/health") => http::respond(&mut stream, 200, r#"{"status":"ok"}"#),
        ("GET", "/v1/models") => {
            let list = json!({"object": "list", "data": [model]});
            http::respond(&mut stream, 200, &list.to_string())
        }
        ("GET", "/metrics") => {
            let text = desk.counts.write(&desk.fixed, desk.line.waiting());
            http::respond_as(&mut stream, 200, METRICS, &text)
        }
        ("POST", "/v1/chat/completions") => complete(&mut stream, desk, request),
        (_, "/health" | "/metrics" | "/v1/models" | "/v1/chat/completions") => {
            refuse(&mut stream, 405, "this path takes another method")
        }
        _ => refuse(&mut stream, 404, "no such path"),
    };
}

fn next(stream: &TcpStream, events: &Receiver<Event>, gone: &AtomicBool) -> Option<Event> {
    loop {
        let event = events.recv_timeout(LOOK);
        if matches!(event, Err(RecvTimeoutError::Disconnected)) {
            return None;
        }
        if http::has_left(stream) {
            gone.store(true, Ordering::Relaxed);
            return None;
        }
        if let Ok(event) = event {
            return Some(event);
        }
    }
}

fn complete(stream: &mut TcpStream, desk: &Desk, request: http::Request) -> std::io::Result<()> {
    let came = Instant::now();
    let turned_down = |stream: &mut TcpStream, status, message: &str| {
        desk.counts.refused.add(1);
        refuse(stream, status, message)
    };
    let asked = match api::read_for(&request.body, desk.speaker.image_format()) {
        Ok(mut asked) => {
            asked._body = request.reservation;
            Arc::new(asked)
        }
        Err(api::ReadError(status, message)) => return turned_down(stream, status, &message),
    };
    let (mut prompt, most) = match desk.speaker.prepare(&asked, desk.context) {
        Ok(prepared) => prepared,
        Err(message) => return turned_down(stream, 400, &message),
    };
    prompt.owner = request.owner;
    drop(request.body);
    let (events, found) = mpsc::channel();
    let gone = Arc::new(AtomicBool::new(false));
    let job = Job {
        asked: asked.clone(),
        prompt,
        most,
        events,
        gone: gone.clone(),
        came,
    };
    if !desk.line.push(job) {
        return turned_down(stream, 503, "too many requests are waiting");
    }
    let prompt = match next(stream, &found, &gone) {
        Some(Event::Start(prompt, kept)) => (prompt, kept),
        Some(Event::Failed(status, message)) => return refuse(stream, status, &message),
        _ => return Ok(()),
    };
    let header = Header {
        id: format!(
            "chatcmpl-{:x}-{:x}",
            desk.started,
            desk.served.fetch_add(1, Ordering::SeqCst)
        ),
        created: now(),
        model: desk.name.clone(),
    };
    let answered = match asked.stream {
        true => stream_out(stream, &asked, &header, prompt, &found, &gone),
        false => all_at_once(stream, &header, prompt, &found, &gone),
    };
    if answered.is_err() {
        gone.store(true, Ordering::Relaxed);
    }
    answered
}

fn call_id(header: &Header, index: usize) -> String {
    let own: String = header.id.chars().filter(char::is_ascii_hexdigit).collect();
    format!("call_{own}{index}")
}

fn stream_out(
    stream: &mut TcpStream,
    asked: &Asked,
    header: &Header,
    prompt: (usize, usize),
    found: &Receiver<Event>,
    gone: &AtomicBool,
) -> std::io::Result<()> {
    let usage = asked.usage;
    let mut calls = 0usize;
    http::open_stream(stream)?;
    let role = json!({"role": "assistant", "content": ""});
    http::send_event(stream, &header.chunk(role, None, usage))?;
    while let Some(event) = next(stream, found, gone) {
        let delta = match event {
            Event::Part(Part::Content(text)) => json!({"content": text}),
            Event::Part(Part::Reasoning(text)) => json!({"reasoning_content": text}),
            Event::Part(Part::Call(name)) => {
                calls += 1;
                let function = json!({"name": name, "arguments": ""});
                json!({"tool_calls": [{"index": calls - 1, "id": call_id(header, calls - 1), "type": "function", "function": function}]})
            }
            Event::Part(Part::Arguments(text)) => {
                let index = calls.saturating_sub(1);
                json!({"tool_calls": [{"index": index, "function": {"arguments": text}}]})
            }
            Event::End(finish, written) => {
                http::send_event(stream, &header.chunk(json!({}), Some(finish), usage))?;
                if usage {
                    http::send_event(stream, &header.usage_chunk(prompt, written))?;
                }
                http::send_event(stream, "[DONE]")?;
                return http::close_stream(stream);
            }
            Event::Failed(status, message) => {
                http::send_event(stream, &api::error(status, &message))?;
                return http::close_stream(stream);
            }
            Event::Start(..) => continue,
        };
        http::send_event(stream, &header.chunk(delta, None, usage))?;
    }
    Ok(())
}

fn all_at_once(
    stream: &mut TcpStream,
    header: &Header,
    prompt: (usize, usize),
    found: &Receiver<Event>,
    gone: &AtomicBool,
) -> std::io::Result<()> {
    let (mut content, mut reasoning) = (String::new(), String::new());
    let mut calls: Vec<(String, String)> = Vec::new();
    while let Some(event) = next(stream, found, gone) {
        match event {
            Event::Part(Part::Content(text)) => content.push_str(&text),
            Event::Part(Part::Reasoning(text)) => reasoning.push_str(&text),
            Event::Part(Part::Call(name)) => calls.push((name, String::new())),
            Event::Part(Part::Arguments(text)) => {
                if let Some(call) = calls.last_mut() {
                    call.1.push_str(&text);
                }
            }
            Event::End(finish, written) => {
                let mut message = json!({"role": "assistant", "content": content});
                if !calls.is_empty() {
                    if content.is_empty() {
                        message["content"] = Value::Null;
                    }
                    let calls = calls.iter().enumerate().map(|(i, (name, arguments))| {
                        json!({"id": call_id(header, i), "type": "function", "function": {"name": name, "arguments": arguments}})
                    });
                    message["tool_calls"] = calls.collect();
                }
                if !reasoning.is_empty() {
                    message["reasoning_content"] = reasoning.into();
                }
                let answer = header.answer(message, finish, prompt, written);
                return http::respond(stream, 200, &answer);
            }
            Event::Failed(status, message) => return refuse(stream, status, &message),
            Event::Start(..) => {}
        }
    }
    Ok(())
}
