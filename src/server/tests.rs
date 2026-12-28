use super::chat::{Chat, Form, Part, Piece, Reader, Segment, Stops, segments};
use super::work::Speaker;
use super::{Engine, api, http, serve};
use crate::kept::{Owner, Prompt};
use serde_json::json;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokenizers::decoders::byte_level::ByteLevel;
use tokenizers::models::bpe::BPE;
use tokenizers::{AddedToken, Tokenizer};

mod owners;
mod qwen;

const END: u32 = 256;
const CALL: u32 = 257;

fn letter(byte: u8) -> char {
    let plain = |b: u32| matches!(b, 33..=126 | 161..=172 | 174..=255);
    match plain(byte.into()) {
        true => byte.into(),
        false => {
            let before = (0..u32::from(byte)).filter(|&b| !plain(b)).count();
            char::from_u32(256 + before as u32).unwrap()
        }
    }
}

pub(super) fn tokenizer() -> Tokenizer {
    let vocab = (0..=255u8).map(|b| (letter(b).to_string(), u32::from(b)));
    let bpe = BPE::builder().vocab_and_merges(vocab.collect::<ahash::AHashMap<_, _>>(), Vec::new());
    let mut tok = Tokenizer::new(bpe.build().unwrap());
    tok.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
    tok.with_decoder(Some(ByteLevel::new(false, false, false)));
    tok.add_special_tokens(&["<end>", "<call>"].map(|t| AddedToken::from(t, true)));
    tok.set_encode_special_tokens(true);
    tok
}

struct Plain;

struct Echo(bool);

impl Reader for Echo {
    fn read(&mut self, piece: Piece) -> Vec<Part> {
        match piece {
            Piece::Control(_) => {
                self.0 = true;
                vec![Part::Call("add".into())]
            }
            Piece::Text(text) if self.0 => vec![Part::Arguments(text.into())],
            Piece::Text(text) => vec![Part::Content(text.into())],
        }
    }
}

impl Form for Plain {
    fn controls(&self) -> &'static [&'static str] {
        &["<end>", "<call>"]
    }

    fn prompt(&self, chat: &Chat) -> Result<Vec<Segment>, String> {
        let mut out = Vec::new();
        for message in &chat.messages {
            out.extend(segments(message)?);
        }
        Ok(out)
    }

    fn reader(&self, _: &Chat) -> Box<dyn Reader> {
        Box::new(Echo(false))
    }
}

#[derive(Default)]
struct Log {
    prompts: Vec<Vec<u32>>,
    owners: Vec<Option<Owner>>,
    tidied: usize,
    rounds: usize,
    most: usize,
    ended: usize,
}

struct Script {
    slot: usize,
    kind: u32,
    words: Vec<u32>,
    at: usize,
}

struct Scripted {
    log: Arc<Mutex<Log>>,
    slots: usize,
    texts: Vec<Script>,
}

impl Engine for Scripted {
    fn context(&self) -> usize {
        64
    }

    fn has_room(&self) -> bool {
        self.texts.len() < self.slots
    }

    fn begin(&mut self, prompt: Prompt) -> Result<(usize, usize), String> {
        let kind = prompt.words[0];
        let words = match kind {
            0x63 => vec![CALL, '{'.into(), '}'.into(), END],
            0x62 => vec![CALL, CALL, END],
            0x78 => return Err("no slot could be cleared".into()),
            _ => {
                let text = "Gr\u{fc}\u{df}e \u{1f600} STOP rest".bytes().map(u32::from);
                text.chain([END]).collect()
            }
        };
        let is_free = |slot: &usize| self.texts.iter().all(|text| text.slot != *slot);
        let slot = (0..self.slots).find(is_free).ok_or("no slot")?;
        self.texts.push(Script {
            slot,
            kind,
            words,
            at: 0,
        });
        let mut log = self.log.lock().unwrap();
        let is_own = |owner: &&Option<Owner>| owner.is_some() && **owner == prompt.owner;
        let kept = log.owners.iter().filter(is_own).count();
        log.prompts.push(prompt.words);
        log.owners.push(prompt.owner);
        log.most = log.most.max(self.texts.len());
        Ok((slot, kept))
    }

    fn step(&mut self) -> Vec<(usize, Result<Vec<u32>, String>)> {
        self.log.lock().unwrap().rounds += 1;
        std::thread::sleep(Duration::from_millis(5));
        let step = |text: &mut Script| {
            let new = match text.kind {
                0x73 => Ok(Vec::new()),
                0x77 => Ok(vec![0x77]),
                0x66 => Err("no more memory".into()),
                0x76 if text.at > 0 => Err("no more rounds".into()),
                _ => {
                    let (from, words) = (text.at, &text.words);
                    text.at = (from + 3).min(words.len());
                    Ok(words[from..text.at].to_vec())
                }
            };
            (text.slot, new)
        };
        self.texts.iter_mut().map(step).collect()
    }

    fn end(&mut self, slot: usize) {
        self.texts.retain(|text| text.slot != slot);
        self.log.lock().unwrap().ended += 1;
    }

    fn slots(&self) -> usize {
        self.slots
    }

    fn memory(&self) -> usize {
        1_000
    }

    fn tidy(&mut self) -> Option<Duration> {
        self.log.lock().unwrap().tidied += 1;
        Some(Duration::from_millis(20))
    }
}

fn start() -> (SocketAddr, Arc<Mutex<Log>>) {
    start_with(1)
}

fn start_with(slots: usize) -> (SocketAddr, Arc<Mutex<Log>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let log = Arc::new(Mutex::new(Log::default()));
    let mut engine = Scripted {
        log: log.clone(),
        slots,
        texts: Vec::new(),
    };
    std::thread::spawn(move || {
        let speaker = Speaker::new(false, tokenizer(), Box::new(Plain), vec![END]).unwrap();
        serve(listener, "llm".into(), speaker, &mut engine);
    });
    (address, log)
}

fn post(address: SocketAddr, body: &str) -> TcpStream {
    post_with(address, "", body)
}

fn post_with(address: SocketAddr, headers: &str, body: &str) -> TcpStream {
    let mut stream = TcpStream::connect(address).unwrap();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n{headers}Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).unwrap();
    stream
}

fn answer(mut stream: TcpStream) -> String {
    let mut text = String::new();
    stream.read_to_string(&mut text).unwrap();
    text
}

fn ask(address: SocketAddr, content: &str, more: &str) -> String {
    let body = format!(r#"{{"messages":[{{"role":"user","content":"{content}"}}]{more}}}"#);
    answer(post(address, &body))
}

#[test]
fn stop_words_are_cut_also_across_pieces() {
    let mut stops = Stops::new(vec!["STOP".into()]);
    assert_eq!(stops.push("a ST"), "a ");
    assert_eq!(stops.push("ay ST"), "STay ");
    assert_eq!(stops.push("OP more"), "");
    assert!(stops.stopped);
    let mut open = Stops::new(vec!["\u{fc}\u{fc}".into()]);
    assert_eq!(open.push("x\u{fc}"), "x");
    assert_eq!(open.end(), "\u{fc}");
}

#[test]
fn an_answer_has_whole_characters_usage_and_stops() {
    let (address, _) = start();
    let whole = ask(address, "hi", r#","unknown_field":1,"temperature":0.7"#);
    assert!(whole.starts_with("HTTP/1.1 200"), "{whole}");
    assert!(
        whole.contains("\"content\":\"Gr\u{fc}\u{df}e \u{1f600} STOP rest\""),
        "{whole}"
    );
    assert!(whole.contains("\"finish_reason\":\"stop\""));
    assert!(whole.contains("\"prompt_tokens\":2"));
    let cut = ask(address, "hi", r#","stop":["STOP"]"#);
    assert!(
        cut.contains("\"content\":\"Gr\u{fc}\u{df}e \u{1f600} \""),
        "{cut}"
    );
    let short = ask(address, "hi", r#","max_tokens":3"#);
    assert!(short.contains("\"content\":\"Gr\""), "{short}");
    assert!(short.contains("\"finish_reason\":\"length\""));
    assert!(short.contains("\"completion_tokens\":3"));
}

#[test]
fn a_stream_brings_the_parts_the_usage_and_the_end() {
    let (address, _) = start();
    let text = ask(
        address,
        "hi",
        r#","stream":true,"stream_options":{"include_usage":true}"#,
    );
    assert!(!text.contains('\u{fffd}'));
    for wanted in [
        "\"role\":\"assistant\"",
        "\u{1f600}",
        "\"finish_reason\":\"stop\"",
        "\"total_tokens\"",
        "data: [DONE]",
        "\r\n0\r\n\r\n",
    ] {
        assert!(text.contains(wanted), "{wanted}: {text}");
    }
}

#[test]
fn a_tool_call_comes_back_as_tool_calls() {
    let (address, _) = start();
    let whole = ask(address, "c", "");
    assert!(
        whole.contains("\"finish_reason\":\"tool_calls\""),
        "{whole}"
    );
    assert!(whole.contains("\"name\":\"add\",\"arguments\":\"{}\""));
    assert!(whole.contains("\"content\":null"));
}

#[test]
fn control_words_of_a_user_stay_text() {
    let (address, log) = start();
    ask(address, "<end>", "");
    let prompt = log.lock().unwrap().prompts[0].clone();
    assert_eq!(prompt, b"<end>".map(u32::from));
}

#[test]
fn what_is_wrong_is_answered_and_not_fatal() {
    let (address, _) = start();
    let long = ask(address, &"x".repeat(64), "");
    assert!(long.starts_with("HTTP/1.1 400"), "{long}");
    assert!(long.contains("context_length_exceeded"));
    assert!(answer(post(address, "{")).starts_with("HTTP/1.1 400"));
    let mut health = TcpStream::connect(address).unwrap();
    health.write_all(b"GET /health HTTP/1.1\r\n\r\n").unwrap();
    assert!(answer(health).starts_with("HTTP/1.1 200"));
}

#[test]
fn a_client_that_leaves_stops_its_text_and_the_next_one_waits_its_turn() {
    let (address, log) = start();
    let gone = post(address, r#"{"messages":[{"role":"user","content":"s"}]}"#);
    while log.lock().unwrap().rounds == 0 {
        std::thread::sleep(Duration::from_millis(5));
    }
    let next = post(address, r#"{"messages":[{"role":"user","content":"hi"}]}"#);
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(log.lock().unwrap().prompts.len(), 1);
    drop(gone);
    assert!(answer(next).starts_with("HTTP/1.1 200"));
    assert!(log.lock().unwrap().rounds < 100);
}

#[test]
fn a_request_is_read_with_its_limits() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let read = |sent: &[u8]| {
        let mut client = TcpStream::connect(address).unwrap();
        client.write_all(sent).unwrap();
        let mut server = listener.accept().unwrap().0;
        http::read(&mut server, Duration::from_millis(200), false)
    };
    let found = read(b"POST /a?b=1 HTTP/1.1\r\ncontent-length: 2\r\n\r\nhi").unwrap();
    assert_eq!((found.method.as_str(), found.path.as_str()), ("POST", "/a"));
    assert_eq!(found.body, b"hi");
    let status = |sent: &[u8]| read(sent).err().unwrap().0;
    assert_eq!(
        status(b"POST / HTTP/1.1\r\nContent-Length: 99999999\r\n\r\n"),
        413
    );
    let large = format!("POST / HTTP/1.1\r\nContent-Length: {}\r\n\r\n", 5 << 20);
    assert_eq!(status(large.as_bytes()), 413);
    assert_eq!(
        status(b"POST / HTTP/1.1\r\nContent-Length: 5\r\n\r\nhi"),
        408
    );
    assert_eq!(status(&[b'a'; 40_000]), 431);
}

#[test]
fn a_request_in_parts_of_text_is_understood() {
    let body = br#"{"messages":[{"role":"developer","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}],"max_completion_tokens":5,"chat_template_kwargs":{"reasoning_effort":"high"},"stop":"x"}"#;
    let asked = api::read(body, false).unwrap();
    assert_eq!(asked.chat.messages[0].content, "ab");
    assert_eq!(asked.chat.effort.as_deref(), Some("high"));
    assert_eq!((asked.most, asked.stops), (Some(5), vec!["x".to_string()]));
    assert!(api::read(br#"{"messages":[]}"#, false).is_err());
}

#[test]
fn internet_image_urls_get_a_bad_request() {
    let (address, _) = start();
    for url in [
        "https://example.com/image.png",
        "http://example.com/image.png",
    ] {
        let body = json!({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":url}}]}]}).to_string();
        let response = answer(post(address, &body));
        assert!(response.starts_with("HTTP/1.1 400"), "{response}");
    }
}

#[test]
fn a_client_that_leaves_while_words_are_written_stops_them() {
    for more in ["", r#","stream":true"#] {
        let (address, log) = start();
        let body = r#"{"messages":[{"role":"user","content":"w"}]"#;
        let gone = post(address, &format!("{body}{more}}}"));
        while log.lock().unwrap().rounds == 0 {
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(gone);
        std::thread::sleep(Duration::from_millis(200));
        let written = log.lock().unwrap().rounds;
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(log.lock().unwrap().rounds, written, "{more}");
    }
}

#[test]
fn a_fault_ends_one_request_only() {
    let (address, log) = start_with(3);
    let body = |word: &str, most| {
        format!(r#"{{"messages":[{{"role":"user","content":"{word}"}}],"max_tokens":{most}}}"#)
    };
    let long = post(address, &body("w", 40));
    while log.lock().unwrap().rounds == 0 {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(ask(address, "f", "").starts_with("HTTP/1.1 500"));
    assert!(ask(address, "x", "").starts_with("HTTP/1.1 500"));
    assert!(answer(long).contains("\"completion_tokens\":40"));
    assert!(ask(address, "hi", "").starts_with("HTTP/1.1 200"));
}

#[test]
fn several_requests_are_written_at_once_and_each_gets_its_own_words() {
    let (address, log) = start_with(3);
    let body = |word: &str| {
        format!(r#"{{"messages":[{{"role":"user","content":"{word}"}}],"max_tokens":30}}"#)
    };
    let words = ["w", "hi", "w", "c", "hi", "w"];
    let asked: Vec<TcpStream> = words
        .iter()
        .map(|word| post(address, &body(word)))
        .collect();
    for (word, stream) in words.iter().zip(asked) {
        let found = answer(stream);
        let own = match *word {
            "w" => "w".repeat(30),
            "c" => "\"arguments\":\"{}\"".into(),
            _ => "Gr\u{fc}\u{df}e \u{1f600} STOP rest".into(),
        };
        assert!(found.contains(&own), "{word}: {found}");
    }
    let log = log.lock().unwrap();
    assert_eq!((log.prompts.len(), log.most, log.ended), (6, 3, 6));
}

fn metrics(address: SocketAddr) -> String {
    let mut stream = TcpStream::connect(address).unwrap();
    stream.write_all(b"GET /metrics HTTP/1.1\r\n\r\n").unwrap();
    answer(stream)
}

fn number(metrics: &str, name: &str) -> f64 {
    let line = metrics.lines().find_map(|line| line.strip_prefix(name));
    line.unwrap_or_else(|| panic!("no {name}"))
        .trim()
        .parse()
        .unwrap()
}

#[test]
fn metrics_count_what_happened_and_name_nobody() {
    let (address, log) = start_with(2);
    let ask = |content: &str, more: &str, owner: &str| {
        let body = format!(r#"{{"messages":[{{"role":"user","content":"{content}"}}]{more}}}"#);
        post_with(address, &format!("X-Tokenwerk-Owner: {owner}\r\n"), &body)
    };
    answer(ask("hi", "", "someone"));
    answer(ask("hi", "", "someone"));
    answer(ask("w", r#","max_tokens":30"#, ""));
    answer(ask("c", "", ""));
    answer(ask("f", "", ""));
    answer(ask("x", "", ""));
    assert!(answer(post(address, "{")).starts_with("HTTP/1.1 400"));
    let before = log.lock().unwrap().rounds;
    let (stays, gone) = (ask("s", "", ""), ask("s", "", ""));
    while log.lock().unwrap().rounds < before + 5 {
        std::thread::sleep(Duration::from_millis(5));
    }
    let waits = ask("hi", "", "");
    std::thread::sleep(Duration::from_millis(200));
    let busy = metrics(address);
    assert!(busy.contains("Content-Type: text/plain; version=0.0.4"));
    let of = |what: &str| number(&busy, what);
    let state = |of_what: &str, state: &str| {
        number(&busy, &format!("tokenwerk_{of_what}{{state=\"{state}\"}}"))
    };
    assert_eq!(state("requests", "waiting"), 1.0);
    assert_eq!(state("slots", "used"), 2.0);
    assert_eq!(state("slots", "all"), 2.0);
    let results = ["stop", "length", "tool_calls", "failed", "refused", "left"];
    let result = |text: &str, how: &str| {
        number(
            text,
            &format!("tokenwerk_requests_total{{result=\"{how}\"}}"),
        )
    };
    assert_eq!(
        results.map(|how| result(&busy, how)),
        [2.0, 1.0, 1.0, 2.0, 1.0, 0.0]
    );
    let tokens = |kind: &str| of(&format!("tokenwerk_tokens_total{{kind=\"{kind}\"}}"));
    assert!(tokens("written") > 60.0 && tokens("read") > 4.0);
    assert_eq!(tokens("reused"), 1.0);
    assert_eq!(of("tokenwerk_memory_bytes"), 1_000.0);
    assert_eq!(of("tokenwerk_first_token_seconds_count"), 4.0);
    assert_eq!(of("tokenwerk_waiting_seconds_count"), 8.0);
    assert!(!busy.contains("someone") && !busy.contains("STOP"));
    drop(gone);
    answer(waits);
    drop(stays);
    let mut after = metrics(address);
    while number(&after, "tokenwerk_requests{state=\"writing\"}")
        + number(&after, "tokenwerk_requests{state=\"reading\"}")
        > 0.0
    {
        std::thread::sleep(Duration::from_millis(20));
        after = metrics(address);
    }
    assert_eq!(result(&after, "left"), 2.0);
    assert_eq!(result(&after, "stop"), 3.0);
}

#[test]
fn a_client_that_leaves_frees_its_slot_while_others_write() {
    let (address, log) = start_with(2);
    let stays = post(address, r#"{"messages":[{"role":"user","content":"s"}]}"#);
    let gone = post(address, r#"{"messages":[{"role":"user","content":"s"}]}"#);
    while log.lock().unwrap().most < 2 {
        std::thread::sleep(Duration::from_millis(1));
    }
    let next = post(address, r#"{"messages":[{"role":"user","content":"hi"}]}"#);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(log.lock().unwrap().prompts.len(), 2);
    drop(gone);
    assert!(answer(next).starts_with("HTTP/1.1 200"));
    assert_eq!(log.lock().unwrap().ended, 2);
    drop(stays);
}

#[test]
fn a_call_that_is_cut_ends_by_its_length() {
    let (address, _) = start();
    let cut = ask(address, "c", r#","max_tokens":2"#);
    assert!(cut.contains("\"arguments\":\"{\""), "{cut}");
    assert!(cut.contains("\"finish_reason\":\"length\""), "{cut}");
}

#[test]
fn a_call_without_arguments_has_an_empty_object() {
    let (address, _) = start();
    let whole = ask(address, "b", "");
    let count = |text: &str, part: &str| text.matches(part).count();
    assert_eq!(count(&whole, "\"arguments\":\"{}\""), 2, "{whole}");
    let parts = ask(address, "b", r#","stream":true"#);
    assert_eq!(count(&parts, "{\"arguments\":\"{}\"}"), 2, "{parts}");
    let cut = ask(address, "b", r#","max_tokens":1"#);
    assert!(cut.contains("\"arguments\":\"\""), "{cut}");
}

#[test]
fn a_refusal_arrives_although_the_body_was_not_read() {
    let (address, _) = start();
    let refused = answer(post(address, &"x".repeat(5 << 20)));
    assert!(refused.starts_with("HTTP/1.1 413"), "{refused}");
}

#[test]
fn an_engine_that_fails_three_times_in_a_row_ends_the_server() {
    let (address, _) = start();
    for question in ["f", "hi", "f", "x"] {
        let good = question == "hi";
        let status = if good { "HTTP/1.1 200" } else { "HTTP/1.1 500" };
        assert!(ask(address, question, "").starts_with(status), "{question}");
    }
    assert!(ask(address, &"x".repeat(64), "").starts_with("HTTP/1.1 400"));
    assert!(ask(address, "f", "").starts_with("HTTP/1.1 500"));
    std::thread::sleep(Duration::from_millis(200));
    assert!(ask(address, "hi", "").starts_with("HTTP/1.1 503"));
}

#[test]
fn an_engine_that_fails_after_every_first_word_ends_the_server() {
    let (address, _) = start_with(2);
    for _ in 0..3 {
        assert!(ask(address, "v", "").starts_with("HTTP/1.1 500"));
    }
    std::thread::sleep(Duration::from_millis(200));
    assert!(ask(address, "hi", "").starts_with("HTTP/1.1 503"));
}

#[test]
fn faults_with_good_answers_between_them_do_not_end_the_server() {
    let (address, _) = start_with(2);
    for _ in 0..4 {
        assert!(ask(address, "v", "").starts_with("HTTP/1.1 500"));
        assert!(ask(address, "hi", r#","max_tokens":1"#).starts_with("HTTP/1.1 200"));
    }
}

#[test]
fn clients_that_left_the_line_make_room_for_others() {
    let (address, log) = start();
    let hi = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let writes = post(address, r#"{"messages":[{"role":"user","content":"s"}]}"#);
    while log.lock().unwrap().rounds == 0 {
        std::thread::sleep(Duration::from_millis(5));
    }
    let waiting: Vec<TcpStream> = (0..64).map(|_| post(address, hi)).collect();
    std::thread::sleep(Duration::from_millis(300));
    assert!(answer(post(address, hi)).starts_with("HTTP/1.1 503"));
    drop(waiting);
    std::thread::sleep(Duration::from_millis(500));
    let next = post(address, hi);
    std::thread::sleep(Duration::from_millis(100));
    drop(writes);
    assert!(answer(next).starts_with("HTTP/1.1 200"));
    assert_eq!(log.lock().unwrap().prompts.len(), 2);
}
