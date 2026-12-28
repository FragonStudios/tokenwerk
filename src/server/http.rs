use crate::kept::Owner;
use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::time::{Duration, Instant};

const MOST_HEAD: usize = 32 << 10;
pub(super) const MOST_BODY: usize = 4 << 20;
static BODIES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const PARTING: Duration = Duration::from_secs(1);
const OWNER: &str = "x-tokenwerk-owner";

pub struct Request {
    pub(super) reservation: Option<super::Reservation>,
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
    pub owner: Option<Owner>,
}

#[derive(Debug)]
pub struct Refusal(pub u16, pub &'static str);

fn head_end(data: &[u8]) -> Option<usize> {
    data.windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|at| at + 4)
}

fn more(stream: &mut TcpStream, data: &mut Vec<u8>, end: Instant) -> Result<(), Refusal> {
    let slow = Refusal(408, "the request took too long");
    let left = end.saturating_duration_since(Instant::now());
    if left.is_zero() || stream.set_read_timeout(Some(left)).is_err() {
        return Err(slow);
    }
    let mut part = [0u8; 16 << 10];
    match stream.read(&mut part) {
        Ok(0) => Err(Refusal(400, "the request ended early")),
        Ok(n) => {
            data.extend_from_slice(&part[..n]);
            Ok(())
        }
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
            ) =>
        {
            Err(slow)
        }
        Err(_) => Err(Refusal(400, "the request could not be read")),
    }
}

pub fn read(stream: &mut TcpStream, patience: Duration, images: bool) -> Result<Request, Refusal> {
    let end = Instant::now() + patience;
    let mut data = Vec::new();
    let head = loop {
        match head_end(&data) {
            Some(at) if at <= MOST_HEAD => break at,
            None if data.len() <= MOST_HEAD => more(stream, &mut data, end)?,
            _ => return Err(Refusal(431, "the headers are too long")),
        }
    };
    let text = String::from_utf8_lossy(&data[..head]).into_owned();
    let mut lines = text.split("\r\n");
    let mut first = lines.next().unwrap_or_default().split(' ');
    let (Some(method), Some(target)) = (first.next(), first.next()) else {
        return Err(Refusal(400, "not an HTTP request"));
    };
    if lines.clone().any(|line| line.starts_with([' ', '\t'])) {
        return Err(Refusal(400, "a header line begins with a space"));
    }
    let (mut length, mut waits, mut owners) = (0usize, false, Vec::new());
    for (name, value) in lines.filter_map(|line| line.split_once(':')) {
        let value = value.trim_matches([' ', '\t']);
        if name.eq_ignore_ascii_case("content-length") {
            length = value
                .parse()
                .map_err(|_| Refusal(400, "a bad Content-Length"))?;
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            return Err(Refusal(411, "send the body with a Content-Length"));
        } else if name.eq_ignore_ascii_case("expect") {
            waits = value.eq_ignore_ascii_case("100-continue");
        } else if name.eq_ignore_ascii_case(OWNER) {
            owners.push(value);
        }
    }
    let is_plain = |owner: &&str| owner.bytes().all(|byte| matches!(byte, b' '..=b'~'));
    if owners.len() > 1 || !owners.iter().all(is_plain) {
        return Err(Refusal(400, "one owner in plain letters"));
    }
    let owner = owners
        .first()
        .and_then(|owner| Owner::new(owner.as_bytes()));
    if length > if images { 16 << 20 } else { MOST_BODY } {
        return Err(Refusal(413, "the body is too large"));
    }
    let reservation = if images && length > 0 {
        Some(
            super::Reservation::take(&BODIES, length, 64 << 20)
                .ok_or(Refusal(503, "request body budget exhausted"))?,
        )
    } else {
        None
    };
    let mut body = data.split_off(head);
    if waits && body.len() < length {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
    }
    while body.len() < length {
        more(stream, &mut body, end)?;
    }
    body.truncate(length);
    Ok(Request {
        reservation,
        method: method.into(),
        path: target.split('?').next().unwrap_or(target).into(),
        body,
        owner,
    })
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Content Too Large",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

pub fn respond(stream: &mut TcpStream, status: u16, json: &str) -> io::Result<()> {
    respond_as(stream, status, "application/json", json)
}

pub fn respond_as(stream: &mut TcpStream, status: u16, kind: &str, body: &str) -> io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        reason(status),
        body.len()
    );
    stream.write_all(format!("{head}{body}").as_bytes())
}

pub fn part(stream: &mut TcpStream) {
    let end = Instant::now() + PARTING;
    let mut rest = [0u8; 16 << 10];
    if stream.shutdown(Shutdown::Write).is_err() {
        return;
    }
    loop {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() || stream.set_read_timeout(Some(left)).is_err() {
            return;
        }
        if !matches!(stream.read(&mut rest), Ok(n) if n > 0) {
            return;
        }
    }
}

pub fn open_stream(stream: &mut TcpStream) -> io::Result<()> {
    stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")
}

pub fn send_event(stream: &mut TcpStream, data: &str) -> io::Result<()> {
    let event = format!("data: {data}\n\n");
    stream.write_all(format!("{:x}\r\n{event}\r\n", event.len()).as_bytes())
}

pub fn close_stream(stream: &mut TcpStream) -> io::Result<()> {
    stream.write_all(b"0\r\n\r\n")
}

pub fn has_left(stream: &TcpStream) -> bool {
    if stream.set_nonblocking(true).is_err() {
        return true;
    }
    let left = match stream.peek(&mut [0u8; 1]) {
        Ok(n) => n == 0,
        Err(e) => e.kind() != io::ErrorKind::WouldBlock,
    };
    stream.set_nonblocking(false).is_err() || left
}
