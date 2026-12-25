use crate::server::chat::{Chat, Form, Message, Part, Piece, Reader, Role, Segment};
use serde_json::Value;
use serde_json::ser::Formatter;
use std::io::{self, Write};

const BEGIN: &str = "<s>";
const END: &str = "</s>";
const INST: (&str, &str) = ("[INST]", "[/INST]");
const SETTINGS: (&str, &str) = ("[MODEL_SETTINGS]", "[/MODEL_SETTINGS]");
const TOOLS: (&str, &str) = ("[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]");
const THINK: (&str, &str) = ("[THINK]", "[/THINK]");
const SYSTEM: (&str, &str) = ("[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]");
const RESULTS: (&str, &str) = ("[TOOL_RESULTS]", "[/TOOL_RESULTS]");
const CALLS: &str = "[TOOL_CALLS]";
const ARGS: &str = "[ARGS]";
const EFFORTS: [&str; 4] = ["none", "low", "medium", "high"];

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

fn spaced(values: &[Value]) -> Result<String, String> {
    let mut out = Vec::new();
    let mut writer = serde_json::Serializer::with_formatter(&mut out, Spaced);
    serde::Serialize::serialize(values, &mut writer).map_err(|e| e.to_string())?;
    String::from_utf8(out).map_err(|e| e.to_string())
}

fn effort(chat: &Chat) -> Result<&str, String> {
    let asked = match (chat.thinking, chat.effort.as_deref()) {
        (Some(false), _) => "none",
        (_, Some(effort)) => effort,
        _ => "high",
    };
    match EFFORTS.contains(&asked) {
        true => Ok(asked),
        false => Err(format!("reasoning_effort is one of {}", EFFORTS.join(", "))),
    }
}

fn around(out: &mut Vec<Segment>, (open, close): (&'static str, &'static str), text: &str) {
    out.push(Segment::Control(open));
    out.push(Segment::Text(text.into()));
    out.push(Segment::Control(close));
}

fn assistant(out: &mut Vec<Segment>, message: &Message, open: bool) {
    if !message.reasoning.is_empty() {
        around(out, THINK, &message.reasoning);
    }
    out.push(Segment::Text(message.content.clone()));
    for call in &message.calls {
        out.push(Segment::Control(CALLS));
        out.push(Segment::Text(call.name.clone()));
        out.push(Segment::Control(ARGS));
        out.push(Segment::Text(call.arguments.clone()));
    }
    if !(open && message.calls.is_empty()) {
        out.push(Segment::Control(END));
    }
}

fn settings(out: &mut Vec<Segment>, chat: &Chat, effort: &str) -> Result<(), String> {
    if !chat.tools.is_empty() {
        around(out, TOOLS, &spaced(&chat.tools)?);
    }
    let settings = format!("{{\"reasoning_effort\": \"{effort}\"}}");
    around(out, SETTINGS, &settings);
    Ok(())
}

pub struct MistralForm;

impl Form for MistralForm {
    fn controls(&self) -> &'static [&'static str] {
        &[END, THINK.0, THINK.1, CALLS, ARGS]
    }

    fn required(&self) -> &'static [&'static str] {
        &[
            BEGIN, END, INST.0, INST.1, SETTINGS.0, SETTINGS.1, THINK.0, THINK.1,
        ]
    }

    fn tool_controls(&self) -> &'static [&'static str] {
        &[TOOLS.0, TOOLS.1, CALLS, ARGS, RESULTS.0, RESULTS.1]
    }

    fn prompt(&self, chat: &Chat) -> Result<Vec<Segment>, String> {
        let effort = effort(chat)?;
        let mut out = vec![Segment::Control(BEGIN)];
        let first = chat.messages.iter().position(|m| m.role != Role::System);
        for (at, message) in chat.messages.iter().enumerate() {
            if Some(at) == first {
                settings(&mut out, chat, effort)?;
            }
            match message.role {
                Role::System => around(&mut out, SYSTEM, &message.content),
                Role::User => around(&mut out, INST, &message.content),
                Role::Tool => around(&mut out, RESULTS, &message.content),
                Role::Assistant => assistant(&mut out, message, at + 1 == chat.messages.len()),
            }
        }
        if first.is_none() {
            settings(&mut out, chat, effort)?;
        }
        if self.opening(chat) > 0 {
            around(&mut out, THINK, " ");
        }
        Ok(out)
    }

    fn opening(&self, chat: &Chat) -> usize {
        let last = chat.messages.last();
        let answers = last.is_some_and(|m| m.role != Role::Assistant);
        match effort(chat) {
            Ok("none") if answers => 3,
            _ => 0,
        }
    }

    fn reader(&self, _: &Chat) -> Box<dyn Reader> {
        Box::new(Reading::default())
    }
}

#[derive(Default)]
enum Reading {
    #[default]
    Content,
    Thinking,
    Name(String),
    Arguments,
}

fn named(name: &str) -> Vec<Part> {
    let name = name.trim();
    match name.is_empty() {
        true => Vec::new(),
        false => vec![Part::Call(name.into())],
    }
}

impl Reader for Reading {
    fn read(&mut self, piece: Piece) -> Vec<Part> {
        match piece {
            Piece::Control(word) => {
                let mut parts = Vec::new();
                *self = match (word, std::mem::take(self)) {
                    (ARGS, Reading::Name(name)) => {
                        parts = named(&name);
                        Reading::Arguments
                    }
                    (CALLS, _) => Reading::Name(String::new()),
                    (word, _) if word == THINK.0 => Reading::Thinking,
                    (word, _) if word == THINK.1 => Reading::Content,
                    (_, state) => state,
                };
                parts
            }
            Piece::Text(text) => match self {
                Reading::Content => vec![Part::Content(text.into())],
                Reading::Thinking => vec![Part::Reasoning(text.into())],
                Reading::Arguments => vec![Part::Arguments(text.into())],
                Reading::Name(name) => {
                    name.push_str(text);
                    Vec::new()
                }
            },
        }
    }

    fn end(&mut self) -> Vec<Part> {
        match self {
            Reading::Name(name) => named(name),
            _ => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::api;

    fn written(body: &str) -> String {
        let asked = api::read(body.as_bytes()).unwrap();
        let segments = MistralForm.prompt(&asked.chat).unwrap();
        segments
            .iter()
            .map(|segment| match segment {
                Segment::Control(word) => *word,
                Segment::Text(text) => text,
            })
            .collect()
    }

    #[test]
    fn tools_settings_and_a_given_thought_stand_as_in_the_finished_prompts() {
        let body = r#"{"reasoning_effort":"low","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","required":["a","b"]}}}],"messages":[{"role":"user","content":"Hi"},{"role":"assistant","reasoning_content":"Small."}]}"#;
        assert_eq!(
            written(body),
            "<s>[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {\"type\": \"object\", \"required\": [\"a\", \"b\"]}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK]Small.[/THINK]"
        );
    }

    #[test]
    fn a_system_message_a_call_and_its_answer_have_their_place() {
        let body = r#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":"U"},{"role":"assistant","content":null,"tool_calls":[{"id":"1","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"1","content":"R"}]}"#;
        assert_eq!(
            written(body),
            "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]U[/INST][TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]R[/TOOL_RESULTS]"
        );
    }

    #[test]
    fn tools_and_settings_stand_also_behind_system_messages_alone() {
        let body = r#"{"reasoning_effort":"low","tools":[1],"messages":[{"role":"system","content":"S"}]}"#;
        assert_eq!(
            written(body),
            "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS][1][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]"
        );
    }

    #[test]
    fn the_next_prompt_begins_like_this_one_up_to_its_opening() {
        let user = r#"{"role":"user","content":"Hi"}"#;
        for effort in ["none", "high"] {
            let chat = |more: &str| {
                let head = format!(r#"{{"tools":[1],"reasoning_effort":"{effort}""#);
                let body = format!(r#"{head},"messages":[{user}{more}]}}"#);
                api::read(body.as_bytes()).unwrap().chat
            };
            let first = MistralForm.prompt(&chat("")).unwrap();
            let kept = first.len() - MistralForm.opening(&chat(""));
            let answer = r#",{"role":"assistant","content":"Yes"},{"role":"user","content":"So"}"#;
            let next = MistralForm.prompt(&chat(answer)).unwrap();
            assert_eq!(first[..kept], next[..kept]);
            assert_eq!(first.len() - kept, if effort == "none" { 3 } else { 0 });
        }
    }

    #[test]
    fn an_answer_without_thinking_begins_behind_an_empty_thought() {
        let none = r#"{"reasoning_effort":"none","messages":[{"role":"user","content":"Hi"}]}"#;
        assert!(written(none).ends_with("[INST]Hi[/INST][THINK] [/THINK]"));
        let low = r#"{"reasoning_effort":"low","messages":[{"role":"user","content":"Hi"}]}"#;
        assert!(written(low).ends_with("[INST]Hi[/INST]"));
        let begun = r#"{"reasoning_effort":"none","messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"He"}]}"#;
        assert!(written(begun).ends_with("[INST]Hi[/INST]He"));
    }

    #[test]
    fn thinking_content_and_calls_are_told_apart() {
        let mut reader = Reading::default();
        let mut parts = Vec::new();
        for (control, word) in [
            (true, "[THINK]"),
            (false, "t"),
            (true, "[/THINK]"),
            (false, "c"),
            (true, "[TOOL_CALLS]"),
            (false, "a"),
            (false, "dd"),
            (true, "[ARGS]"),
            (false, "{}"),
            (true, "[TOOL_CALLS]"),
            (false, "g"),
            (true, "[ARGS]"),
        ] {
            parts.extend(reader.read(match control {
                true => Piece::Control(word),
                false => Piece::Text(word),
            }));
        }
        let wanted = [
            Part::Reasoning("t".into()),
            Part::Content("c".into()),
            Part::Call("add".into()),
            Part::Arguments("{}".into()),
            Part::Call("g".into()),
        ];
        assert_eq!(parts, wanted);
    }
}
