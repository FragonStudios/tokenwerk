mod tools;

use crate::server::chat::{Chat, Form, Message, Part, Piece, Reader, Role, Segment, segments};
use Segment::{Control, Text};
use tools::{CALL, CALLED, Calls};

const START: &str = "<|im_start|>";
const END: &str = "<|im_end|>";
const THINK: &str = "<think>";
const DONE: &str = "</think>";

pub struct QwenForm;

fn instructions(chat: &Chat) -> Result<Option<&'static str>, String> {
    if chat.thinking == Some(false) {
        return Ok(None);
    }
    match chat.effort.as_deref().unwrap_or("xhigh") {
        "none" => Ok(None),
        "medium" => Ok(Some("")),
        "low" => Ok(Some(
            "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
        )),
        "xhigh" => Ok(Some(
            "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
        )),
        _ => Err("reasoning_effort must be none, low, medium or xhigh".into()),
    }
}

fn is_query(message: &Message) -> bool {
    let text = message.content.trim();
    message.role == Role::User
        && (!message.images.is_empty()
            || !text.starts_with("<tool_response>")
            || !text.ends_with("</tool_response>"))
}

fn user(message: &Message, out: &mut Vec<Segment>) -> Result<(), String> {
    let mut body = segments(message)?;
    if let Some(Text(text)) = body.first_mut() {
        text.drain(..text.len() - text.trim_start().len());
    }
    if let Some(Text(text)) = body.last_mut() {
        text.truncate(text.trim_end().len());
    }
    out.push(Text("user\n".into()));
    out.extend(body);
    Ok(())
}

fn history(messages: &[Message], out: &mut Vec<Segment>) -> Result<(), String> {
    let mut pending = 0;
    for group in messages.chunk_by(|a, b| a.role == Role::Tool && b.role == Role::Tool) {
        let message = &group[0];
        out.push(Control(START));
        match message.role {
            Role::User => user(message, out)?,
            Role::Assistant => {
                out.extend([
                    Text("assistant\n".into()),
                    Control(THINK),
                    Text(format!("\n{}\n", message.reasoning.trim())),
                    Control(DONE),
                    Text(format!("\n\n{}", message.content.trim())),
                ]);
                tools::history(message, out)?;
            }
            Role::Tool => {
                if group.len() != pending {
                    return Err("tool responses must match the preceding assistant calls".into());
                }
                out.push(Text("user".into()));
                for response in group {
                    let result = response.content.trim();
                    out.push(Text(format!(
                        "\n<tool_response>\n{result}\n</tool_response>"
                    )));
                }
            }
            Role::System => return Err("system message must come first".into()),
        }
        pending = message.calls.len();
        out.extend([Control(END), Text("\n".into())]);
    }
    Ok(())
}

impl Form for QwenForm {
    fn image_format(&self) -> crate::picture::Format {
        crate::picture::Format::Qwen
    }

    fn controls(&self) -> &'static [&'static str] {
        &[THINK, DONE, CALL, CALLED]
    }

    fn tool_controls(&self) -> &'static [&'static str] {
        &[CALL, CALLED, "<tool_response>", "</tool_response>"]
    }

    fn required(&self) -> &'static [&'static str] {
        &[START, THINK, DONE]
    }

    fn end_of_turn(&self) -> Option<&'static str> {
        Some(END)
    }

    fn prompt(&self, chat: &Chat) -> Result<Vec<Segment>, String> {
        if chat
            .messages
            .iter()
            .any(|m| m.role != Role::Assistant && !m.calls.is_empty())
        {
            return Err("only assistant messages can call tools".into());
        }
        if !chat.messages.iter().any(is_query) {
            return Err("Qwen chat needs a user message".into());
        }
        let thinking = instructions(chat)?;
        let mut messages = chat.messages.as_slice();
        let mut system = thinking.unwrap_or_default().to_owned();
        tools::describe(&chat.tools, &mut system)?;
        if let Some((first, rest)) = messages
            .split_first()
            .filter(|(m, _)| m.role == Role::System)
        {
            let text = first.content.trim();
            if !text.is_empty() && !system.is_empty() {
                system.push_str("\n\n");
            }
            system.push_str(text);
            messages = rest;
        }
        let mut out = Vec::new();
        if !system.is_empty() {
            out.extend([
                Control(START),
                Text(format!("system\n{system}")),
                Control(END),
                Text("\n".into()),
            ]);
        }
        history(messages, &mut out)?;
        out.extend([Control(START), Text("assistant\n".into()), Control(THINK)]);
        if thinking.is_some() {
            out.push(Text("\n".into()));
        } else {
            out.extend([Text("\n\n".into()), Control(DONE), Text("\n\n".into())]);
        }
        Ok(out)
    }

    fn reader(&self, chat: &Chat) -> Box<dyn Reader> {
        Box::new(Reply {
            thinking: instructions(chat).is_ok_and(|v| v.is_some()),
            skip_newlines: false,
            calls: Calls::new(&chat.tools),
        })
    }
}

struct Reply {
    thinking: bool,
    skip_newlines: bool,
    calls: Calls,
}

impl Reply {
    fn content(&mut self, text: &str) -> Vec<Part> {
        let text = if self.skip_newlines {
            text.trim_start_matches(['\r', '\n'])
        } else {
            text
        };
        if text.is_empty() {
            return Vec::new();
        }
        self.skip_newlines = false;
        vec![Part::Content(text.into())]
    }
}

impl Reader for Reply {
    fn read(&mut self, piece: Piece) -> Vec<Part> {
        if let Some(parts) = self.calls.read(&piece) {
            self.skip_newlines = matches!(parts.first(), Some(Part::Call(_)));
            return parts;
        }
        match piece {
            Piece::Control(word @ (THINK | DONE)) => {
                self.thinking = word == THINK;
                self.skip_newlines = word == DONE;
                Vec::new()
            }
            Piece::Text(text) | Piece::Control(text) if self.thinking => {
                vec![Part::Reasoning(text.into())]
            }
            Piece::Control(CALL) if self.calls.begin() => Vec::new(),
            Piece::Text(text) | Piece::Control(text) => self.content(text),
        }
    }

    fn end(&mut self) -> Vec<Part> {
        self.calls.end()
    }
}
