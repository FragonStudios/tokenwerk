use super::chat::{Call, Chat, Image, Message, Role};
use crate::picture;
use serde_json::{Value, json};

#[derive(Debug)]
pub struct Asked {
    pub(super) _body: Option<super::Reservation>,
    _images: Option<super::Reservation>,
    pub chat: Chat,
    pub stream: bool,
    pub usage: bool,
    pub most: Option<usize>,
    pub stops: Vec<String>,
}

fn text_of(content: &Value) -> Result<String, String> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(text) => Ok(text.clone()),
        Value::Array(parts) => parts
            .iter()
            .map(|part| {
                part["text"]
                    .as_str()
                    .filter(|_| part["type"] == "text")
                    .ok_or_else(|| "only text content is supported".to_string())
            })
            .collect(),
        _ => Err("content is a text or a list of parts".into()),
    }
}

fn content_of(
    content: &Value,
    role: Role,
    format: Option<picture::Format>,
) -> Result<(String, Vec<Image>), String> {
    let Some(parts) = content.as_array() else {
        return Ok((text_of(content)?, Vec::new()));
    };
    if !parts.iter().any(|part| part["type"] == "image_url") {
        return Ok((text_of(content)?, Vec::new()));
    }
    if role != Role::User {
        return Err("images are only supported in user messages".into());
    }
    let mut text = String::new();
    let mut images = Vec::new();
    for part in parts {
        match part["type"].as_str() {
            Some("text") => {
                let part_text = part["text"].as_str().ok_or("text content needs text")?;
                text.push_str(part_text);
            }
            Some("image_url") => {
                let url = part["image_url"]["url"]
                    .as_str()
                    .ok_or("image_url needs a URL")?;
                let prepared = picture::from_data_url(
                    url,
                    format.ok_or("images are disabled or unavailable")?,
                )?;
                images.push(Image {
                    at: text.len(),
                    picture: prepared.into(),
                });
            }
            _ => return Err("only text and image content is supported".into()),
        }
    }
    Ok((text, images))
}

fn call(value: &Value) -> Result<Call, String> {
    let function = &value["function"];
    let name = function["name"]
        .as_str()
        .ok_or("a tool call needs function.name")?;
    let arguments = match &function["arguments"] {
        Value::String(text) => text.clone(),
        Value::Null => "{}".into(),
        other => other.to_string(),
    };
    Ok(Call {
        name: name.into(),
        arguments,
    })
}

fn message(value: &Value, format: Option<picture::Format>) -> Result<Message, String> {
    let role = match value["role"].as_str() {
        Some("system" | "developer") => Role::System,
        Some("user") => Role::User,
        Some("assistant") => Role::Assistant,
        Some("tool") => Role::Tool,
        _ => return Err("a message needs the role system, user, assistant or tool".into()),
    };
    let calls = value["tool_calls"].as_array();
    let reasoning = value["reasoning_content"]
        .as_str()
        .or(value["reasoning"].as_str());
    let (content, images) = content_of(&value["content"], role, format)?;
    Ok(Message {
        role,
        content,
        images,
        reasoning: reasoning.unwrap_or_default().into(),
        calls: calls
            .into_iter()
            .flatten()
            .map(call)
            .collect::<Result<_, _>>()?,
    })
}

#[derive(Debug)]
pub struct ReadError(pub u16, pub String);

impl From<String> for ReadError {
    fn from(message: String) -> Self {
        Self(400, message)
    }
}

impl From<&str> for ReadError {
    fn from(message: &str) -> Self {
        Self(400, message.into())
    }
}

fn reserve_images(
    messages: &[Value],
    images: bool,
    bytes: usize,
) -> Result<Option<super::Reservation>, ReadError> {
    static ACTIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let parts = messages
        .iter()
        .filter_map(|m| m["content"].as_array())
        .flatten();
    let mut count = 0;
    let mut other = bytes;
    for part in parts.filter(|p| p["type"] == "image_url") {
        count += 1;
        if let Some(url) = part["image_url"]["url"].as_str() {
            other = other.saturating_sub(url.len());
        }
    }
    if other > super::http::MOST_BODY {
        return Err(ReadError(
            413,
            "the body without image data is too large".into(),
        ));
    }
    Ok(match count {
        0 => None,
        _ if !images => return Err("images are disabled or unavailable".into()),
        1..=4 => Some(
            super::Reservation::take(&ACTIVE, count, crate::picture::ACTIVE_IMAGES)
                .ok_or_else(|| ReadError(503, "too many images in progress".into()))?,
        ),
        _ => return Err("at most four images per request".into()),
    })
}

#[cfg(test)]
pub fn read(body: &[u8], images: bool) -> Result<Asked, ReadError> {
    read_for(body, images.then_some(picture::Format::Mistral))
}

pub fn read_for(body: &[u8], format: Option<picture::Format>) -> Result<Asked, ReadError> {
    let value: Value = serde_json::from_slice(body).map_err(|e| format!("not JSON: {e}"))?;
    let messages = value["messages"]
        .as_array()
        .filter(|list| !list.is_empty())
        .ok_or("messages is a list with at least one message")?;
    let reservation = reserve_images(messages, format.is_some(), body.len())?;
    let kwargs = &value["chat_template_kwargs"];
    let effort = value["reasoning_effort"]
        .as_str()
        .or(kwargs["reasoning_effort"].as_str());
    let thinking = kwargs["enable_thinking"]
        .as_bool()
        .or(kwargs["thinking"].as_bool());
    let tools = match value["tool_choice"].as_str() {
        Some("none") => Vec::new(),
        _ => value["tools"].as_array().cloned().unwrap_or_default(),
    };
    let most = ["max_completion_tokens", "max_tokens"]
        .iter()
        .map(|key| &value[*key])
        .find(|v| !v.is_null());
    let most = match most {
        None => None,
        Some(v) => Some(
            v.as_u64()
                .filter(|&n| n > 0)
                .ok_or("max_tokens is a number above zero")? as usize,
        ),
    };
    let stops = match &value["stop"] {
        Value::String(word) => vec![word.clone()],
        Value::Array(words) => words
            .iter()
            .filter_map(|w| w.as_str().map(String::from))
            .collect(),
        _ => Vec::new(),
    };
    Ok(Asked {
        _body: None,
        _images: reservation,
        chat: Chat {
            messages: messages
                .iter()
                .map(|m| message(m, format))
                .collect::<Result<_, _>>()?,
            tools,
            effort: effort.map(String::from),
            thinking,
        },
        stream: value["stream"] == true,
        usage: value["stream_options"]["include_usage"] == true,
        most,
        stops: stops.into_iter().filter(|w| !w.is_empty()).collect(),
    })
}

pub fn error(status: u16, message: &str) -> String {
    let kind = if status < 500 {
        "invalid_request_error"
    } else {
        "server_error"
    };
    let code = message
        .contains("context length")
        .then_some("context_length_exceeded");
    json!({"error": {"message": message, "type": kind, "param": null, "code": code}}).to_string()
}

pub fn usage((prompt, kept): (usize, usize), completion: usize) -> Value {
    json!({"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion, "prompt_tokens_details": {"cached_tokens": kept}})
}

pub struct Header {
    pub id: String,
    pub created: u64,
    pub model: String,
}

impl Header {
    pub fn chunk(&self, delta: Value, finish: Option<&str>, usage: bool) -> String {
        let choices =
            json!([{"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish}]);
        let mut chunk = self.object("chat.completion.chunk", choices);
        if usage {
            chunk["usage"] = Value::Null;
        }
        chunk.to_string()
    }

    pub fn usage_chunk(&self, prompt: (usize, usize), completion: usize) -> String {
        let mut chunk = self.object("chat.completion.chunk", json!([]));
        chunk["usage"] = usage(prompt, completion);
        chunk.to_string()
    }

    pub fn answer(
        &self,
        message: Value,
        finish: &str,
        prompt: (usize, usize),
        completion: usize,
    ) -> String {
        let choices =
            json!([{"index": 0, "message": message, "logprobs": null, "finish_reason": finish}]);
        let mut answer = self.object("chat.completion", choices);
        answer["usage"] = usage(prompt, completion);
        answer.to_string()
    }

    fn object(&self, object: &str, choices: Value) -> Value {
        json!({"id": self.id, "object": object, "created": self.created, "model": self.model, "choices": choices})
    }
}
