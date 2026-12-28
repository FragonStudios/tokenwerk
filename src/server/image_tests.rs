use super::api;
use super::chat::{Form, Segment};
use super::work::encode;
use crate::models::mistral5::chat::MistralForm;
use crate::picture::{IMG, IMG_BREAK, IMG_END};
use base64::Engine as _;
use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use serde_json::{Value, json};
use std::io::{Cursor, ErrorKind};
use std::net::TcpListener;
use tokenizers::{AddedToken, Tokenizer};

fn tokenizer() -> Tokenizer {
    let mut tok = super::tests::tokenizer();
    let controls = [
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[THINK]",
        "[/THINK]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "[TOOL_CALLS]",
        "[ARGS]",
        IMG,
        IMG_BREAK,
        IMG_END,
    ];
    tok.add_special_tokens(&controls.map(|word| AddedToken::from(word, true)));
    tok
}

fn data_url(width: u32, height: u32) -> String {
    let source = DynamicImage::ImageRgb8(RgbImage::from_pixel(width, height, Rgb([20, 40, 60])));
    let mut bytes = Cursor::new(Vec::new());
    source.write_to(&mut bytes, ImageFormat::Png).unwrap();
    let encoded = base64::engine::general_purpose::STANDARD.encode(bytes.into_inner());
    format!("data:image/png;base64,{encoded}")
}

fn read(body: Value) -> api::Asked {
    api::read(&serde_json::to_vec(&body).unwrap(), true).unwrap()
}

fn image_body(url: &str) -> Value {
    json!({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":url}}]}]})
}

#[test]
fn two_images_keep_their_own_offsets_after_unicode_text() {
    let url = data_url(56, 28);
    let image = json!({"type":"image_url","image_url":{"url":url}});
    let asked = read(
        json!({"messages":[{"role":"user","content":[{"type":"text","text":"Grüße"},image,image]}]}),
    );
    let speaker =
        super::work::Speaker::new(true, tokenizer(), Box::new(MistralForm), vec![0]).unwrap();
    let (prompt, _) = speaker.prepare(&asked, 512).unwrap();
    assert_eq!(prompt.images.len(), 2);
    let first = prompt.images[0].start;
    assert_eq!(prompt.images[1].start, first + 3);
    assert_eq!(
        prompt.words[first],
        speaker.tokenizer.token_to_id(IMG).unwrap()
    );
    assert_eq!(
        prompt.words[first + 5],
        speaker.tokenizer.token_to_id(IMG_END).unwrap()
    );
}

#[test]
fn qwen_places_adjacent_images_after_unicode_between_vision_markers() {
    use crate::models::hybrid::chat::QwenForm;
    use crate::picture::qwen::{END, PAD, START};
    let mut tok = super::tests::tokenizer();
    let controls = [
        START,
        PAD,
        END,
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
    ];
    tok.add_special_tokens(&controls.map(|word| AddedToken::from(word, true)));
    let speaker = super::work::Speaker::new(true, tok, Box::new(QwenForm), vec![0]).unwrap();
    let image = image_body(&data_url(16, 16))["messages"][0]["content"][0].clone();
    let body = serde_json::to_vec(&json!({"messages":[{"role":"user","content":[{"type":"text","text":"Grüße"},image,image]}]})).unwrap();
    assert!(api::read_for(&body, None).is_err());
    let asked = api::read_for(&body, speaker.image_format()).unwrap();
    let (prompt, _) = speaker.prepare(&asked, 512).unwrap();
    let first = prompt.images[0].start;
    assert_eq!(prompt.images[1].start, first + 66);
    let id = |s| speaker.tokenizer.token_to_id(s).unwrap();
    for start in [first, first + 66] {
        assert_eq!(prompt.words[start], id(START));
        assert_eq!(prompt.words[start + 1..start + 65], [id(PAD); 64]);
        assert_eq!(prompt.words[start + 65], id(END));
    }
}

#[test]
fn image_limits_apply_before_decoding() {
    let bad = image_body("invalid");
    let bytes = serde_json::to_vec(&bad).unwrap();
    assert!(api::read(&bytes, false).unwrap_err().1.contains("disabled"));
    let many = json!({"messages":vec![bad["messages"][0].clone();5]});
    assert!(
        api::read(&serde_json::to_vec(&many).unwrap(), true)
            .unwrap_err()
            .1
            .contains("four")
    );
}

#[test]
fn enabling_images_keeps_the_text_limit() {
    let bad = image_body("invalid");
    let mut bytes = serde_json::to_vec(&bad).unwrap();
    bytes.resize(super::http::MOST_BODY + 8, b' ');
    assert_eq!(api::read(&bytes, true).unwrap_err().0, 413);
}

#[test]
fn reservations_are_released_on_drop() {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let held = super::Reservation::take(&N, 4, 5).unwrap();
    assert!(super::Reservation::take(&N, 2, 5).is_none());
    drop(held);
    assert!(super::Reservation::take(&N, 5, 5).is_some());
}

#[test]
fn data_images_become_tokenizer_controls() {
    let url = data_url(56, 56);
    let body = json!({"messages":[{"role":"user","content":[
        {"type":"text","text":"before"},
        {"type":"image_url","image_url":{"url":url}},
        {"type":"text","text":"after"}
    ]}]});
    let asked = read(body);
    assert_eq!(asked.chat.messages[0].content, "beforeafter");
    assert_eq!(asked.chat.messages[0].images.len(), 1);
    assert_eq!(asked.chat.messages[0].images[0].at, 6);
    let segments = MistralForm.prompt(&asked.chat).unwrap();
    let controls: Vec<&str> = segments
        .iter()
        .filter_map(|segment| match segment {
            Segment::Control(word) => Some(*word),
            Segment::Text(_) => None,
        })
        .collect();
    let at = controls.iter().position(|word| *word == IMG).unwrap();
    assert_eq!(
        &controls[at..at + 6],
        &[IMG, IMG, IMG_BREAK, IMG, IMG, IMG_END]
    );
    let tok = tokenizer();
    let ids = encode(&tok, &segments, &mut Vec::new()).unwrap();
    let wanted = [
        tok.token_to_id(IMG).unwrap(),
        tok.token_to_id(IMG).unwrap(),
        tok.token_to_id(IMG_BREAK).unwrap(),
        tok.token_to_id(IMG).unwrap(),
        tok.token_to_id(IMG).unwrap(),
        tok.token_to_id(IMG_END).unwrap(),
    ];
    assert!(ids.windows(wanted.len()).any(|window| window == wanted));
}

#[test]
fn internet_image_urls_are_request_errors_without_fetching() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let local = format!("http://{}/image.png", listener.local_addr().unwrap());
    for url in [
        local.as_str(),
        "https://example.com/image.png",
        "http://example.com/image.png",
    ] {
        let body = serde_json::to_vec(&image_body(url)).unwrap();
        let api::ReadError(status, error) = api::read(&body, true).unwrap_err();
        assert_eq!(status, 400);
        assert!(error.contains("data image"), "{error}");
    }
    assert!(matches!(
        listener.accept(),
        Err(error) if error.kind() == ErrorKind::WouldBlock
    ));
}

#[test]
fn text_only_requests_keep_their_token_sequence() {
    let body = json!({"messages":[{"role":"user","content":[
        {"type":"text","text":"a"},
        {"type":"text","text":"b"}
    ]}]});
    let asked = read(body);
    assert!(asked.chat.messages[0].images.is_empty());
    let segments = MistralForm.prompt(&asked.chat).unwrap();
    let old = vec![
        Segment::Control("<s>"),
        Segment::Control("[MODEL_SETTINGS]"),
        Segment::Text("{\"reasoning_effort\": \"high\"}".into()),
        Segment::Control("[/MODEL_SETTINGS]"),
        Segment::Control("[INST]"),
        Segment::Text("ab".into()),
        Segment::Control("[/INST]"),
    ];
    let tok = tokenizer();
    assert_eq!(
        encode(&tok, &segments, &mut Vec::new()).unwrap(),
        encode(&tok, &old, &mut Vec::new()).unwrap()
    );
}

#[test]
fn a_literal_image_marker_stays_text() {
    let asked = read(json!({"messages":[{"role":"user","content":"literal [IMG]"}]}));
    assert!(asked.chat.messages[0].images.is_empty());
    let segments = MistralForm.prompt(&asked.chat).unwrap();
    let tok = tokenizer();
    let ids = encode(&tok, &segments, &mut Vec::new()).unwrap();
    assert!(!ids.contains(&tok.token_to_id(IMG).unwrap()));
}
