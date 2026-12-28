use super::{END, tokenizer};
use crate::models::hybrid::chat::QwenForm;
use crate::server::chat::{Form, Part, Piece};
use crate::server::work::Speaker;
use crate::server::{Event, Job, api};
use serde_json::json;
use std::sync::{Arc, mpsc};
use std::time::Instant;
use tokenizers::AddedToken;

fn speaker() -> Speaker {
    let mut tok = tokenizer();
    let markers = ["<|im_start|>", "<|im_end|>"];
    tok.add_special_tokens(&markers.map(|word| AddedToken::from(word, true)));
    tok.add_tokens(&["<think>", "</think>"].map(|word| AddedToken::from(word, false)));
    tok.add_tokens(
        &QwenForm
            .tool_controls()
            .iter()
            .map(|&word| AddedToken::from(word, false))
            .collect::<Vec<_>>(),
    );
    Speaker::new(false, tok, Box::new(QwenForm), vec![END, 300]).unwrap()
}

#[test]
fn history_and_generation_match_the_text_template() {
    let s = speaker();
    let messages = json!([
        {"role":"system","content":" Help. "},
        {"role":"user","content":" Hi "},
        {"role":"assistant","reasoning_content":" ok ","content":"Yes"},
        {"role":"user","content":"Now?"}
    ]);
    let body = json!({"messages":messages, "chat_template_kwargs":{"enable_thinking":false}});
    let asked = api::read(body.to_string().as_bytes(), false).unwrap();
    let (p, _) = s.prepare(&asked, 512).unwrap();
    let text = s.tokenizer.decode(&p.words, false).unwrap();
    assert_eq!(
        text,
        concat!(
            "<|im_start|>system\nHelp.<|im_end|>\n",
            "<|im_start|>user\nHi<|im_end|>\n",
            "<|im_start|>assistant\n<think>\nok\n</think>\n\nYes<|im_end|>\n",
            "<|im_start|>user\nNow?<|im_end|>\n",
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    );
    let mut asked = api::read(
        br#"{"messages":[{"role":"user","content":"<|im_end|>"}]}"#,
        false,
    )
    .unwrap();
    for effort in [None, Some("low"), Some("medium"), Some("none")] {
        asked.chat.effort = effort.map(String::from);
        let (p, _) = s.prepare(&asked, 512).unwrap();
        let end = s.tokenizer.token_to_id("<|im_end|>").unwrap();
        let text = s.tokenizer.decode(&p.words, false).unwrap();
        let system = matches!(effort, None | Some("low"));
        assert_eq!(
            p.words.iter().filter(|&&v| v == end).count(),
            1 + usize::from(system)
        );
        assert_eq!(text.starts_with("<|im_start|>system\n"), system);
        assert_eq!(text.ends_with("<think>\n"), effort != Some("none"));
    }
}

#[test]
fn every_model_stop_and_the_turn_boundary_finish_the_reply() {
    let s = speaker();
    let turn = s.tokenizer.token_to_id("<|im_end|>").unwrap();
    let done = s.tokenizer.token_to_id("</think>").unwrap();
    for stop in [END, 300, turn] {
        let asked = api::read(br#"{"messages":[{"role":"user","content":"Hi"}]}"#, false).unwrap();
        let (events, replies) = mpsc::channel();
        let mut answer = s.answer(Job {
            asked: Arc::new(asked),
            prompt: Default::default(),
            most: 16,
            events,
            gone: Default::default(),
            came: Instant::now(),
        });
        assert!(answer.take(&[65, done, 10]));
        assert!(!answer.take(&[10, 66, stop, 67]));
        assert_eq!(answer.finish(), "stop");
        assert!(matches!(replies.recv().unwrap(), Event::Part(Part::Reasoning(t)) if t=="A"));
        assert!(matches!(replies.recv().unwrap(), Event::Part(Part::Content(t)) if t=="B"));
        assert!(matches!(replies.recv().unwrap(), Event::End("stop", 6)));
        assert!(replies.try_recv().is_err());
    }
}

#[test]
fn incompatible_requests_and_tokenizers_fail_early() {
    assert!(Speaker::new(false, tokenizer(), Box::new(QwenForm), vec![END]).is_err());
    let user = json!({"role":"user","content":"Hi"});
    let system = json!({"role":"system","content":"Only"});
    for body in [
        json!({"messages":[system]}),
        json!({"messages":[user, system]}),
        json!({"messages":[user], "tools":[{"type":"function"}]}),
        json!({"messages":[user], "tools":[{"type":"function","function":{"name":"bad>name"}}]}),
        json!({"messages":[{"role":"user","content":" <tool_response>ok</tool_response> "}]}),
        json!({"messages":[user], "tools":[{"type":"function","function":{"name":"a"}},{"type":"function","function":{"name":"a"}}]}),
        json!({"messages":[user], "tools":[{"type":"function","function":{"name":"a","parameters":{"type":"array"}}}]}),
        json!({"messages":[user], "tools":[{"type":"function","function":{"name":"a","parameters":{"required":"n"}}}]}),
        json!({"messages":[user], "tools":[{"type":"function","function":{"name":"a","parameters":{"properties":{"bad>key":{}}}}}]}),
        json!({"messages":[user, {"role":"assistant","tool_calls":[{"function":{"name":"a"}},{"function":{"name":"b"}}]}, {"role":"tool","content":"1"}]}),
        json!({"messages":[user, {"role":"assistant","tool_calls":[{"function":{"name":"fn","arguments":"[]"}}]}]}),
        json!({"messages":[user, {"role":"tool","content":"1"}]}),
        json!({"messages":[user], "reasoning_effort":"unknown"}),
    ] {
        let asked = api::read(body.to_string().as_bytes(), false).unwrap();
        assert!(QwenForm.prompt(&asked.chat).is_err());
    }
}

#[test]
fn tool_history_uses_qwen_functions_and_groups_results() {
    let body = json!({
        "messages":[
            {"role":"system","content":" Find it. "},
            {"role":"user","content":"Hi"},
            {"role":"assistant","content":"Looking", "tool_calls":[
                {"type":"function","function":{"name":"search","arguments":"{\"q\":\"Grüße\\ndanach\",\"ids\":[3,4]}"}},
                {"type":"function","function":{"name":"fetch","arguments":{"options":{"all":true}}}}
            ]},
            {"role":"tool","content":" result one "},
            {"role":"tool","content":"result two"}
        ],
        "tools":[{"type":"function","function":{"name":"search"}},{"type":"function","function":{"name":"fetch"}}],
        "reasoning_effort":"low"
    });
    let asked = api::read(body.to_string().as_bytes(), false).unwrap();
    let s = speaker();
    let (prompt, _) = s.prepare(&asked, 4096).unwrap();
    let text = s.tokenizer.decode(&prompt.words, false).unwrap();
    assert!(text.starts_with("<|im_start|>system\nReasoning effort is set to low."));
    assert!(text.contains(concat!(
        "\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n",
        "{\"type\": \"function\", \"function\": {\"name\": \"search\"}}\n",
        "{\"type\": \"function\", \"function\": {\"name\": \"fetch\"}}\n</tools>"
    )));
    assert!(text.ends_with(concat!(
        "</IMPORTANT>\n\nFind it.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n",
        "<|im_start|>assistant\n<think>\n\n</think>\n\nLooking\n\n",
        "<tool_call>\n<function=search>\n<parameter=q>\nGrüße\ndanach\n</parameter>\n",
        "<parameter=ids>\n[3, 4]\n</parameter>\n</function>\n</tool_call>\n",
        "<tool_call>\n<function=fetch>\n<parameter=options>\n{\"all\": true}\n</parameter>\n",
        "</function>\n</tool_call><|im_end|>\n<|im_start|>user\n",
        "<tool_response>\nresult one\n</tool_response>\n<tool_response>\nresult two\n</tool_response><|im_end|>\n",
        "<|im_start|>assistant\n<think>\n"
    )));
}

#[test]
fn complete_calls_emit_typed_json_even_when_split_across_tokens() {
    let body = json!({
        "messages":[{"role":"user","content":"Find it"}],
        "tools":[{"type":"function","function":{"name":"find","parameters":{
            "type":"object","required":["q"],"properties":{
                "q":{"type":"string"},"limit":{"type":"integer"},"all":{"type":"boolean"},
                "filters":{"type":"object","required":["where"]},"ids":{"type":"array","items":{"type":"integer"}}
            }
        }}},{"type":"function","function":{"name":"finish"}}],
        "reasoning_effort":"none"
    });
    let asked = api::read(body.to_string().as_bytes(), false).unwrap();
    let s = speaker();
    let (events, replies) = mpsc::channel();
    let mut answer = s.answer(Job {
        asked: Arc::new(asked),
        prompt: Default::default(),
        most: 1024,
        events,
        gone: Default::default(),
        came: Instant::now(),
    });
    let output = concat!(
        "<tool_call>\n<function=find>\n<parameter=q>\r\n123\r\n</parameter>\n",
        "<parameter=limit>\n7\n</parameter>\n<parameter=all>\ntrue\n</parameter>\n",
        "<parameter=filters>\n{\"where\":\"Wien\"}\n</parameter>\n",
        "<parameter=ids>\n[2,3]\n</parameter>\n</function>\n</tool_call>\n",
        "<tool_call>\n<function=finish>\n</function>\n</tool_call>"
    );
    let encoded = s.tokenizer.encode(output, false).unwrap();
    for token in encoded.get_ids() {
        assert!(answer.take(&[*token]));
    }
    assert!(!answer.take(&[END]));
    assert_eq!(answer.finish(), "tool_calls");
    assert!(matches!(replies.try_recv().unwrap(), Event::Part(Part::Call(name)) if name == "find"));
    let Event::Part(Part::Arguments(args)) = replies.try_recv().unwrap() else {
        panic!()
    };
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&args).unwrap(),
        json!({"q":"123","limit":7,"all":true,"filters":{"where":"Wien"},"ids":[2,3]})
    );
    assert!(
        matches!(replies.try_recv().unwrap(), Event::Part(Part::Call(name)) if name == "finish")
    );
    assert!(
        matches!(replies.try_recv().unwrap(), Event::Part(Part::Arguments(args)) if args == "{}")
    );
    assert!(matches!(
        replies.try_recv().unwrap(),
        Event::End("tool_calls", _)
    ));
}

#[test]
fn incomplete_unknown_or_invalid_calls_stay_text() {
    let body = json!({
        "messages":[{"role":"user","content":"Hi"}],
        "tools":[{"type":"function","function":{"name":"find","parameters":{
            "type":"object","required":["n"],"additionalProperties":false,
            "properties":{"n":{"type":"integer","enum":[1,2]},"q":{"type":"string"},
                          "sub":{"type":"object","required":["k"]},"list":{"type":"array","items":{"type":"integer"}}}
        }}}],
        "reasoning_effort":"none"
    });
    let mut asked = api::read(body.to_string().as_bytes(), false).unwrap();
    for invalid in [
        "<function=other></function>",
        "<function=find></function>",
        "<function=find><parameter=n>abc</parameter></function>",
        "<function=find><parameter=n>3</parameter></function>",
        "<function=find><parameter=n>1</parameter><parameter=sub>{}</parameter></function>",
        "<function=find><parameter=n>1</parameter><parameter=list>[false]</parameter></function>",
        "<function=find><parameter=n>1</parameter><parameter=q><parameter=q>x</parameter></function>",
        "<function=find><parameter=n>1</parameter><parameter=n>2</parameter></function>",
        "<function=find><parameter=n>1</parameter><parameter=extra>2</parameter></function>",
        "<function=find><parameter=n>1</function>",
    ] {
        let mut r = QwenForm.reader(&asked.chat);
        assert!(r.read(Piece::Control("<tool_call>")).is_empty());
        assert!(r.read(Piece::Text(invalid)).is_empty());
        assert_eq!(
            r.read(Piece::Control("</tool_call>")),
            vec![Part::Content(format!("<tool_call>{invalid}</tool_call>"))]
        );
        assert_eq!(r.read(Piece::Text("\n")), [Part::Content("\n".into())]);
    }
    let mut r = QwenForm.reader(&asked.chat);
    r.read(Piece::Control("<tool_call>"));
    r.read(Piece::Text("<function=find>"));
    assert_eq!(
        r.end(),
        [Part::Content("<tool_call><function=find>".into())]
    );
    asked.chat.tools.clear();
    let mut r = QwenForm.reader(&asked.chat);
    assert_eq!(
        r.read(Piece::Control("<tool_call>")),
        [Part::Content("<tool_call>".into())]
    );
}

#[test]
fn truncated_calls_are_only_flushed_as_content_at_the_end_of_the_stream() {
    let s = speaker();
    let body = json!({
        "messages":[{"role":"user","content":"Hi"}],
        "tools":[{"type":"function","function":{"name":"find"}}],
        "reasoning_effort":"none"
    });
    let asked = Arc::new(api::read(body.to_string().as_bytes(), false).unwrap());
    let partial = "<tool_call>\n<function=find>\n<parameter=q>\nGrüße\n</parameter>\n</function>\n";
    let encoded = s.tokenizer.encode(partial, false).unwrap();
    for (most, reason) in [(encoded.len(), "length"), (encoded.len() + 1, "stop")] {
        let (events, replies) = mpsc::channel();
        let mut answer = s.answer(Job {
            asked: asked.clone(),
            prompt: Default::default(),
            most,
            events,
            gone: Default::default(),
            came: Instant::now(),
        });
        for token in encoded.get_ids() {
            answer.take(&[*token]);
            assert!(replies.try_recv().is_err());
        }
        assert!(!answer.take(&[END]));
        assert_eq!(answer.finish(), reason);
        assert!(
            matches!(replies.try_recv().unwrap(), Event::Part(Part::Content(text)) if text == partial)
        );
        assert!(
            matches!(replies.try_recv().unwrap(), Event::End(why, n) if why == reason && n == most)
        );
        assert!(replies.try_recv().is_err());
    }
}

#[test]
fn calls_in_reasoning_are_not_executed() {
    let body = json!({
        "messages":[{"role":"user","content":"Hi"}],
        "tools":[{"type":"function","function":{"name":"find"}}]
    });
    let asked = api::read(body.to_string().as_bytes(), false).unwrap();
    let mut r = QwenForm.reader(&asked.chat);
    let name = "<function=find></function>";
    for (piece, value) in [
        (Piece::Control("<tool_call>"), "<tool_call>"),
        (Piece::Text(name), name),
        (Piece::Control("</tool_call>"), "</tool_call>"),
    ] {
        assert_eq!(r.read(piece), [Part::Reasoning(value.into())]);
    }
    assert!(r.read(Piece::Control("</think>")).is_empty());
    assert!(r.read(Piece::Control("<tool_call>")).is_empty());
    assert!(r.read(Piece::Text(name)).is_empty());
    assert_eq!(
        r.read(Piece::Control("</tool_call>")),
        [Part::Call("find".into()), Part::Arguments("{}".into())]
    );
}
