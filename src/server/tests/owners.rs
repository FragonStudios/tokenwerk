use super::*;

const BODY: &str = r#"{"messages":[{"role":"user","content":"hi"}]}"#;

fn kept(address: SocketAddr, headers: &str) -> String {
    let text = answer(post_with(address, headers, BODY));
    assert!(text.starts_with("HTTP/1.1 200"), "{text}");
    let (_, rest) = text.split_once("\"cached_tokens\":").unwrap();
    rest.split('}').next().unwrap().into()
}

#[test]
fn the_owner_comes_from_one_header_and_counts_as_a_whole() {
    let (address, log) = start();
    let asked = [
        ("X-Tokenwerk-Owner: a\r\n", "0"),
        ("x-tokenwerk-owner:  a \r\n", "1"),
        ("X-Tokenwerk-Owner: ab\r\n", "0"),
        ("X-Tokenwerk-Owner: A\r\n", "0"),
        ("X-Tokenwerk-Owner: a b\r\n", "0"),
        ("X-Tokenwerk-Owner: a\r\n", "2"),
    ];
    for (headers, count) in asked {
        assert_eq!(kept(address, headers), count, "{headers}");
    }
    for headers in [
        "",
        "X-Tokenwerk-Owner:\r\n",
        "X-Tokenwerk-Owner:  \r\n",
        "X-Other: b\nX-Tokenwerk-Owner: a\r\n",
        "X-Tokenwerk-Owner : a\r\n",
    ] {
        assert_eq!(kept(address, headers), "0", "{headers}");
        assert!(log.lock().unwrap().owners.last().unwrap().is_none());
    }
}

#[test]
fn two_owners_or_an_owner_of_other_letters_are_refused_and_not_shown() {
    let (address, log) = start();
    for headers in [
        "X-Tokenwerk-Owner: secret\r\nx-tokenwerk-owner: secret\r\n",
        "X-Tokenwerk-Owner: \r\nX-Tokenwerk-Owner: secret\r\n",
        "X-Tokenwerk-Owner: secret\u{e9}\r\n",
        "X-Tokenwerk-Owner: secret\nb\r\n",
        "X-Tokenwerk-Owner: secret\tb\r\n",
        "X-Tokenwerk-Owner: secret\r\n b\r\n",
        " X-Tokenwerk-Owner: secret\r\n",
        "X-Tokenwerk-Owner: secret\r\n\tb: c\r\n",
        "X-Tokenwerk-Owner: secret\u{a0}\r\n",
        "X-Tokenwerk-Owner: \u{3000}\r\n",
        "X-Tokenwerk-Owner: secret\u{b}\r\n",
    ] {
        let text = answer(post_with(address, headers, BODY));
        assert!(text.starts_with("HTTP/1.1 400"), "{text}");
        assert!(!text.contains("secret"));
    }
    assert!(log.lock().unwrap().prompts.is_empty());
}

#[test]
fn a_stream_tells_how_much_was_kept() {
    let (address, _) = start();
    let body = r#"{"messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}"#;
    let owner = "X-Tokenwerk-Owner: a\r\n";
    for count in 0..2 {
        let text = answer(post_with(address, owner, body));
        let told = format!("\"prompt_tokens_details\":{{\"cached_tokens\":{count}}}");
        assert!(text.contains(&told), "{text}");
    }
}

#[test]
fn a_server_without_work_still_looks_after_what_it_keeps() {
    let (address, log) = start();
    std::thread::sleep(Duration::from_millis(400));
    let tidied = log.lock().unwrap().tidied;
    assert!((3..=40).contains(&tidied), "{tidied}");
    assert_eq!(kept(address, ""), "0");
}
