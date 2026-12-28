use super::tiny_model;
use crate::device::Res;
use crate::models::Model;
use crate::rounds::{Guessing, Offer, read};
use crate::setting::Reading;

fn serial(m: &mut dyn Model, prompt: &[u32]) -> Res<[u32; 8]> {
    m.begin(0)?;
    let mut out = [0; 8];
    out[0] = read(m, prompt)?;
    for i in 1..out.len() {
        m.forward(&out[i - 1..i], prompt.len() + i - 1)?;
        out[i] = m.greedy_after(1)?;
    }
    Ok(out)
}

fn proposal(m: &mut dyn Model, token: u32, pos: usize) -> Res<(u32, f32)> {
    let (id, p) = m.guess(token, pos)?.ok_or("missing MTP prediction")?;
    assert!(id < 128 && p > 0.0 && p <= 1.0);
    Ok((id, p))
}

#[test]
#[ignore = "requires CUDA"]
fn hybrid_mtp_commits_only_verified_tokens_and_keeps_predicting() -> Res<()> {
    let words: Vec<_> = (0..23).map(|i| (i * 7 + 1) % 127).collect();
    let at = words.len();
    let expected = {
        let mut plain = tiny_model("serial", false, 1)?;
        assert_eq!(plain.most_guesses(at), 0);
        assert!(plain.tune(1, Reading::Exact).is_err());
        plain.turn("read_tokens", 16)?;
        serial(plain.as_mut(), &words)?
    };
    let mut model = tiny_model("verify", true, 1)?;
    let m = model.as_mut();
    assert_eq!(m.most_guesses(at), 1);
    assert_eq!(m.most_guesses(127), 0);
    assert!(m.tune(2, Reading::Exact).is_err());
    m.turn("read_tokens", 16)?;
    m.tune(0, Reading::Exact)?;
    assert_eq!(read(m, &words)?, expected[0]);
    m.tune(1, Reading::Exact)?;
    assert!(m.guess(expected[0], at)?.is_none());
    let mut guesses = Vec::new();
    m.begin(0)?;
    assert_eq!(read(m, &words)?, expected[0]);
    for (i, &token) in expected[..3].iter().enumerate() {
        guesses.push(proposal(m, token, at + i)?);
        m.forward(&[token], at + i)?;
    }
    for accepted in [false, true] {
        m.begin(0)?;
        assert_eq!(read(m, &words)?, expected[0]);
        assert_eq!(proposal(m, expected[0], at)?, guesses[0]);
        let candidate = if accepted {
            expected[1]
        } else {
            expected[1] ^ 1
        };
        let found = m.check(&[expected[0], candidate], at)?;
        let used = 1 + usize::from(accepted);
        assert_eq!(found, expected[1..=used]);
        let (id, confidence) = proposal(m, expected[used], at + used)?;
        assert_eq!(id, guesses[used].0);
        assert!((confidence - guesses[used].1).abs() < 0.005);
        for i in used..expected.len() - 1 {
            assert_eq!(m.check(&[expected[i]], at + i)?, [expected[i + 1]]);
        }
    }
    Ok(())
}

fn verify_beats(m: &mut dyn Model, expected: &[[u32; 8]; 2]) -> Res<[usize; 2]> {
    let mut used = [0; 2];
    let offers = [Offer::default(), Offer::default()];
    for slots in [[1, 0], [0, 1]] {
        let results = m.beat(&slots, &offers)?;
        assert_eq!(results.len(), slots.len());
        let beat = m.last_beat();
        assert_eq!((beat.drafted, beat.rows), (2, 4));
        assert_eq!((beat.steps, beat.ahead), (0, 0.0));
        for (slot, found) in slots.into_iter().zip(results) {
            let tokens = found?;
            assert!((1..=2).contains(&tokens.len()));
            let start = used[slot] + 1;
            used[slot] += tokens.len();
            assert_eq!(tokens, expected[slot][start..=used[slot]]);
        }
    }
    Ok(used)
}

#[test]
#[ignore = "requires CUDA"]
fn hybrid_mtp_shares_a_checkpoint_then_decodes_independent_slots() -> Res<()> {
    let prefix: Vec<_> = (0..16).map(|i| (i * 7 + 1) % 127).collect();
    let tails: [&[u32]; 2] = [&[4, 7, 5], &[9, 10, 23, 15, 72, 27, 8]];
    let prompts = tails.map(|tail| [prefix.as_slice(), tail].concat());
    let expected = {
        let mut plain = tiny_model("separate", false, 1)?;
        plain.turn("read_tokens", 16)?;
        let mut run = |slot: usize| serial(plain.as_mut(), &prompts[slot]);
        [run(0)?, run(1)?]
    };
    let mut model = tiny_model("parallel", true, 2)?;
    let m = model.as_mut();
    assert_eq!(m.slots(), 2);
    m.turn("read_tokens", 16)?;
    m.tune(1, Reading::Exact)?;
    m.hold_copies(1)?;
    m.begin(0)?;
    m.keep(0, 0, prefix.len())?;
    assert_eq!(m.read_part(0, &prefix, 0, Some(tails[0][0]))?, None);
    let finish = |m: &mut dyn Model, slot: usize| -> Res<()> {
        let next = m.read_part(slot, tails[slot], prefix.len(), None)?;
        assert_eq!(next, Some(expected[slot][0]));
        Ok(())
    };
    finish(m, 0)?;
    m.begin(1)?;
    m.share(0, 1, prefix.len())?;
    m.go_back(1, 0, &prefix)?;
    finish(m, 1)?;
    let mut guessing = m.guessing();
    guessing.keep = 0.;
    m.tune_crowd(guessing, Reading::Exact)?;
    let used = verify_beats(m, &expected)?;
    m.tune(1, Reading::Exact)?;
    for slot in [1, 0] {
        m.alone(slot)?;
        let pos = prompts[slot].len() + used[slot];
        let rest = &expected[slot][used[slot]..];
        proposal(m, rest[0], pos)?;
        assert_eq!(m.check(&rest[..2], pos)?, rest[1..3]);
        assert_eq!(m.check(&rest[2..3], pos + 2)?, rest[3..4]);
    }
    m.wipe(0)?;
    assert!(m.go_back(0, 0, &prefix).is_err());
    m.go_back(1, 0, &prefix)?;
    finish(m, 1)?;
    let restored = proposal(m, expected[1][0], prompts[1].len())?;
    m.wipe(1)?;
    m.tune_crowd(Guessing::OFF, Reading::Exact)?;
    m.start(&prompts)?;
    m.alone(1)?;
    assert!(m.guess(expected[1][0], prompts[1].len())?.is_none());
    m.tune(0, Reading::Exact)?;
    m.tune_crowd(guessing, Reading::Exact)?;
    assert_eq!(m.start(&prompts)?, [expected[0][0], expected[1][0]]);
    m.tune(1, Reading::Exact)?;
    m.alone(1)?;
    assert_eq!(proposal(m, expected[1][0], prompts[1].len())?, restored);
    Ok(())
}
