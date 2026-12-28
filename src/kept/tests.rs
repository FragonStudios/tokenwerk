use super::*;

const HOLDING: Holding = Holding {
    copies: 4,
    grain: 16,
    rest: 33,
};

fn prompt(words: usize, owner: &str) -> Prompt {
    Prompt {
        words: (0..words as u32).collect(),
        owner: Owner::new(owner.as_bytes()),
        ..Prompt::default()
    }
}

#[test]
fn same_text_and_image_size_do_not_reuse_another_picture() {
    let mut kept = Kept::new(1, HOLDING, 60.0);
    for (len, start) in [(512, 32), (289, 256)] {
        let mut asked = prompt(len, "a");
        let image = |byte| crate::picture::Placed {
            start,
            picture: crate::picture::Picture {
                plan: crate::picture::plan(56, 28).unwrap(),
                digest: [byte; 32],
                values: vec![],
            }
            .into(),
        };
        asked.images.push(image(1));
        kept.open(0, &asked, None);
        let copy = kept.wants(0, 0, len).unwrap();
        kept.took(0, copy);
        assert!(kept.close(0, 0.));
        assert_eq!(kept.find(&asked, |_| true).unwrap().place, copy.1);
        asked.words[copy.1] += 1;
        assert!(kept.find(&asked, |_| true).is_none());
        asked.words[copy.1] -= 1;
        asked.images[0] = image(2);
        assert!(kept.find(&asked, |_| true).is_none());
        asked.images.clear();
        assert!(kept.find(&asked, |_| true).is_none());
    }
}

fn places(kept: &Kept, slot: usize) -> Vec<usize> {
    let memory = kept.memories[slot].as_ref().unwrap();
    memory.copies.iter().map(|copy| copy.place).collect()
}

#[test]
fn copies_are_spread_and_the_last_message_of_the_user_keeps_its_own() {
    let mut kept = Kept::new(1, HOLDING, 60.0);
    let (mut found, mut numbers) = (None, Vec::new());
    for step in 0..12 {
        let mut asked = prompt(30_000 + 1000 * step, "a");
        asked.is_turn = step == 0;
        kept.open(0, &asked, found);
        for (from, end) in [(0, 16_384), (16_384, asked.words.len())] {
            if let Some(copy) = kept.wants(0, from, end) {
                kept.took(0, copy);
                numbers.push(copy.0);
            }
        }
        assert!(kept.close(0, 0.0));
        asked.words.push(0);
        found = kept.find(&asked, |_| true);
        assert_eq!(found.unwrap().place, (30_000 + 1000 * step - 33) / 16 * 16);
    }
    let left = places(&kept, 0);
    assert!(left.contains(&29_952) && left.contains(&40_960), "{left:?}");
    assert_eq!(left.len(), 4);
    assert!(numbers.iter().all(|&number| number < 4));
    let numbers: Vec<_> = kept.memories[0].iter().flat_map(|m| &m.copies).collect();
    assert!((0..4).all(|n| numbers.iter().any(|copy| copy.number == n)));
}

#[test]
fn a_text_that_parts_early_leaves_the_other_one_alone() {
    let mut kept = Kept::new(2, HOLDING, 60.0);
    let mut asked = prompt(40_000, "a");
    asked.is_turn = true;
    kept.open(0, &asked, None);
    for end in [16_384, 32_768, 40_000] {
        let copy = kept.wants(0, end - 1000, end).unwrap();
        kept.took(0, copy);
    }
    assert!(kept.close(0, 1.0));
    asked.words[35_000] = 0;
    let found = kept.find(&asked, |_| true);
    assert_eq!(found.map(|found| found.place), Some(32_768));
    assert_eq!(kept.room(found, |_| true), Some(1));
    kept.open(1, &asked, found);
    assert_eq!(places(&kept, 0), [16_384, 32_768, 39_952]);
    assert_eq!(places(&kept, 1), [16_384, 32_768]);
    assert_eq!(kept.room(found, |slot| slot == 0), Some(0));
    let short = |words: usize| {
        kept.find(&prompt(words, "a"), |_| true)
            .map(|found| found.place)
    };
    assert_eq!([32_800, 32_801].map(short), [Some(16_384), Some(32_768)]);
    assert_eq!([10, 16_416].map(short), [None, None]);
}

#[test]
fn short_texts_and_texts_of_nobody_are_not_kept() {
    let mut kept = Kept::new(1, HOLDING, 60.0);
    for asked in [prompt(200, "a"), prompt(3000, "")] {
        kept.open(0, &asked, None);
        assert_eq!(kept.wants(0, 0, asked.words.len()), None);
        assert!(!kept.close(0, 0.0) && !kept.holds(0));
    }
}

#[test]
fn every_checkpoint_requires_the_whole_prefix_and_one_more_word() {
    let mut kept = Kept::new(1, HOLDING, 60.0);
    kept.apart = 256;
    let mut asked = prompt(1060, "a");
    kept.open(0, &asked, None);
    let ends = [256, 512, 768, 1024];
    for end in ends {
        let copy = kept.wants(0, end - 256, end).unwrap();
        kept.took(0, copy);
    }
    assert!(kept.close(0, 0.0));
    for at in 0..asked.words.len() {
        asked.words[at] ^= 1;
        let found = kept.find(&asked, |_| true);
        let expected = ends.into_iter().rfind(|&end| end < at);
        assert_eq!(found.map(|f| f.place), expected, "at {at}");
        asked.words[at] ^= 1;
    }
    for owner in [b"A".as_slice(), b"a ", b""] {
        asked.owner = Owner::new(owner);
        assert!(kept.find(&asked, |_| true).is_none());
    }
}

#[test]
fn reopening_a_slot_keeps_the_buffer_but_replaces_the_changed_suffix() {
    let mut kept = Kept::new(1, HOLDING, 60.0);
    let mut asked = prompt(524_288, "a");
    kept.open(0, &asked, None);
    let buffer = kept.memories[0].as_ref().unwrap().words.as_ptr();
    for end in [16_384, 524_288] {
        let copy = kept.wants(0, end - 128, end).unwrap();
        kept.took(0, copy);
    }
    assert!(kept.close(0, 0.0));
    asked.words[16_385] = 7;
    asked.words.truncate(131_072);
    let found = kept.find(&asked, |_| true);
    assert_eq!(found.unwrap().place, 16_384);
    kept.open(0, &asked, found);
    let memory = kept.memories[0].as_ref().unwrap();
    assert_eq!(memory.words.as_ptr(), buffer);
    assert_eq!(memory.words, asked.words);
    let copy = kept.wants(0, 16_384, 131_072).unwrap();
    kept.took(0, copy);
    assert!(kept.close(0, 1.0));
    assert_eq!(kept.find(&asked, |_| true).unwrap().place, copy.1);
    asked.words[16_385] = 16_385;
    assert_eq!(kept.find(&asked, |_| true).unwrap().place, 16_384);
    let mut off = Kept::new(1, Holding::NOTHING, 0.0);
    off.open(0, &asked, None);
    assert!(!off.holds(0));
}
