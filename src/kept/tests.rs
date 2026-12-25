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
