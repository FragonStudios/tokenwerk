use std::collections::HashMap;

pub const SKIP: u32 = u32::MAX;
const KEY: usize = 4;
const TRIES: usize = 64;
const LONGEST: usize = 64;

#[derive(Default)]
pub struct Repeats {
    words: Vec<u32>,
    last: HashMap<[u32; KEY], usize>,
    earlier: Vec<usize>,
}

pub struct Repeat {
    pub long: usize,
    end: usize,
}

impl Repeats {
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    pub fn set(&mut self, from: usize, new: &[u32]) {
        while self.words.len() > from {
            self.pop();
        }
        new.iter().for_each(|&word| self.push(word));
    }

    fn key(&self) -> Option<[u32; KEY]> {
        self.words
            .last_chunk::<KEY>()
            .filter(|key| !key.contains(&SKIP))
            .copied()
    }

    fn push(&mut self, word: u32) {
        self.words.push(word);
        let end = self.words.len();
        let earlier = self.key().and_then(|key| self.last.insert(key, end));
        self.earlier.push(earlier.unwrap_or(0));
    }

    fn pop(&mut self) {
        let earlier = self.earlier.pop().unwrap_or(0);
        if let Some(key) = self.key() {
            match earlier {
                0 => self.last.remove(&key),
                end => self.last.insert(key, end),
            };
        }
        self.words.pop();
    }

    fn ends(&self) -> impl Iterator<Item = usize> {
        let before = |&end: &usize| Some(self.earlier[end - 1]).filter(|&end| end > 0);
        let first = self.earlier.last().copied().filter(|&end| end > 0);
        std::iter::successors(first, before).take(TRIES)
    }

    pub fn longest(&self) -> Option<Repeat> {
        let same = |end: usize| {
            let pairs = self.words[..end].iter().rev().zip(self.words.iter().rev());
            pairs
                .take(LONGEST)
                .take_while(|(a, b)| a == b && **a != SKIP)
                .count()
        };
        let mut best: Option<Repeat> = None;
        for end in self.ends() {
            let long = same(end);
            if best.as_ref().is_none_or(|b| long > b.long) {
                best = Some(Repeat { long, end });
            }
            if long == LONGEST {
                break;
            }
        }
        best
    }

    pub fn after(&self, repeat: &Repeat, count: usize) -> Vec<u32> {
        let known = &self.words[repeat.end..];
        known
            .iter()
            .copied()
            .cycle()
            .take(count)
            .take_while(|&word| word != SKIP)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_rows_never_become_copy_candidates() {
        let text = of(&[1, 2, 3, 4, SKIP, SKIP, SKIP, SKIP, 1, 2, 3, 4]);
        assert!(text.after(&text.longest().unwrap(), 5).is_empty());
        assert!(of(&[SKIP; 10]).longest().is_none());
    }

    fn of(words: &[u32]) -> Repeats {
        let mut all = Repeats::default();
        all.set(0, words);
        all
    }

    #[test]
    fn the_longest_earlier_repeat_is_found_and_the_latest_of_equals() {
        let all = of(&[9, 1, 2, 3, 4, 50, 7, 1, 2, 3, 4, 60, 9, 1, 2, 3, 4]);
        let found = all.longest().unwrap();
        assert_eq!((found.long, all.after(&found, 2)), (5, vec![50, 7]));
        let all = of(&[8, 1, 2, 3, 4, 50, 7, 1, 2, 3, 4, 60, 9, 1, 2, 3, 4]);
        let found = all.longest().unwrap();
        assert_eq!((found.long, all.after(&found, 2)), (4, vec![60, 9]));
    }

    #[test]
    fn a_repeat_that_reaches_the_end_goes_round() {
        let all = of(&[1, 2, 3, 1, 2, 3, 1, 2, 3]);
        let found = all.longest().unwrap();
        assert_eq!(
            (found.long, all.after(&found, 7)),
            (6, vec![1, 2, 3, 1, 2, 3, 1])
        );
    }

    #[test]
    fn taking_words_back_leaves_nothing_behind() {
        let mut all = of(&[1, 2, 3, 4, 5, 1, 2, 3, 4]);
        all.set(9, &[6, 1, 2, 3, 4, 7]);
        all.set(9, &[]);
        let found = all.longest().unwrap();
        assert_eq!((found.long, all.after(&found, 1)), (4, vec![5]));
        all.set(8, &[]);
        assert!(all.longest().is_none());
        assert_eq!(all.last.len(), 5);
        assert_eq!(all.words(), &[1, 2, 3, 4, 5, 1, 2, 3]);
    }

    #[test]
    fn fewer_words_than_a_key_repeat_nothing() {
        assert!(of(&[1, 1, 1]).longest().is_none());
        assert!(of(&[]).longest().is_none());
    }
}
