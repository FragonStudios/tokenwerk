use tokenizers::decoders::byte_level::ByteLevel;
use tokenizers::models::bpe::BPE;
use tokenizers::normalizers::unicode::NFC;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};

const ORDINARY_TOKEN: f64 = 1.0;

pub fn encode(
    tok: &Tokenizer,
    first: Option<u32>,
    text: &str,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let found = tok.encode(text, false).map_err(|e| e.to_string())?;
    Ok(first.iter().chain(found.get_ids()).copied().collect())
}

pub struct BytePairs<'a> {
    pub tokens: &'a [String],
    pub kinds: &'a [f64],
    pub merges: &'a [String],
    pub words: &'a str,
    pub normalize: bool,
    pub user_defined: Option<f64>,
}

impl BytePairs<'_> {
    pub fn build(self) -> Result<Tokenizer, String> {
        let vocab: ahash::AHashMap<String, u32> = self.tokens.iter().cloned().zip(0..).collect();
        let pair = |m: &String| {
            m.split_once(' ')
                .map(|(a, b)| (a.to_string(), b.to_string()))
        };
        let merges = self.merges.iter().filter_map(pair).collect();
        let bpe = BPE::builder().vocab_and_merges(vocab, merges).build();
        let mut tokenizer = Tokenizer::new(bpe.map_err(|e| e.to_string())?);
        let pattern = SplitPattern::Regex(self.words.into());
        let split = Split::new(pattern, SplitDelimiterBehavior::Isolated, false)
            .map_err(|e| e.to_string())?;
        let bytes = ByteLevel::new(false, false, false);
        if self.normalize {
            tokenizer.with_normalizer(Some(NFC));
        }
        tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![split.into(), bytes.into()])));
        tokenizer.with_decoder(Some(bytes));
        let added = self
            .tokens
            .iter()
            .zip(self.kinds)
            .filter(|(_, kind)| **kind != ORDINARY_TOKEN);
        let added: Vec<_> = added
            .map(|(t, kind)| AddedToken::from(t.clone(), Some(*kind) != self.user_defined))
            .collect();
        tokenizer.add_tokens(&added);
        Ok(tokenizer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_model_with_a_first_token_gets_one() {
        let tok = BytePairs {
            tokens: &["a".into(), "b".into()],
            kinds: &[1., 1.],
            merges: &[],
            words: "[a-z]+",
            normalize: false,
            user_defined: None,
        }
        .build()
        .unwrap();
        assert_eq!(encode(&tok, None, "ba").unwrap(), [1, 0]);
        assert_eq!(encode(&tok, Some(2), "ba").unwrap(), [2, 1, 0]);
        assert_eq!(encode(&tok, Some(2), "").unwrap(), [2]);
        assert!(encode(&tok, None, "").unwrap().is_empty());
    }
}
