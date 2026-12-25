use tokenizers::decoders::byte_level::ByteLevel;
use tokenizers::models::bpe::BPE;
use tokenizers::normalizers::unicode::NFC;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};

const ORDINARY_TOKEN: f64 = 1.0;

pub struct BytePairs<'a> {
    pub tokens: &'a [String],
    pub kinds: &'a [f64],
    pub merges: &'a [String],
    pub words: &'a str,
    pub normalize: bool,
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
        let special = self
            .tokens
            .iter()
            .zip(self.kinds)
            .filter(|(_, kind)| **kind != ORDINARY_TOKEN);
        let special: Vec<_> = special
            .map(|(t, _)| AddedToken::from(t.clone(), true))
            .collect();
        tokenizer.add_special_tokens(&special);
        Ok(tokenizer)
    }
}
