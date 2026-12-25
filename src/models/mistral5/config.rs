use super::crowd::MOST_ROWS;
use super::experts::MOST_USED;
use super::{RATES, STREAMS};
use crate::kernels::experts::{EXPERTS, INNER, LATENT};
use crate::kernels::sparse::{CHOSEN, FINDER, FINDERS, ROW, TOGETHER, WIDTH};
use crate::kernels::{BLOCK, CLAMP, TILE_ROWS, delta};
use crate::models::Room;

pub struct Config {
    pub pattern: String,
    pub hidden: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub heads: usize,
    pub chosen: usize,
    pub delta_heads: usize,
    pub used_experts: usize,
    pub expert_scale: f32,
    pub max_forget: f32,
    pub eps: f32,
    pub finder_eps: f32,
    pub bos: u32,
    pub eos: u32,
}

const BESIDE_ALONE: usize = 8_000_000_000;
const BESIDE_TOGETHER: usize = 12_700_000_000;

const FIXED: [(&str, usize); 13] = [
    ("attention.key_length", WIDTH),
    ("attention.head_count_kv", 1),
    ("attention.indexer.head_count", FINDERS),
    ("attention.indexer.key_length", FINDER),
    ("gdp.key_length", delta::KEY),
    ("gdp.value_length", delta::VALUE),
    ("gdp.householder_count", delta::ROUNDS),
    ("gdp.conv_kernel", delta::HISTORY as usize + 1),
    ("residual.stream_count", STREAMS),
    ("expert_count", EXPERTS),
    ("expert_latent_length", LATENT),
    ("expert_feed_forward_length", INNER),
    ("activation_clamp", CLAMP as usize),
];

impl Config {
    pub fn read(
        number: impl Fn(&str) -> Result<f64, String>,
        pattern: &str,
    ) -> Result<Self, String> {
        let count = |key: &str| number(&format!("mistral5.{key}")).map(|v| v as usize);
        let real = |key: &str| number(&format!("mistral5.{key}")).map(|v| v as f32);
        for (key, expected) in FIXED {
            let found = count(key)?;
            if found != expected {
                return Err(format!(
                    "mistral5.{key} is {found}, the kernels take {expected}"
                ));
            }
        }
        let config = Self {
            pattern: pattern.into(),
            hidden: count("embedding_length")?,
            ffn: count("feed_forward_length")?,
            vocab: count("vocab_size")?,
            heads: count("attention.head_count")?,
            chosen: count("attention.indexer.top_k")?,
            delta_heads: count("gdp.head_count")?,
            used_experts: count("expert_used_count")?,
            expert_scale: real("expert_weights_scale")?,
            max_forget: real("residual.max_forget")?,
            eps: real("attention.layer_norm_rms_epsilon")?,
            finder_eps: real("attention.indexer.layer_norm_epsilon")?,
            bos: number("tokenizer.ggml.bos_token_id")? as u32,
            eos: number("tokenizer.ggml.eos_token_id")? as u32,
        };
        if config.delta_heads * (1 + delta::ROUNDS) > RATES
            || config.hidden % 1024 != 0
            || config.ffn % INNER != 0
            || config.vocab % TILE_ROWS as usize != 0
            || config.channels() % BLOCK as usize != 0
            || config.heads % TOGETHER != 0
            || !(1..=CHOSEN).contains(&config.chosen)
            || !(1..=MOST_USED).contains(&config.used_experts)
        {
            return Err("a width the kernels do not take".into());
        }
        Ok(config)
    }

    fn copy_bytes(&self) -> usize {
        let layers = self.pattern.bytes().filter(|&step| step == b'M').count();
        let values = self.delta_heads * delta::VALUE;
        size_of::<f32>() * layers * super::copies::floats(values, self.channels())
    }

    pub fn slot_bytes(&self, context: usize) -> usize {
        let layers = |kind: u8| self.pattern.bytes().filter(|&step| step == kind).count();
        let state = self.delta_heads * delta::VALUE * delta::KEY;
        let ring = self.channels() * delta::RING as usize;
        let log = delta::LOG * self.delta_heads * delta::NOTE;
        let token = ROW + FINDER + size_of::<f32>() * (ROW / FINDER + 1);
        let drafter = 1;
        size_of::<f32>() * layers(b'M') * (state + ring + log)
            + (layers(b'*') + drafter) * context * token
    }

    pub fn room(&self, file: usize, context: usize, slots: usize) -> Room {
        let beside = if slots > 1 {
            BESIDE_TOGETHER
        } else {
            BESIDE_ALONE
        };
        Room {
            weights: file + beside,
            slot: self.slot_bytes(context),
            copy: self.copy_bytes(),
            most: MOST_ROWS,
        }
    }

    pub fn channels(&self) -> usize {
        self.delta_heads * ((1 + delta::ROUNDS) * delta::KEY + delta::ROUNDS * delta::VALUE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(vocab: usize, used: usize) -> Result<Config, String> {
        let own = [
            ("embedding_length", 3072),
            ("feed_forward_length", 3 * INNER),
            ("vocab_size", vocab),
            ("attention.head_count", 16),
            ("attention.indexer.top_k", CHOSEN),
            ("gdp.head_count", 24),
            ("expert_used_count", used),
        ];
        let number = |key: &str| {
            let key = key.trim_start_matches("mistral5.");
            let found = FIXED.iter().chain(&own).find(|(name, _)| *name == key);
            Ok(found.map_or(1.0, |&(_, v)| v as f64))
        };
        Config::read(number, "M*")
    }

    #[test]
    fn a_slot_takes_what_its_buffers_take() {
        let mut config = read(131_072, 10).unwrap();
        config.pattern = ["M", "*"].map(|kind| kind.repeat(2)).concat();
        let states = 4 * 24 * (64 * 128 + 704 * 16 + 16 * 640);
        assert_eq!(config.slot_bytes(0), 2 * states);
        assert_eq!(config.slot_bytes(1000), 2 * states + 3 * 660_000);
    }

    #[test]
    fn a_word_list_that_does_not_fill_its_last_tile_is_refused() {
        assert!(read(131_072, 10).is_ok());
        assert!(read(131_071, 10).is_err());
        assert!(read(131_136, 10).is_err());
    }

    #[test]
    fn more_experts_a_token_than_the_buffers_hold_are_refused() {
        assert!(read(131_072, MOST_USED).is_ok());
        assert!(read(131_072, MOST_USED + 1).is_err());
        assert!(read(131_072, 0).is_err());
    }
}
