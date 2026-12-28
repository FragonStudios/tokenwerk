use super::*;
use crate::models::Recipe;
use crate::models::hybrid::Row;
use crate::source::{self, TensorFile};
use std::path::Path;
use tokenizers::Tokenizer;

struct Prompt<'a> {
    source: &'a dyn Source,
    tokens: &'a [u32],
}

impl Source for Prompt<'_> {
    fn file(&self) -> &TensorFile {
        self.source.file()
    }

    fn tokenizer(&self) -> Result<Tokenizer, String> {
        self.source.tokenizer()
    }

    fn recipe(&self) -> Result<Recipe, String> {
        self.source.recipe()
    }

    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<Matrix, String> {
        if !name.ends_with(".embed_tokens.weight") {
            return self.source.matrix(name, rows, cols);
        }
        let t = self.shaped(name, &[rows, cols])?;
        assert_eq!(t.kind, source::Kind::Bf16);
        let mut codes = Vec::new();
        for &id in self.tokens {
            let start = id as usize * cols * 2;
            codes.extend_from_slice(&t.bytes[start..start + cols * 2]);
        }
        Ok(Matrix {
            storage: Storage::Bf16,
            rows: self.tokens.len(),
            cols,
            scales: vec![],
            codes,
        })
    }
}

struct Prediction {
    best: u32,
    logp: Vec<f64>,
}

fn scores(source: &dyn Source, tokens: &[u32], format: Storage) -> Res<Vec<Prediction>> {
    let Recipe::Hybrid(mut cfg) = source.recipe()? else {
        return Err("expected a hybrid model".into());
    };
    let kinds = std::mem::take(&mut cfg.layers);
    cfg.mtp = false;
    let prompt = Prompt { source, tokens };
    let mut m = Decoder::load(cfg, &prompt, CHUNK, 1)?;
    let rows: Vec<_> = (0..tokens.len()).map(|p| Row::at(0, p)).collect();
    let ids: Vec<_> = (0..tokens.len() as u32).collect();
    m.embed_rows(&ids, &rows, false, 0)?;
    let load = Loader {
        cfg: &m.cfg,
        source,
        slots: 1,
        ctx: CHUNK,
        device: &m.device,
    };
    for (i, &kind) in kinds.iter().enumerate() {
        let layer = load.layer(&format!("{}.layers.{i}.", m.cfg.prefix), kind)?;
        assert_eq!(layer.block.gate_up.storage, format);
        assert_eq!(layer.block.down.storage, format);
        m.work.apply(&m.device, &layer.block, rows.len(), || {
            m.mix(&layer, &rows, true)
        })?;
        m.device.stream.synchronize()?;
    }
    let mut results = Vec::new();
    for i in 0..tokens.len() - 1 {
        let state = crate::device::ptr(&m.work.hidden).wrapping_add(i * m.cfg.hidden);
        let best = m.device.greedy(&m.head, state, Some(&m.norm))?;
        let logits = m.device.logits.to_host_vec(&m.device.stream)?;
        let row = &logits[..m.cfg.vocab];
        assert!(row.iter().all(|x| x.is_finite()));
        let max = row[best as usize] as f64;
        let log_z = max
            + row
                .iter()
                .map(|&x| (x as f64 - max).exp())
                .sum::<f64>()
                .ln();
        let logp = row.iter().map(|&x| x as f64 - log_z).collect();
        results.push(Prediction { best, logp });
    }
    eprintln!(
        "{format:?} {} layers, {} vocabulary entries, {} scores",
        kinds.len(),
        m.cfg.vocab,
        results.len()
    );
    Ok(results)
}

#[test]
#[ignore = "requires CUDA, TW_QWEN_PACK and TW_QWEN_MXFP4"]
fn mxfp4_full_decoder_compared_with_bf16() -> Res<()> {
    let model = |name: &str| -> Res<Box<dyn Source>> {
        Ok(source::open(Path::new(&std::env::var(name)?))?)
    };
    let bf16: Box<dyn Source> = model("TW_QWEN_PACK")?;
    let packed: Box<dyn Source> = model("TW_QWEN_MXFP4")?;
    let text = concat!(
        "Die Strecke nach Wien ist 120 Kilometer lang. Bei 60 Kilometern pro Stunde ",
        "dauert die Fahrt zwei Stunden. Wer um neun Uhr losfährt, kommt um elf Uhr an.\n",
        "A square has four sides of equal length. A triangle has three sides. ",
        "The sum of the first five positive integers is 15.\n",
        "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n",
        "        a, b = b, a + b\n    return a\nassert fibonacci(10) == 55\n"
    );
    let mut tokens = source::encode(&bf16.tokenizer()?, None, text)?;
    assert_eq!(tokens, source::encode(&packed.tokenizer()?, None, text)?);
    tokens.truncate(CHUNK);
    assert!(tokens.len() > 32);
    let baseline = scores(&*bf16, &tokens, Storage::Bf16)?;
    let candidate = scores(&*packed, &tokens, Storage::MxFp4)?;
    let mut kl = 0.;
    let mut nll = [0.; 2];
    let mut matches = 0;
    for ((b, q), &next) in baseline.iter().zip(&candidate).zip(&tokens[1..]) {
        matches += usize::from(b.best == q.best);
        assert_eq!(b.logp.len(), q.logp.len());
        kl += b
            .logp
            .iter()
            .zip(&q.logp)
            .map(|(p, x)| p.exp() * (p - x))
            .sum::<f64>();
        nll[0] -= b.logp[next as usize];
        nll[1] -= q.logp[next as usize];
    }
    let count = baseline.len() as f64;
    let [a, b] = nll.map(|loss| (loss / count).exp());
    eprintln!(
        "top-1 matches {matches}/{count}, mean KL {:.6}, perplexity BF16 {a:.4}, MXFP4 {b:.4}",
        kl / count
    );
    assert!(a.is_finite() && b.is_finite() && kl.is_finite() && matches > 0);
    Ok(())
}
