use super::*;
use crate::models::block::rope_table;
use serde_json::{Value, json};

mod decoding;

fn example() -> Value {
    let layers: Vec<_> = (1..=64)
        .map(|i| {
            if i % 4 == 0 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    json!({"model_type":"qwen3_5","text_config":{
        "hidden_size":5120,"intermediate_size":17408,"vocab_size":248320,
        "eos_token_id":248044,"rms_norm_eps":1e-6,"max_position_embeddings":262144,
        "head_dim":256,"num_attention_heads":24,"num_key_value_heads":4,
        "linear_num_key_heads":16,"linear_num_value_heads":48,
        "linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
        "num_hidden_layers":64,"layer_types":layers,"hidden_act":"silu",
        "rope_parameters":{"partial_rotary_factor":0.25,"rope_theta":10000000,"rope_type":"default"}
    }})
}

#[test]
fn hybrid_dimensions_come_from_the_checkpoint() {
    let config = example();
    let gen_config = json!({"eos_token_id":[248046,248044]});
    let c = Config::from_qwen(&config, Some(&gen_config)).unwrap();
    assert_eq!(c.stops, [248046, 248044]);
    assert_eq!(c.full.rotary, 64);
    assert_eq!(
        c.layers
            .iter()
            .filter(|&&k| k == Kind::LinearAttention)
            .count(),
        48
    );
    assert_eq!(c.delta.channels(), 10240);
    assert_eq!(c.projected(), 16512);
    assert_eq!(c.mixed(), 6144);
    let room = c.room(10, 262144);
    assert_eq!(room.most, 8);
    assert_eq!(room.copy, 48 * (48 * 128 * 128 + 10240 * 4) * 4);
    assert!(room.slot > 16 << 30 && room.slot < 17 << 30);
    let rope = rope_table(3, c.theta, c.full.rotary);
    assert_eq!(rope.len(), 192);
    assert_eq!(rope[0], 1.);
    assert_eq!(rope[32], 0.);
    assert_eq!(rope[64], 1f64.cos() as f32);
    let recipe = crate::models::Recipe::Hybrid(c);
    assert!(recipe.form().is_some());
    assert_eq!(recipe.context_for(262078, 64, 0).unwrap(), 262144);
    assert_eq!(recipe.context_for(262080, 64, 0).unwrap(), 262144);
    assert!(recipe.context_for(262081, 64, 0).is_err());
    assert!(recipe.context_for(usize::MAX, 1, 0).is_err());
    assert_eq!(recipe.context_for(128, 8, 2048).unwrap(), 2048);
    let mut other = config["text_config"].clone();
    other["model_type"] = json!("qwen3_5_text");
    other["num_hidden_layers"] = json!(2);
    other["layer_types"] = json!(["full_attention", "linear_attention"]);
    other["num_attention_heads"] = json!(8);
    other["linear_num_value_heads"] = json!(16);
    let c = Config::from_qwen(&other, None).unwrap();
    assert_eq!(c.prefix, "model");
    assert_eq!(c.mixed(), 2048);
    assert_eq!(c.stops, [248044]);
}

#[test]
fn mtp_reserves_attention_and_a_hidden_row_per_checkpoint() {
    let mut config = example();
    let room = |config: &Value| Config::from_qwen(config, None).unwrap().room(10, 128);
    let plain = room(&config);
    config["text_config"]["mtp_num_hidden_layers"] = json!(1);
    let draft = room(&config);
    assert_eq!(draft.copy, plain.copy + 5120 * 4);
    assert!(draft.slot >= plain.slot + draft.copy + 4 * 128 * 4 * 256);
    config["text_config"]["mtp_use_dedicated_embeddings"] = json!(true);
    assert!(Config::from_qwen(&config, None).is_err());
}

#[test]
fn malformed_architectures_stop_before_device_allocation() {
    for (field, wrong) in [
        ("hidden_size", json!(0)),
        ("intermediate_size", json!(517)),
        ("num_hidden_layers", json!(63)),
        ("mtp_num_hidden_layers", json!(2)),
        ("linear_num_key_heads", json!(0)),
        ("linear_num_value_heads", json!(47)),
        ("num_key_value_heads", json!(5)),
        ("attn_output_gate", json!(false)),
        ("tie_word_embeddings", json!(true)),
        ("hidden_act", json!("gelu")),
        ("head_dim", json!(usize::MAX)),
        ("attention_bias", json!(true)),
        ("rope_parameters", json!({})),
        ("eos_token_id", json!(999999)),
    ] {
        let mut config = example();
        config["text_config"][field] = wrong;
        assert!(Config::from_qwen(&config, None).is_err(), "{field}");
    }
}

fn tiny_checkpoint(dir: &std::path::Path, mtp: bool) -> Res<()> {
    let mut config = example();
    let text = &mut config["text_config"];
    for (name, value) in [
        ("hidden_size", 1024),
        ("intermediate_size", 1024),
        ("num_hidden_layers", 2),
        ("head_dim", 128),
        ("num_attention_heads", 8),
        ("num_key_value_heads", 2),
        ("linear_num_key_heads", 4),
        ("linear_num_value_heads", 8),
        ("vocab_size", 128),
        ("eos_token_id", 127),
    ] {
        text[name] = json!(value);
    }
    text["layer_types"] = json!(["linear_attention", "full_attention"]);
    if mtp {
        text["mtp_num_hidden_layers"] = json!(1);
        text["mtp_use_dedicated_embeddings"] = json!(false);
    }
    std::fs::write(dir.join("config.json"), config.to_string())?;
    std::fs::write(
        dir.join("generation_config.json"),
        r#"{"eos_token_id":[126,127]}"#,
    )?;
    let mut header = json!({});
    let mut bytes = Vec::new();
    let mut seeds = [77u32, 137];
    tiny_weights(mtp, |name, dims, offset, scale| {
        let seed = &mut seeds[usize::from(name.starts_with("mtp."))];
        let first = bytes.len();
        for _ in 0..dims.iter().product::<usize>() {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let weight = offset + scale * ((*seed >> 16) as i32 - 32768) as f32 / 32768.;
            bytes.extend_from_slice(&((weight.to_bits() >> 16) as u16).to_le_bytes());
        }
        header[name] = json!({"dtype":"BF16","shape":dims,"data_offsets":[first,bytes.len()]});
    });
    let data = header.to_string();
    use std::io::Write;
    let mut f = std::fs::File::create(dir.join("model.safetensors"))?;
    f.write_all(&(data.len() as u64).to_le_bytes())?;
    f.write_all(data.as_bytes())?;
    f.write_all(&bytes)?;
    Ok(())
}

fn tiny_weights(mtp: bool, mut add: impl FnMut(&str, &[usize], f32, f32)) {
    let p = "model.language_model";
    add(&format!("{p}.embed_tokens.weight"), &[128, 1024], 0., 0.2);
    add("lm_head.weight", &[128, 1024], 0., 0.04);
    add(&format!("{p}.norm.weight"), &[1024], 0., 0.1);
    let mut layers = vec![format!("{p}.layers.0"), format!("{p}.layers.1")];
    if mtp {
        layers.push("mtp.layers.0".into());
        for name in ["pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"] {
            add(&format!("mtp.{name}.weight"), &[1024], 0., 0.1);
        }
        add("mtp.fc.weight", &[1024, 2048], 0., 0.02);
    }
    for prefix in &layers {
        for name in ["input_layernorm", "post_attention_layernorm"] {
            add(&format!("{prefix}.{name}.weight"), &[1024], 0., 0.1);
        }
        for name in ["gate_proj", "up_proj", "down_proj"] {
            add(
                &format!("{prefix}.mlp.{name}.weight"),
                &[1024, 1024],
                0.,
                0.02,
            );
        }
    }
    let base = format!("{p}.layers.0.linear_attn");
    for (name, rows) in [
        ("in_proj_qkv", 2048),
        ("in_proj_z", 1024),
        ("in_proj_a", 8),
        ("in_proj_b", 8),
        ("out_proj", 1024),
    ] {
        add(&format!("{base}.{name}.weight"), &[rows, 1024], 0., 0.03);
    }
    add(&format!("{base}.conv1d.weight"), &[2048, 1, 4], 0., 0.7);
    add(&format!("{base}.A_log"), &[8], -1., 0.2);
    add(&format!("{base}.dt_bias"), &[8], -0.7, 0.2);
    add(&format!("{base}.norm.weight"), &[128], 1., 0.1);
    for prefix in &layers[1..] {
        let base = format!("{prefix}.self_attn");
        for (name, rows) in [
            ("q_proj", 2048),
            ("k_proj", 256),
            ("v_proj", 256),
            ("o_proj", 1024),
        ] {
            add(&format!("{base}.{name}.weight"), &[rows, 1024], 0., 0.03);
        }
        for name in ["q_norm", "k_norm"] {
            add(&format!("{base}.{name}.weight"), &[128], 0., 0.1);
        }
    }
}

#[test]
fn mxfp4_export_only_changes_the_decoder_mlps() -> Res<()> {
    use crate::{matrix::Storage, source};
    let dir = std::env::temp_dir().join(format!("tokenwerk-{}-mxfp4", std::process::id()));
    std::fs::create_dir(&dir)?;
    tiny_checkpoint(&dir, true)?;
    let output = dir.join("packed");
    source::mxfp4::export(&dir, &output)?;
    assert!(source::mxfp4::export(&dir, &output).is_err());
    let before = source::open(&dir)?;
    let after = source::open(&output)?;
    assert_ne!(before.file().check_sum(), after.file().check_sum());
    assert_eq!(after.recipe()?.extra_stops(), [127]);
    for i in 0..2 {
        for part in ["gate", "up", "down"] {
            let key = format!("model.language_model.layers.{i}.mlp.{part}_proj.weight");
            let expected = before.matrix(&key, 1024, 1024)?.convert(Storage::MxFp4)?;
            let actual = after.matrix(&key, 1024, 1024)?;
            assert_eq!(actual.storage, Storage::MxFp4);
            assert_eq!(actual.codes, expected.codes);
            assert_eq!(actual.scales, expected.scales);
        }
    }
    for key in [
        "mtp.layers.0.mlp.up_proj.weight",
        "model.language_model.layers.1.self_attn.o_proj.weight",
        "model.language_model.layers.0.linear_attn.out_proj.weight",
    ] {
        let original = before.matrix(key, 1024, 1024)?;
        let saved = after.matrix(key, 1024, 1024)?;
        assert_eq!(saved.storage, Storage::Bf16);
        assert_eq!(saved.codes, original.codes);
    }
    assert!(source::mxfp4::export(&output, &dir.join("twice")).is_err());
    drop((before, after));
    let retry = dir.join("retry");
    std::fs::create_dir(dir.join("tokenizer.json"))?;
    assert!(source::mxfp4::export(&dir, &retry).is_err());
    assert!(!retry.try_exists()?);
    std::fs::remove_dir(dir.join("tokenizer.json"))?;
    let weights = dir.join("model.safetensors");
    let mut bytes = std::fs::read(&weights)?;
    let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let mut json: Value = serde_json::from_slice(&bytes[8..8 + len])?;
    json["lm_head.weight"]["dtype"] = json!("F16");
    let header = serde_json::to_vec(&json)?;
    bytes.splice(
        ..8 + len,
        (header.len() as u64)
            .to_le_bytes()
            .into_iter()
            .chain(header),
    );
    std::fs::write(weights, bytes)?;
    let err = source::mxfp4::export(&dir, &retry).unwrap_err();
    assert!(err.to_string().contains("lm_head.weight"));
    assert!(!retry.try_exists()?);
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

fn tiny_model(name: &str, mtp: bool, slots: usize) -> Res<Box<dyn Model>> {
    let dir = std::env::temp_dir().join(format!("tokenwerk-{}-{name}", std::process::id()));
    std::fs::create_dir(&dir)?;
    tiny_checkpoint(&dir, mtp)?;
    let source = crate::source::open(&dir)?;
    let recipe = source.recipe()?;
    assert_eq!(recipe.last_token(), 126);
    assert_eq!(recipe.extra_stops(), [127]);
    let model = recipe.load(source.as_ref(), None, 128, None, slots)?;
    drop(source);
    std::fs::remove_dir_all(&dir)?;
    Ok(model)
}

#[test]
#[ignore = "requires CUDA"]
fn hybrid_prefill_matches_steps_and_resets_the_state() -> Res<()> {
    let mut model = tiny_model("hybrid", false, 1)?;
    let words: Vec<_> = (0..41).map(|i| (i * 7 + 1) % 127).collect();
    let mut run = |n| {
        model.turn("read_tokens", n)?;
        let next = crate::rounds::read(model.as_mut(), &words)?;
        let d = model.device();
        let logits = d.logits.to_host_vec(&d.stream)?;
        Ok::<_, Box<dyn std::error::Error>>((next, logits[..128].to_vec()))
    };
    let (next, all) = run(128)?;
    assert!(all.iter().all(|v| v.is_finite()));
    assert!(all.iter().any(|v| v.abs() > 0.2));
    for chunk in [1, 8, 16, 128] {
        let (id, logits) = run(chunk)?;
        assert_eq!(id, next, "chunk {chunk}");
        let err = all
            .iter()
            .zip(&logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        assert!(err < 0.03, "chunk {chunk} max error {err}");
        if chunk == 128 {
            assert_eq!(all, logits);
        }
    }
    assert!(model.forward(&[3], 7).is_err());
    assert!(model.forward(&[128], 41).is_err());
    assert!(model.greedy_after(0).is_err());
    model.forward(&[next], 41)?;
    model.begin(0)?;
    assert!(model.greedy_after(1).is_err());
    assert!(model.forward(&[10], 42).is_err());
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn hybrid_checkpoints_restore_exact_logits_only_for_unchanged_prefixes() -> Res<()> {
    use crate::kept::{Kept, Owner, Prompt};
    use crate::rounds::Writing;
    use crate::sharing::{Rules, Sharing};

    let mut model = tiny_model("prefix", false, 1)?;
    let m = model.as_mut();
    m.turn("read_tokens", 16)?;
    let holding = m.hold_copies(3)?;
    let mut kept = Kept::new(1, holding, 300.);
    (kept.shortest, kept.apart) = (16, 16);
    let rules = Rules {
        alone: Writing::PLAIN,
        together: Vec::new(),
        reading: crate::setting::Reading::Exact,
        part: 16,
        pause: 0.,
    };
    let mut sharing = Sharing::new(1, rules, kept);
    let mut run = |owner: &[u8], words: &[u32], expected: usize| -> Res<_> {
        let prompt = Prompt {
            words: words.to_vec(),
            owner: Owner::new(owner),
            is_turn: true,
            ..Prompt::default()
        };
        let (slot, cached) = sharing.begin(m, prompt)?;
        assert_eq!(cached, expected);
        let mut output = Vec::new();
        for _ in 0..12 {
            let (_, next) = sharing.step(m).pop().ok_or("missing output")?;
            let next = next?;
            if !next.is_empty() {
                let d = m.device();
                let logits = d.logits.to_host_vec(&d.stream)?;
                output.push((next, logits[..128].to_vec()));
                if output.len() == 3 {
                    break;
                }
            }
        }
        assert_eq!(output.len(), 3);
        sharing.end(m, slot);
        Ok(output)
    };
    let mut words: Vec<_> = (0..65).map(|i| (i * 7 + 1) % 127).collect();
    let first = run(b"one", &words, 0)?;
    assert_eq!(run(b"one", &words, 64)?, first);
    words[53] += 1;
    let changed = run(b"one", &words, 48)?;
    assert_ne!(first, changed);
    assert_eq!(run(b"two", &words, 0)?, changed);
    assert_eq!(run(b"two", &words[..49], 48)?, run(b"", &words[..49], 0)?);
    m.begin(0)?;
    m.keep(0, 0, 16)?;
    m.forward(&words[..16], 0)?;
    m.go_back(0, 0, &words[..16])?;
    m.wipe(0)?;
    assert!(m.go_back(0, 0, &words[..16]).is_err());
    assert!(m.keep(0, 0, 7).is_err());
    assert!(m.keep(0, 3, 16).is_err());
    Ok(())
}
