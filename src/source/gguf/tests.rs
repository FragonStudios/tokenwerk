use super::{bonsai::mapped, *};
use Value::{Number, Numbers, Text, Texts};

fn qwen_parameters() -> HashMap<String, Value> {
    let mut keys = HashMap::new();
    for (k, n) in [
        ("block_count", 65),
        ("nextn_predict_layers", 1),
        ("full_attention_interval", 4),
        ("context_length", 262144),
        ("embedding_length", 5120),
        ("feed_forward_length", 17408),
        ("attention.head_count", 24),
        ("attention.head_count_kv", 4),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 128),
        ("ssm.group_count", 16),
        ("ssm.time_step_rank", 48),
        ("ssm.inner_size", 6144),
        ("rope.dimension_count", 64),
        ("rope.freq_base", 10000000),
    ] {
        keys.insert(format!("qwen35.{k}"), Number(n as f64));
    }
    let mut tokens = vec![String::new(); 128];
    tokens[125] = "<|endoftext|>".into();
    tokens[127] = "<|im_end|>".into();
    for (k, v) in [
        ("general.architecture", Text("qwen35".into())),
        ("qwen35.attention.layer_norm_rms_epsilon", Number(1e-6)),
        ("tokenizer.ggml.eos_token_id", Number(127.)),
        ("tokenizer.ggml.tokens", Texts(tokens)),
    ] {
        keys.insert(k.into(), v);
    }
    keys
}

fn metadata() -> Gguf {
    let mut keys = qwen_parameters();
    for (k, v) in [
        ("prism.hadamard.version", Number(1.)),
        ("prism.hadamard.block_size", Number(1024.)),
        (
            "prism.hadamard.transform",
            Text("normalized-sylvester-walsh-hadamard".into()),
        ),
        ("prism.hadamard.axis", Text("input-last-dimension".into())),
        ("prism.hadamard.sign_mode", Text("explicit".into())),
        (
            "prism.hadamard.weight_names",
            Texts(vec!["blk.0.ssm_out.weight".into(), "output.weight".into()]),
        ),
        (
            "prism.hadamard.inverse_weight_names",
            Texts(vec!["token_embd.weight".into()]),
        ),
        ("prism.hadamard.sign_widths", Numbers(vec![6144., 5120.])),
        (
            "prism.hadamard.sign_values",
            Numbers([vec![-1.; 6144], vec![1.; 5120]].concat()),
        ),
        ("prism.hadamard.gdn_v_grouped", Number(1.)),
    ] {
        keys.insert(k.into(), v);
    }
    let mut entries = HashMap::new();
    for (name, shape, code) in [
        ("blk.0.ssm_out.weight", vec![5120, 6144], 143),
        ("token_embd.weight", vec![128, 5120], 143),
        ("output.weight", vec![128, 5120], 143),
        ("blk.0.ssm_conv1d.weight", vec![10240, 4], 0),
        ("blk.64.nextn.eh_proj.weight", vec![5120, 10240], 2),
    ] {
        entries.insert(name.into(), tensor(shape, code, 0, 0, usize::MAX).unwrap());
    }
    Gguf {
        keys,
        file: TensorFile {
            maps: vec![],
            entries,
        },
        signs: HashMap::new(),
        vision_error: None,
    }
}

#[test]
fn qwen35_counts_only_target_layers_and_preserves_delta_roles() -> Result<(), String> {
    let mut source = metadata();
    let cfg = source.hybrid_config()?;
    assert_eq!(cfg.layers.len(), 64);
    assert!(cfg.mtp);
    assert_eq!(cfg.layers[0], cfg.layers[2]);
    assert_ne!(cfg.layers[2], cfg.layers[3]);
    assert_eq!(cfg.full.rotary, 64);
    assert_eq!(cfg.delta.channels(), 10240);
    assert_eq!(cfg.stops, [127, 125]);
    assert_eq!(
        mapped("blk.0.ssm_alpha.weight", &cfg)?,
        "model.language_model.layers.0.linear_attn.in_proj_a.weight"
    );
    assert_eq!(
        mapped("blk.0.ssm_beta.weight", &cfg)?,
        "model.language_model.layers.0.linear_attn.in_proj_b.weight"
    );
    assert_eq!(
        mapped("blk.3.attn_q.weight", &cfg)?,
        "model.language_model.layers.3.self_attn.q_proj.weight"
    );
    assert_eq!(
        mapped("blk.64.attn_q.weight", &cfg)?,
        "mtp.layers.0.self_attn.q_proj.weight"
    );
    assert!(mapped("blk.65.attn_q.weight", &cfg).is_err());
    source.prepare()?;
    assert!(source.native_norms() && source.grouped_values());
    assert_eq!(source.file.entries["mtp.fc.weight"].kind, Kind::Q4_0);
    assert_eq!(source.file.entries["mtp.fc.weight"].shape, [5120, 10240]);
    assert_eq!(
        source.file.entries["model.language_model.layers.0.linear_attn.conv1d.weight"].shape,
        [10240, 1, 4]
    );
    let emb = source
        .hadamard("model.language_model.embed_tokens.weight")?
        .unwrap();
    let out = source
        .hadamard("model.language_model.layers.0.linear_attn.out_proj.weight")?
        .unwrap();
    assert!(emb.len() == 5120 && emb.iter().all(|&x| x == 1));
    assert!(std::ptr::eq(
        emb,
        source.hadamard("lm_head.weight")?.unwrap()
    ));
    assert!(out.len() == 6144 && out.iter().all(|&x| x == -1));
    assert!(source.hadamard("mtp.fc.weight")?.is_none());
    Ok(())
}

#[test]
fn qwen35_without_a_drafter_keeps_the_last_text_block() -> Result<(), String> {
    let mut source = metadata();
    source.keys.remove("qwen35.nextn_predict_layers");
    source.keys.insert("qwen35.block_count".into(), Number(64.));
    let Recipe::Hybrid(config) = source.recipe()? else {
        panic!()
    };
    assert_eq!(config.layers.len(), 64);
    assert!(!config.mtp);
    assert!(mapped("blk.64.nextn.eh_proj.weight", &config).is_err());
    for (name, n) in [
        ("block_count", 0.),
        ("nextn_predict_layers", 2.),
        ("full_attention_interval", 0.),
        ("ssm.time_step_rank", 0.),
        ("ssm.inner_size", 6143.),
        ("attention.key_length", 128.),
    ] {
        let mut bad = metadata();
        bad.keys.insert(format!("qwen35.{name}"), Number(n));
        assert!(bad.hybrid_config().is_err(), "{name}");
    }
    Ok(())
}

#[test]
fn reject_incompatible_prism_metadata_and_corrupt_signs() {
    for (key, value) in [
        ("gdn_v_grouped", Number(0.)),
        ("gdn_v_grouped", Number(2.)),
        ("version", Number(2.)),
        ("block_size", Number(512.)),
        ("axis", Text("output".into())),
        ("transform", Text("other".into())),
        ("sign_mode", Text("other".into())),
        ("sign_widths", Numbers(vec![6144., 6144.])),
        ("sign_widths", Numbers(vec![5120.])),
        ("sign_values", Numbers(vec![0.; 11264])),
        ("weight_names", Texts(vec!["output.weight".into()])),
        ("weight_names", Texts(vec!["token_embd.weight".into()])),
        ("inverse_weight_names", Texts(vec!["output.weight".into()])),
    ] {
        let mut source = metadata();
        source.keys.insert(format!("prism.hadamard.{key}"), value);
        assert!(source.prepare().is_err(), "{key}");
    }
    let mut missing = metadata();
    missing.keys.remove("prism.hadamard.gdn_v_grouped");
    assert!(missing.prepare().unwrap_err().contains("gdn_v_grouped"));
    let mut invalid = metadata();
    invalid
        .keys
        .insert("prism.hadamard.sign_values".into(), Text("bad".into()));
    assert!(invalid.prepare().unwrap_err().contains("sign_values"));
}

#[test]
fn gguf_quantized_rows_need_complete_blocks_and_valid_offsets() {
    assert_eq!(aligned(63, None).unwrap(), 64);
    assert_eq!(aligned(63, Some(&Number(128.))).unwrap(), 128);
    assert!(aligned(65, Some(&Number(0.))).is_err());
    assert!(aligned(usize::MAX, None).is_err());
    for (kind, width, bytes) in [(143, 128, 28), (2, 32, 18), (8, 32, 34)] {
        let item = tensor(vec![3, width], kind, 32, 64, 96 + 3 * bytes).unwrap();
        assert_eq!(item.bytes, 96..96 + 3 * bytes);
        assert!(tensor(vec![3, width], kind, 32, 64, 95 + 3 * bytes).is_err());
        assert!(tensor(vec![width, width - 1], kind, 0, 0, usize::MAX).is_err());
        assert!(tensor(vec![usize::MAX, width], kind, 0, 0, usize::MAX).is_err());
        assert!(tensor(vec![1, width], kind, usize::MAX, 1, usize::MAX).is_err());
    }
}
