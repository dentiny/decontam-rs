use std::sync::Arc;
use std::thread;

use tempfile::tempdir;

use decontam_rs::audio::{
    AcousticConfig, AdecnReader, AudioConfig, AudioDecontamIndex, AudioMatchReason, AudioSample,
    AudioVectorConfig, EvalAudio, MmapAudioIndex, PcmAudio,
};
use decontam_rs::text::{
    BuilderConfig, EvalItem, MatchReason, NgramConfig, TextDecontamIndex, TextIndexBuilder,
};
use decontam_rs::DecontamError;

fn synth_clip(sample_rate: u32, duration_sec: f32, seed: f32) -> Vec<f32> {
    let n = (sample_rate as f32 * duration_sec) as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / sample_rate as f32;
        let f1 = 420.0 + 380.0 * (2.0 * std::f32::consts::PI * (1.7 * t + seed)).sin();
        let f2 = 1250.0 + 620.0 * (2.0 * std::f32::consts::PI * (2.9 * t + seed)).cos();
        let f3 = 2800.0 + 900.0 * (2.0 * std::f32::consts::PI * (0.9 * t + seed)).sin();
        let env = 0.6 + 0.4 * (2.0 * std::f32::consts::PI * (4.1 * t)).sin();
        out.push(
            env * (0.45 * (2.0 * std::f32::consts::PI * f1 * t).sin()
                + 0.35 * (2.0 * std::f32::consts::PI * f2 * t).sin()
                + 0.20 * (2.0 * std::f32::consts::PI * f3 * t).sin()),
        );
    }
    out
}

#[test]
fn four_layer_audio_funnel_catches_exact_acoustic_vector_and_asr_transcript() {
    let dir = tempdir().unwrap();
    let text_idx_path = dir.path().join("asr_eval.decn");

    // Build a .decn text index holding ASR benchmark transcripts
    let mut text_builder = TextIndexBuilder::new(BuilderConfig {
        ngram: NgramConfig { order: 6 },
        wrapped_paragraph: None,
        short_item: None,
    })
    .unwrap();
    text_builder.add_eval_item(&EvalItem {
        text: "The quick brown fox jumps over the lazy dog in the quiet forest".to_owned(),
        ..Default::default()
    });
    text_builder.write_to_path(&text_idx_path).unwrap();
    let text_idx = Arc::new(TextDecontamIndex::open(&text_idx_path).unwrap());

    let cfg = AudioConfig {
        check_exact_sha256: true,
        acoustic: Some(AcousticConfig {
            min_match_frames: 16,
            max_bit_error_rate: 0.20,
        }),
        vector: Some(AudioVectorConfig {
            cosine_threshold: 0.92,
        }),
        check_transcript: true,
    };
    let mut audio_idx = AudioDecontamIndex::new(cfg, Some(4), Some(text_idx)).unwrap();

    let eval_pcm = synth_clip(16_000, 1.0, 0.0);
    audio_idx
        .add_eval_audio(&EvalAudio {
            label: "librispeech_clean_001".to_owned(),
            raw_bytes: Some(b"exact-flac-bytes-001".to_vec()),
            pcm: Some(PcmAudio {
                samples: eval_pcm.clone(),
                sample_rate: 16_000,
            }),
            embedding: Some(vec![0.8, 0.6, 0.0, 0.0]),
            ..Default::default()
        })
        .unwrap();

    assert_eq!(audio_idx.exact_count(), 1);
    assert_eq!(audio_idx.acoustic_count(), 1);
    assert_eq!(audio_idx.vector_count(), 1);

    // 1. Clean negative sample passes all 4 layers
    let clean = audio_idx
        .screen(&AudioSample {
            raw_bytes: Some(b"different-audio".to_vec()),
            pcm: Some(PcmAudio {
                samples: synth_clip(16_000, 1.0, 1.9),
                sample_rate: 16_000,
            }),
            embedding: Some(vec![0.0, 0.0, 1.0, 0.0]),
            transcript: Some(
                "Rust compiles memory safe native code without garbage collection.".to_owned(),
            ),
            ..Default::default()
        })
        .unwrap();
    assert!(!clean.contaminated);
    assert!(clean.reasons.is_empty());

    // 2. Layer 1: Exact SHA-256
    let exact_hit = audio_idx
        .screen(&AudioSample {
            raw_bytes: Some(b"exact-flac-bytes-001".to_vec()),
            ..Default::default()
        })
        .unwrap();
    assert!(exact_hit.contaminated);
    assert_eq!(
        exact_hit.reasons,
        vec![AudioMatchReason::ExactSha256 {
            label: "librispeech_clean_001".to_owned()
        }]
    );

    // 3. Layer 2: Embedded volume-scaled noisy sub-clip caught by acoustic fingerprint
    let mut podcast = synth_clip(16_000, 0.35, 2.7);
    podcast.extend(eval_pcm.iter().map(|&s| s * 0.45));
    let acoustic_hit = audio_idx
        .screen(&AudioSample {
            raw_bytes: Some(b"podcast-mp3-bytes".to_vec()),
            pcm: Some(PcmAudio {
                samples: podcast,
                sample_rate: 16_000,
            }),
            ..Default::default()
        })
        .unwrap();
    assert!(acoustic_hit.contaminated);
    assert!(acoustic_hit.reasons.iter().any(|r| matches!(
        r,
        AudioMatchReason::AcousticFingerprint { label, bit_error_rate, .. }
            if label == "librispeech_clean_001" && *bit_error_rate <= 0.20
    )));

    // 4. Layer 3: Semantic audio embedding
    let vec_hit = audio_idx
        .screen(&AudioSample {
            embedding: Some(vec![0.79, 0.61, 0.05, 0.0]),
            ..Default::default()
        })
        .unwrap();
    assert!(vec_hit.contaminated);
    assert!(vec_hit.reasons.iter().any(|r| matches!(
        r,
        AudioMatchReason::SemanticVector { label, cosine_similarity }
            if label == "librispeech_clean_001" && *cosine_similarity >= 0.99
    )));

    // 5. Layer 4: Completely different speaker/waveform, but same spoken benchmark sentence -> caught by ASR transcript bridge!
    let asr_hit = audio_idx
        .screen(&AudioSample {
            raw_bytes: Some(b"different-speaker-recording".to_vec()),
            pcm: Some(PcmAudio {
                samples: synth_clip(16_000, 0.8, 3.3),
                sample_rate: 16_000,
            }),
            embedding: Some(vec![0.0, 0.0, 0.0, 1.0]),
            transcript: Some(
                "Today I read aloud: the quick brown fox jumps over the lazy dog!".to_owned(),
            ),
            ..Default::default()
        })
        .unwrap();
    assert!(asr_hit.contaminated);
    assert!(asr_hit.reasons.iter().any(|r| matches!(
        r,
        AudioMatchReason::TranscriptMatch { reasons }
            if reasons.contains(&MatchReason::NgramMatch(6))
    )));

    // 6. Rayon parallel screen_batch parity
    let batch = vec![
        AudioSample {
            raw_bytes: Some(b"exact-flac-bytes-001".to_vec()),
            ..Default::default()
        },
        AudioSample {
            transcript: Some("unrelated speech".to_owned()),
            ..Default::default()
        },
        AudioSample {
            embedding: Some(vec![0.8, 0.6, 0.0, 0.0]),
            ..Default::default()
        },
    ];
    let seq: Vec<_> = batch.iter().map(|s| audio_idx.screen(s).unwrap()).collect();
    let par = audio_idx.screen_batch(&batch).unwrap();
    assert_eq!(seq, par);
}

#[test]
fn adecn_save_and_mmap_reader_match_in_memory_and_enforce_fail_closed() {
    let dir = tempdir().unwrap();
    let text_path = dir.path().join("asr.decn");
    let audio_path = dir.path().join("eval.adecn");

    let mut tb = TextIndexBuilder::new(BuilderConfig {
        ngram: NgramConfig { order: 6 },
        wrapped_paragraph: None,
        short_item: None,
    })
    .unwrap();
    tb.add_eval_item(&EvalItem {
        text: "The quick brown fox jumps over the lazy dog in the forest".to_owned(),
        ..Default::default()
    });
    tb.write_to_path(&text_path).unwrap();
    let text_idx = Arc::new(TextDecontamIndex::open(&text_path).unwrap());

    let cfg = AudioConfig::default();
    let mut mem =
        AudioDecontamIndex::new(cfg.clone(), Some(4), Some(Arc::clone(&text_idx))).unwrap();
    let eval_pcm = synth_clip(16_000, 1.0, 0.0);
    mem.add_eval_audio(&EvalAudio {
        label: "fleurs_en_01".to_owned(),
        raw_bytes: Some(b"exact-wav-bytes-01".to_vec()),
        pcm: Some(PcmAudio {
            samples: eval_pcm.clone(),
            sample_rate: 16_000,
        }),
        embedding: Some(vec![0.8, 0.6, 0.0, 0.0]),
        ..Default::default()
    })
    .unwrap();
    mem.add_eval_audio(&EvalAudio {
        label: "fleurs_en_01".to_owned(), // repeated label tests interning
        raw_bytes: Some(b"exact-wav-bytes-02".to_vec()),
        embedding: Some(vec![0.0, 0.0, 1.0, 0.0]),
        ..Default::default()
    })
    .unwrap();
    mem.save_to_path(&audio_path).unwrap();

    let mmap_idx =
        MmapAudioIndex::open(&audio_path, cfg.clone(), Some(Arc::clone(&text_idx))).unwrap();
    assert_eq!(mmap_idx.index_sha256().len(), 64);
    assert_eq!(mmap_idx.reader().metadata().labels, vec!["fleurs_en_01"]);
    assert_eq!(mmap_idx.reader().metadata().eval_audio_count, 2);

    let mut embedded = synth_clip(16_000, 0.3, 2.2);
    embedded.extend(eval_pcm.iter().map(|&s| s * 0.5));

    let probes = vec![
        // Clean
        AudioSample {
            raw_bytes: Some(b"clean-audio".to_vec()),
            pcm: Some(PcmAudio {
                samples: synth_clip(16_000, 0.8, 1.9),
                sample_rate: 16_000,
            }),
            embedding: Some(vec![0.0, 0.0, 0.0, 1.0]),
            transcript: Some("unrelated spoken sentence here".to_owned()),
            ..Default::default()
        },
        // Layer 1 exact
        AudioSample {
            raw_bytes: Some(b"exact-wav-bytes-01".to_vec()),
            ..Default::default()
        },
        // Layer 2 acoustic sub-clip
        AudioSample {
            pcm: Some(PcmAudio {
                samples: embedded,
                sample_rate: 16_000,
            }),
            ..Default::default()
        },
        // Layer 3 semantic vector
        AudioSample {
            embedding: Some(vec![0.79, 0.61, 0.05, 0.0]),
            ..Default::default()
        },
        // Layer 4 ASR transcript bridge
        AudioSample {
            transcript: Some(
                "Listen: the quick brown fox jumps over the lazy dog today!".to_owned(),
            ),
            ..Default::default()
        },
    ];

    let mem_res = mem.screen_batch(&probes).unwrap();
    let mmap_res = mmap_idx.screen_batch(&probes).unwrap();
    assert_eq!(mem_res, mmap_res);

    // Multi-thread concurrent shared mmap reads
    let shared = Arc::new(mmap_idx);
    let mut handles = Vec::new();
    for _ in 0..4 {
        let s = Arc::clone(&shared);
        let p = audio_path.clone();
        let c = cfg.clone();
        let t = Arc::clone(&text_idx);
        let probe = probes[2].clone();
        handles.push(thread::spawn(move || {
            let own = MmapAudioIndex::open(&p, c, Some(t)).unwrap();
            assert!(s.screen(&probe).unwrap().contaminated);
            assert!(own.screen(&probe).unwrap().contaminated);
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    // Fail-closed on truncated and trailing-garbage .adecn files
    let raw = std::fs::read(&audio_path).unwrap();
    let trunc = dir.path().join("trunc.adecn");
    std::fs::write(&trunc, &raw[..raw.len() - 4]).unwrap();
    assert!(matches!(
        AdecnReader::open(&trunc),
        Err(DecontamError::InvalidIndex { .. })
    ));

    let extra = dir.path().join("extra.adecn");
    let mut bad = raw;
    bad.extend_from_slice(b"junk");
    std::fs::write(&extra, &bad).unwrap();
    assert!(matches!(
        AdecnReader::open(&extra),
        Err(DecontamError::InvalidIndex { .. })
    ));
}
