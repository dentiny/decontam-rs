use std::fs;
use std::process::Command;

use serde_json::Value;
use tempfile::tempdir;

#[test]
fn cli_build_inspect_check_roundtrip() {
    let dir = tempdir().unwrap();
    let eval_path = dir.path().join("eval.jsonl");
    let idx_path = dir.path().join("bench.decn");
    let corpus_path = dir.path().join("corpus.jsonl");
    let out_path = dir.path().join("results.jsonl");

    fs::write(
        &eval_path,
        concat!(
            r#"{"text":"A satellite orbits Mars at an altitude of four hundred kilometers above the equator","url":"https://eval.example.org/q1","canary":"CANARY-42"}"#,
            "\n",
            r#"{"text":"What is the capital of France?","choices":["Berlin","Paris"]}"#,
            "\n"
        ),
    )
    .unwrap();

    fs::write(
        &corpus_path,
        concat!(
            r#"{"text":"Completely unrelated Rust programming tutorial."}"#,
            "\n",
            r#"{"text":"Blog excerpt: orbits Mars at an altitude of four hundred kilometers above."}"#,
            "\n",
            r#"{"text":"A sate-\nllite orb-\nits Ma-\nrs at an alti-\ntude of four hun-\ndred kilo-\nmeters above"}"#,
            "\n",
            r#"{"text":"Trivia time: What is the capital of France? Let us check."}"#,
            "\n"
        ),
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_decontam");

    // 1. build
    let build_out = Command::new(bin)
        .args([
            "build",
            "--input",
            eval_path.to_str().unwrap(),
            "--output",
            idx_path.to_str().unwrap(),
            "--ngram-order",
            "8",
            "--wrapped-window",
            "30",
            "--wrapped-stride",
            "10",
            "--holdout-pattern",
            "mmlu_test",
        ])
        .output()
        .unwrap();
    assert!(
        build_out.status.success(),
        "build failed: {}",
        String::from_utf8_lossy(&build_out.stderr)
    );
    let build_json: Value = serde_json::from_slice(&build_out.stdout).unwrap();
    assert_eq!(build_json["eval_item_count"], 2);
    assert_eq!(build_json["ngram_order"], 8);
    assert_eq!(build_json["short_item_count"], 1);
    assert_eq!(build_json["holdout_pattern_count"], 1);

    // 2. inspect
    let inspect_out = Command::new(bin)
        .args(["inspect", idx_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(inspect_out.status.success());
    let inspect_json: Value = serde_json::from_slice(&inspect_out.stdout).unwrap();
    assert_eq!(inspect_json["ngram_order"], 8);
    assert_eq!(inspect_json["sha256"].as_str().unwrap().len(), 64);

    // 3. check
    let check_out = Command::new(bin)
        .args([
            "check",
            "--index",
            idx_path.to_str().unwrap(),
            "--input",
            corpus_path.to_str().unwrap(),
            "--output",
            out_path.to_str().unwrap(),
            "--batch-size",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        check_out.status.success(),
        "check failed: {}",
        String::from_utf8_lossy(&check_out.stderr)
    );

    let rows: Vec<Value> = fs::read_to_string(&out_path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0]["contaminated"], false);
    assert_eq!(rows[1]["contaminated"], true);
    assert_eq!(rows[2]["contaminated"], true);
    assert_eq!(rows[3]["contaminated"], true);
    assert_eq!(rows[0]["index_sha256"], inspect_json["sha256"]);
}

#[test]
fn cli_vision_build_inspect_check_roundtrip() {
    let dir = tempdir().unwrap();
    let eval_path = dir.path().join("eval_images.jsonl");
    let idx_path = dir.path().join("vision.vdecn");
    let samples_path = dir.path().join("samples.jsonl");
    let out_path = dir.path().join("vision_results.jsonl");

    let eval_sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let eval_phash: u64 = 0x1234_5678_9abc_def0;
    let near_phash: u64 = eval_phash ^ (1u64 << 3) ^ (1u64 << 25);

    fs::write(
        &eval_path,
        format!(
            "{{\"label\":\"mmmu_val_001\",\"sha256\":\"{eval_sha}\",\"phash64\":{eval_phash},\"embedding\":[0.8,0.6,0.0,0.0]}}\n"
        ),
    )
    .unwrap();

    fs::write(
        &samples_path,
        format!(
            concat!(
                "{{\"embedding\":[0.0,0.0,1.0,0.0]}}\n",
                "{{\"sha256\":\"{eval_sha}\"}}\n",
                "{{\"phash64\":{near_phash}}}\n",
                "{{\"embedding\":[0.79,0.61,0.05,0.0]}}\n"
            ),
            eval_sha = eval_sha,
            near_phash = near_phash
        ),
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_decontam");

    // 1. vision build
    let build_out = Command::new(bin)
        .args([
            "vision",
            "build",
            "--input",
            eval_path.to_str().unwrap(),
            "--output",
            idx_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build_out.status.success(),
        "vision build failed: {}",
        String::from_utf8_lossy(&build_out.stderr)
    );
    let build_json: Value = serde_json::from_slice(&build_out.stdout).unwrap();
    assert_eq!(build_json["exact_count"], 1);
    assert_eq!(build_json["phash_count"], 1);
    assert_eq!(build_json["vector_count"], 1);

    // 2. vision inspect
    let inspect_out = Command::new(bin)
        .args(["vision", "inspect", idx_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(inspect_out.status.success());
    let inspect_json: Value = serde_json::from_slice(&inspect_out.stdout).unwrap();
    assert_eq!(inspect_json["embedding_dim"], 4);
    assert_eq!(inspect_json["unique_labels"], 1);
    assert_eq!(inspect_json["sha256"].as_str().unwrap().len(), 64);

    // 3. vision check
    let check_out = Command::new(bin)
        .args([
            "vision",
            "check",
            "--index",
            idx_path.to_str().unwrap(),
            "--input",
            samples_path.to_str().unwrap(),
            "--output",
            out_path.to_str().unwrap(),
            "--batch-size",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        check_out.status.success(),
        "vision check failed: {}",
        String::from_utf8_lossy(&check_out.stderr)
    );

    let rows: Vec<Value> = fs::read_to_string(&out_path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0]["contaminated"], false);
    assert_eq!(rows[1]["contaminated"], true);
    assert_eq!(rows[1]["reasons"][0]["kind"], "exact_sha256");
    assert_eq!(rows[2]["contaminated"], true);
    assert_eq!(rows[2]["reasons"][0]["kind"], "phash");
    assert_eq!(rows[3]["contaminated"], true);
    assert_eq!(rows[3]["reasons"][0]["kind"], "semantic_vector");
    assert_eq!(rows[0]["index_sha256"], inspect_json["sha256"]);
}

#[test]
fn cli_audio_build_inspect_check_roundtrip_with_asr_bridge() {
    let dir = tempdir().unwrap();
    let eval_text_path = dir.path().join("asr_eval.jsonl");
    let text_idx_path = dir.path().join("asr_eval.decn");
    let eval_audio_path = dir.path().join("eval_audio.jsonl");
    let audio_idx_path = dir.path().join("audio.adecn");
    let samples_path = dir.path().join("audio_samples.jsonl");
    let out_path = dir.path().join("audio_results.jsonl");

    let eval_sha = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";
    let eval_fps: Vec<u32> = (0..24u32)
        .map(|i| 0x1000_0001u32.wrapping_mul(i + 1))
        .collect();
    let mut embedded_fps: Vec<u32> = (0..6u32).map(|i| 0xdead_0000 + i).collect();
    embedded_fps.extend_from_slice(&eval_fps);

    fs::write(
        &eval_text_path,
        "{\"text\":\"The quick brown fox jumps over the lazy dog in the forest\"}\n",
    )
    .unwrap();
    fs::write(
        &eval_audio_path,
        format!(
            "{{\"label\":\"librispeech_01\",\"sha256\":\"{eval_sha}\",\"fingerprints\":{},\"embedding\":[0.8,0.6,0.0,0.0]}}\n",
            serde_json::to_string(&eval_fps).unwrap()
        ),
    )
    .unwrap();
    fs::write(
        &samples_path,
        format!(
            concat!(
                "{{\"embedding\":[0.0,0.0,1.0,0.0],\"transcript\":\"completely unrelated audio\"}}\n",
                "{{\"sha256\":\"{eval_sha}\"}}\n",
                "{{\"fingerprints\":{embedded_fps}}}\n",
                "{{\"embedding\":[0.79,0.61,0.05,0.0]}}\n",
                "{{\"transcript\":\"Re-spoken: the quick brown fox jumps over the lazy dog today\"}}\n"
            ),
            eval_sha = eval_sha,
            embedded_fps = serde_json::to_string(&embedded_fps).unwrap()
        ),
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_decontam");

    // 0. Build optional .decn text index for ASR transcript bridge
    let tb = Command::new(bin)
        .args([
            "build",
            "--input",
            eval_text_path.to_str().unwrap(),
            "--output",
            text_idx_path.to_str().unwrap(),
            "--ngram-order",
            "6",
            "--no-wrapped",
            "--no-short",
        ])
        .output()
        .unwrap();
    assert!(tb.status.success());

    // 1. audio build
    let build_out = Command::new(bin)
        .args([
            "audio",
            "build",
            "--input",
            eval_audio_path.to_str().unwrap(),
            "--output",
            audio_idx_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build_out.status.success(),
        "audio build failed: {}",
        String::from_utf8_lossy(&build_out.stderr)
    );
    let build_json: Value = serde_json::from_slice(&build_out.stdout).unwrap();
    assert_eq!(build_json["exact_count"], 1);
    assert_eq!(build_json["acoustic_count"], 1);
    assert_eq!(build_json["vector_count"], 1);

    // 2. audio inspect
    let inspect_out = Command::new(bin)
        .args(["audio", "inspect", audio_idx_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(inspect_out.status.success());
    let inspect_json: Value = serde_json::from_slice(&inspect_out.stdout).unwrap();
    assert_eq!(inspect_json["embedding_dim"], 4);
    assert_eq!(inspect_json["clip_count"], 1);
    assert_eq!(inspect_json["total_fp_frames"], 24);
    assert_eq!(inspect_json["sha256"].as_str().unwrap().len(), 64);

    // 3. audio check with --text-index ASR bridge
    let check_out = Command::new(bin)
        .args([
            "audio",
            "check",
            "--index",
            audio_idx_path.to_str().unwrap(),
            "--text-index",
            text_idx_path.to_str().unwrap(),
            "--input",
            samples_path.to_str().unwrap(),
            "--output",
            out_path.to_str().unwrap(),
            "--batch-size",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        check_out.status.success(),
        "audio check failed: {}",
        String::from_utf8_lossy(&check_out.stderr)
    );

    let rows: Vec<Value> = fs::read_to_string(&out_path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(rows.len(), 5);
    assert_eq!(rows[0]["contaminated"], false);
    assert_eq!(rows[1]["contaminated"], true);
    assert_eq!(rows[1]["reasons"][0]["kind"], "exact_sha256");
    assert_eq!(rows[2]["contaminated"], true);
    assert_eq!(rows[2]["reasons"][0]["kind"], "acoustic_fingerprint");
    assert_eq!(rows[3]["contaminated"], true);
    assert_eq!(rows[3]["reasons"][0]["kind"], "semantic_vector");
    assert_eq!(rows[4]["contaminated"], true);
    assert_eq!(rows[4]["reasons"][0]["kind"], "transcript_match");
    assert_eq!(rows[0]["index_sha256"], inspect_json["sha256"]);
}

#[test]
fn cli_video_build_inspect_check_roundtrip() {
    let dir = tempdir().unwrap();
    let eval_path = dir.path().join("eval_videos.jsonl");
    let bundle_dir = dir.path().join("video_bundle");
    let samples_path = dir.path().join("video_samples.jsonl");
    let out_path = dir.path().join("video_results.jsonl");

    let eval_sha = "1111111111111111111111111111111111111111111111111111111111111111";
    let h1: u64 = 0x1111_2222_3333_4444;
    let h2: u64 = 0x5555_6666_7777_8888;
    let h3: u64 = 0x9999_aaaa_bbbb_cccc;

    fs::write(
        &eval_path,
        format!(
            "{{\"label\":\"video_mme_01\",\"sha256\":\"{eval_sha}\",\"keyframes\":[{{\"phash64\":{h1}}},{{\"phash64\":{h2}}},{{\"phash64\":{h3}}}],\"audio\":{{\"embedding\":[0.8,0.6,0.0,0.0]}}}}\n"
        ),
    )
    .unwrap();

    fs::write(
        &samples_path,
        format!(
            concat!(
                "{{\"keyframes\":[{{\"timestamp_ms\":0,\"phash64\":{h1}}}]}}\n",
                "{{\"sha256\":\"{eval_sha}\"}}\n",
                "{{\"keyframes\":[{{\"timestamp_ms\":1000,\"phash64\":{h1}}},{{\"timestamp_ms\":3000,\"phash64\":{h2}}},{{\"timestamp_ms\":6000,\"phash64\":{h3}}}]}}\n",
                "{{\"audio\":{{\"embedding\":[0.79,0.61,0.02,0.0]}}}}\n"
            ),
            eval_sha = eval_sha,
            h1 = h1,
            h2 = h2,
            h3 = h3
        ),
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_decontam");

    let build_out = Command::new(bin)
        .args([
            "video",
            "build",
            "--input",
            eval_path.to_str().unwrap(),
            "--output",
            bundle_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build_out.status.success(),
        "video build failed: {}",
        String::from_utf8_lossy(&build_out.stderr)
    );
    let build_json: Value = serde_json::from_slice(&build_out.stdout).unwrap();
    assert_eq!(build_json["eval_video_count"], 1);
    assert_eq!(build_json["has_keyframes_vdecn"], true);
    assert_eq!(build_json["has_audio_adecn"], true);

    let inspect_out = Command::new(bin)
        .args(["video", "inspect", bundle_dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(inspect_out.status.success());
    let inspect_json: Value = serde_json::from_slice(&inspect_out.stdout).unwrap();
    assert_eq!(inspect_json["exact_count"], 1);
    assert_eq!(inspect_json["sha256"].as_str().unwrap().len(), 64);

    let check_out = Command::new(bin)
        .args([
            "video",
            "check",
            "--index",
            bundle_dir.to_str().unwrap(),
            "--input",
            samples_path.to_str().unwrap(),
            "--output",
            out_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        check_out.status.success(),
        "video check failed: {}",
        String::from_utf8_lossy(&check_out.stderr)
    );

    let rows: Vec<Value> = fs::read_to_string(&out_path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0]["contaminated"], false); // single stray frame suppressed!
    assert_eq!(rows[1]["contaminated"], true);
    assert_eq!(rows[1]["reasons"][0]["kind"], "exact_sha256");
    assert_eq!(rows[2]["contaminated"], true);
    assert_eq!(rows[2]["reasons"][0]["kind"], "temporal_keyframe_match");
    assert_eq!(rows[3]["contaminated"], true);
    assert_eq!(rows[3]["reasons"][0]["kind"], "audio_track_match");
    assert_eq!(rows[0]["index_sha256"], inspect_json["sha256"]);
}
