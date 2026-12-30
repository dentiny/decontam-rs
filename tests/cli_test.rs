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
