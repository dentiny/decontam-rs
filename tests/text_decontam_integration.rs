use std::sync::Arc;
use std::thread;

use tempfile::tempdir;

use decontam_rs::norm::TextNormalizer;
use decontam_rs::text::{
    annotate_monotonic, BuilderConfig, Document, EvalItem, MatchReason, NgramConfig, RowAnnotation,
    ScreenOptions, ShortItemConfig, TextDecontamIndex, TextIndexBuilder, WrappedParagraphConfig,
};
use decontam_rs::DecontamError;

#[test]
fn end_to_end_all_five_defenses_and_clean_negatives() {
    let dir = tempdir().unwrap();
    let idx_path = dir.path().join("eval.decn");

    let cfg = BuilderConfig {
        ngram: NgramConfig { order: 8 },
        wrapped_paragraph: Some(WrappedParagraphConfig {
            window_chars: 30,
            stride_chars: 10,
            max_doc_freq: 3,
        }),
        short_item: Some(ShortItemConfig {
            min_chars: 15,
            max_doc_freq: 2,
        }),
    };

    let mut builder = TextIndexBuilder::new(cfg).unwrap();
    builder.add_holdout_pattern("mmlu_test");
    builder.add_eval_item(&EvalItem {
        text: "A satellite orbits Mars at an altitude of four hundred kilometers above the equator"
            .to_owned(),
        url: Some("https://www.EvalBench.org/tasks/mars-01/?v=2".to_owned()),
        repo: Some("https://github.com/EvalOrg/MarsBench.git".to_owned()),
        canary: Some("CANARY-XYZ-2026".to_owned()),
        ..Default::default()
    });
    builder.add_eval_item(&EvalItem {
        text: "What is the capital of France?".to_owned(),
        choices: vec!["A. Berlin".to_owned(), "B. Paris".to_owned()],
        ..Default::default()
    });
    builder.write_to_path(&idx_path).unwrap();

    let index = TextDecontamIndex::open(&idx_path).unwrap();
    let opts = ScreenOptions::default();

    // 1. Clean negative sample -> passes all defenses
    let clean = index.screen(
        &Document {
            text: "Rust ownership rules prevent data races at compile time.".to_owned(),
            url: Some("https://doc.rust-lang.org/book".to_owned()),
            repo: Some("rust-lang/rust".to_owned()),
            dataset: Some("common_crawl".to_owned()),
        },
        &opts,
    );
    assert!(!clean.contaminated);
    assert!(clean.reasons.is_empty());
    assert_eq!(clean.index_sha256, index.index_sha256());

    // 2. Long n-gram match embedded inside unrelated surrounding prose
    let ngram_hit = index.screen(
        &Document {
            text: "In my blog post I copied: orbits Mars at an altitude of four hundred kilometers and solved it.".to_owned(),
            ..Default::default()
        },
        &opts,
    );
    assert!(ngram_hit.contaminated);
    assert!(ngram_hit.reasons.contains(&MatchReason::NgramMatch(8)));

    // 3. Wrapped-paragraph match: PDF hyphenated line breaks shatter word tokens so 8-gram misses,
    //    but compact alphanumeric window catches it!
    let wrapped_hit = index.screen(
        &Document {
            text: "A sate-\nllite orb-\nits Ma-\nrs at an alti-\ntude of four hun-\ndred kilo-\nmeters above"
                .to_owned(),
            ..Default::default()
        },
        &opts,
    );
    assert!(wrapped_hit.contaminated);
    assert!(!wrapped_hit.reasons.contains(&MatchReason::NgramMatch(8)));
    assert!(wrapped_hit.reasons.contains(&MatchReason::WrappedParagraph));

    // 4. Short-item fallback match embedded inside a longer document
    let short_hit = index.screen(
        &Document {
            text: "Quiz question #7: What is the capital of France? Answer below.".to_owned(),
            ..Default::default()
        },
        &opts,
    );
    assert!(short_hit.contaminated);
    assert!(short_hit.reasons.contains(&MatchReason::ShortItem));

    // 5. URL, Repo, Holdout pattern, and Canary checks
    let meta_hit = index.screen(
        &Document {
            text: "Unrelated text with CANARY-XYZ-2026 inside.".to_owned(),
            url: Some("http://evalbench.org/tasks/mars-01".to_owned()),
            repo: Some("evalorg/marsbench".to_owned()),
            dataset: Some("public_mmlu_test_mirror".to_owned()),
        },
        &opts,
    );
    assert!(meta_hit.contaminated);
    assert!(meta_hit
        .reasons
        .contains(&MatchReason::HoldoutPattern("mmlu_test".to_owned())));
    assert!(meta_hit.reasons.contains(&MatchReason::ExactUrl));
    assert!(meta_hit.reasons.contains(&MatchReason::EvalRepo));
    assert!(meta_hit.reasons.contains(&MatchReason::Canary));
}

#[test]
fn rayon_batch_screening_matches_sequential() {
    let dir = tempdir().unwrap();
    let idx_path = dir.path().join("batch.decn");

    let mut builder = TextIndexBuilder::new(BuilderConfig {
        ngram: NgramConfig { order: 4 },
        wrapped_paragraph: None,
        short_item: None,
    })
    .unwrap();
    builder.add_eval_item(&EvalItem {
        text: "alpha beta gamma delta epsilon".to_owned(),
        ..Default::default()
    });
    builder.write_to_path(&idx_path).unwrap();

    let index = TextDecontamIndex::open(&idx_path).unwrap();
    let opts = ScreenOptions::default();

    let docs: Vec<Document> = (0..64)
        .map(|i| Document {
            text: if i % 7 == 0 {
                format!("prefix {i} alpha beta gamma delta suffix")
            } else {
                format!("completely clean document number {i}")
            },
            ..Default::default()
        })
        .collect();

    let seq: Vec<_> = docs.iter().map(|d| index.screen(d, &opts)).collect();
    let par = index.screen_batch(&docs, &opts);
    assert_eq!(seq, par);
}

#[test]
fn monotonic_annotation_never_unexcludes_or_unfails_rows() {
    let clean_res = decontam_rs::text::ScreenResult {
        contaminated: false,
        reasons: vec![],
        index_sha256: "abc".to_owned(),
    };
    let hit_res = decontam_rs::text::ScreenResult {
        contaminated: true,
        reasons: vec![MatchReason::NgramMatch(13)],
        index_sha256: "abc".to_owned(),
    };

    // Previously excluded row stays excluded even on a clean pass
    let already_excluded = RowAnnotation {
        excluded: Some(true),
        passed: Some(false),
    };
    assert_eq!(
        annotate_monotonic(already_excluded, &clean_res, true),
        RowAnnotation {
            excluded: Some(true),
            passed: Some(false),
        }
    );

    // Previously failed hygiene row stays passed=Some(false) even when clean
    let failed_other = RowAnnotation {
        excluded: Some(false),
        passed: Some(false),
    };
    assert_eq!(
        annotate_monotonic(failed_other, &clean_res, true),
        RowAnnotation {
            excluded: Some(false),
            passed: Some(false),
        }
    );

    // Unscreened clean row gets certified when certify_clean=true
    assert_eq!(
        annotate_monotonic(RowAnnotation::default(), &clean_res, true),
        RowAnnotation {
            excluded: Some(false),
            passed: Some(true),
        }
    );

    // Newly hit row becomes excluded=Some(true), passed=Some(false)
    assert_eq!(
        annotate_monotonic(RowAnnotation::default(), &hit_res, false),
        RowAnnotation {
            excluded: Some(true),
            passed: Some(false),
        }
    );
}

#[test]
fn fail_closed_on_missing_file_and_normalizer_version_mismatch() {
    let dir = tempdir().unwrap();
    let missing = dir.path().join("does_not_exist.decn");
    assert!(matches!(
        TextDecontamIndex::open(&missing),
        Err(DecontamError::Io { .. })
    ));

    let idx_path = dir.path().join("ver.decn");
    let builder = TextIndexBuilder::new(BuilderConfig::default()).unwrap();
    builder.write_to_path(&idx_path).unwrap();

    #[derive(Clone, Copy)]
    struct CustomNormalizerV2;
    impl TextNormalizer for CustomNormalizerV2 {
        fn version(&self) -> &'static str {
            "norm-v2-custom"
        }
        fn normalize_text(&self, input: &str) -> String {
            decontam_rs::norm::normalize_text(input)
        }
        fn compact_alnum(&self, input: &str) -> String {
            decontam_rs::norm::compact_alnum(input)
        }
    }

    assert!(matches!(
        TextDecontamIndex::open_with_normalizer(&idx_path, CustomNormalizerV2),
        Err(DecontamError::InvalidIndex { .. })
    ));
}

#[test]
fn concurrent_shared_mmap_readers_across_threads() {
    let dir = tempdir().unwrap();
    let idx_path = dir.path().join("shared.decn");

    let mut builder = TextIndexBuilder::new(BuilderConfig {
        ngram: NgramConfig { order: 4 },
        wrapped_paragraph: None,
        short_item: None,
    })
    .unwrap();
    builder.add_eval_item(&EvalItem {
        text: "shared memory mmap concurrency test".to_owned(),
        ..Default::default()
    });
    builder.write_to_path(&idx_path).unwrap();

    let shared_idx = Arc::new(TextDecontamIndex::open(&idx_path).unwrap());
    let mut handles = Vec::new();
    for t in 0..4 {
        let idx = Arc::clone(&shared_idx);
        let p = idx_path.clone();
        handles.push(thread::spawn(move || {
            // Also open an independent mmap handle on the same file
            let own = TextDecontamIndex::open(&p).unwrap();
            let hit = Document {
                text: format!("thread {t}: shared memory mmap concurrency"),
                ..Default::default()
            };
            assert!(idx.screen(&hit, &ScreenOptions::default()).contaminated);
            assert!(own.screen(&hit, &ScreenOptions::default()).contaminated);
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}
