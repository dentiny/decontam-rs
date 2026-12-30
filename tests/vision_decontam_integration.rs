use std::f64::consts::PI;
use std::sync::Arc;
use std::thread;

use tempfile::tempdir;

use decontam_rs::vision::{
    EvalImage, GrayscaleImage, ImageSample, MmapVisionIndex, PhashConfig, VdecnReader,
    VectorConfig, VisionConfig, VisionDecontamIndex, VisionMatchReason,
};
use decontam_rs::DecontamError;

fn make_rich_gray(w: usize, h: usize, brightness_shift: i16) -> GrayscaleImage {
    let mut pixels = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f64 / w as f64;
            let fy = y as f64 / h as f64;
            let dx = fx - 0.35;
            let dy = fy - 0.42;
            let blob = (-18.0 * (dx * dx + dy * dy)).exp() * 60.0;
            let waves = 28.0 * (fx * 2.3 * PI).sin()
                + 22.0 * (fy * 3.1 * PI + 0.7).cos()
                + 18.0 * ((fx + fy) * 4.5 * PI).sin();
            let v = (115.0 + blob + waves).round() as i16;
            pixels.push((v + brightness_shift).clamp(0, 255) as u8);
        }
    }
    GrayscaleImage {
        pixels,
        width: w,
        height: h,
    }
}

fn make_checker_gray(w: usize, h: usize) -> GrayscaleImage {
    let mut pixels = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let cell = ((x / 8) + (y / 8)) % 2;
            pixels.push(if cell == 0 { 20 } else { 235 });
        }
    }
    GrayscaleImage {
        pixels,
        width: w,
        height: h,
    }
}

#[test]
fn three_layer_vision_funnel_catches_exact_phash_and_semantic_matches() {
    let cfg = VisionConfig {
        check_exact_sha256: true,
        phash: Some(PhashConfig {
            max_hamming_distance: 4,
        }),
        vector: Some(VectorConfig {
            cosine_threshold: 0.92,
        }),
    };
    let mut idx = VisionDecontamIndex::new(cfg, Some(4)).unwrap();

    let eval_gray = make_rich_gray(64, 64, 0);
    idx.add_eval_image(&EvalImage {
        label: "mmmu_val_001".to_owned(),
        raw_bytes: Some(b"exact-jpeg-bytes-of-eval-image-001".to_vec()),
        grayscale: Some(eval_gray),
        embedding: Some(vec![0.8, 0.6, 0.0, 0.0]),
        ..Default::default()
    })
    .unwrap();

    assert_eq!(idx.exact_count(), 1);
    assert_eq!(idx.phash_count(), 1);
    assert_eq!(idx.vector_count(), 1);

    // 1. Clean negative image passes all 3 layers
    let clean = idx
        .screen(&ImageSample {
            raw_bytes: Some(b"completely-different-image".to_vec()),
            grayscale: Some(make_checker_gray(64, 64)),
            embedding: Some(vec![0.0, 0.0, 1.0, 0.0]),
            ..Default::default()
        })
        .unwrap();
    assert!(!clean.contaminated);
    assert!(clean.reasons.is_empty());

    // 2. Layer 1 (Exact SHA-256) catches verbatim copy even without pixels/embeddings
    let exact_hit = idx
        .screen(&ImageSample {
            raw_bytes: Some(b"exact-jpeg-bytes-of-eval-image-001".to_vec()),
            ..Default::default()
        })
        .unwrap();
    assert!(exact_hit.contaminated);
    assert_eq!(
        exact_hit.reasons,
        vec![VisionMatchReason::ExactSha256 {
            label: "mmmu_val_001".to_owned()
        }]
    );

    // 3. Layer 2 (pHash) catches resized + brightened re-encoded image (different bytes!)
    let phash_hit = idx
        .screen(&ImageSample {
            raw_bytes: Some(b"reencoded-resized-bytes".to_vec()),
            grayscale: Some(make_rich_gray(96, 96, 15)),
            embedding: Some(vec![0.0, 0.0, 0.0, 1.0]),
            ..Default::default()
        })
        .unwrap();
    assert!(phash_hit.contaminated);
    assert!(phash_hit.reasons.iter().any(|r| matches!(
        r,
        VisionMatchReason::Phash { label, hamming_distance }
            if label == "mmmu_val_001" && *hamming_distance <= 4
    )));

    // 4. Layer 3 (Semantic vector) catches cropped/screenshot copy where SHA-256 & pHash both miss!
    let semantic_hit = idx
        .screen(&ImageSample {
            raw_bytes: Some(b"cropped-screenshot-bytes".to_vec()),
            grayscale: Some(make_checker_gray(64, 64)),
            embedding: Some(vec![0.79, 0.61, 0.05, 0.0]),
            ..Default::default()
        })
        .unwrap();
    assert!(semantic_hit.contaminated);
    assert_eq!(semantic_hit.reasons.len(), 1);
    assert!(matches!(
        &semantic_hit.reasons[0],
        VisionMatchReason::SemanticVector { label, cosine_similarity }
            if label == "mmmu_val_001" && *cosine_similarity >= 0.99
    ));
}

#[test]
fn rayon_vision_batch_screening_matches_sequential_and_rejects_bad_dims() {
    let mut idx = VisionDecontamIndex::new(VisionConfig::default(), Some(3)).unwrap();
    idx.add_eval_image(&EvalImage {
        label: "docvqa_01".to_owned(),
        embedding: Some(vec![1.0, 0.0, 0.0]),
        ..Default::default()
    })
    .unwrap();

    let samples: Vec<ImageSample> = (0..32)
        .map(|i| ImageSample {
            embedding: Some(if i % 5 == 0 {
                vec![0.99, 0.1, 0.0]
            } else {
                vec![0.0, 1.0, 0.0]
            }),
            ..Default::default()
        })
        .collect();

    let seq: Vec<_> = samples.iter().map(|s| idx.screen(s).unwrap()).collect();
    let par = idx.screen_batch(&samples).unwrap();
    assert_eq!(seq, par);

    // Fail-closed on dimension mismatch
    let bad = ImageSample {
        embedding: Some(vec![1.0, 0.0]),
        ..Default::default()
    };
    assert!(matches!(
        idx.screen(&bad),
        Err(DecontamError::InvalidConfig(_))
    ));
}

#[test]
fn vdecn_save_and_mmap_reader_match_in_memory_and_enforce_fail_closed() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("vision.vdecn");

    let cfg = VisionConfig {
        check_exact_sha256: true,
        phash: Some(PhashConfig {
            max_hamming_distance: 4,
        }),
        vector: Some(VectorConfig {
            cosine_threshold: 0.92,
        }),
    };
    let mut mem = VisionDecontamIndex::new(cfg.clone(), Some(4)).unwrap();
    mem.add_eval_image(&EvalImage {
        label: "mmmu_val_001".to_owned(),
        raw_bytes: Some(b"exact-bytes-001".to_vec()),
        grayscale: Some(make_rich_gray(64, 64, 0)),
        embedding: Some(vec![0.8, 0.6, 0.0, 0.0]),
        ..Default::default()
    })
    .unwrap();
    mem.add_eval_image(&EvalImage {
        label: "mmmu_val_001".to_owned(), // repeated label verifies string interning dedup
        raw_bytes: Some(b"exact-bytes-002".to_vec()),
        embedding: Some(vec![0.0, 0.0, 1.0, 0.0]),
        ..Default::default()
    })
    .unwrap();
    mem.save_to_path(&path).unwrap();

    let mmap_idx = MmapVisionIndex::open(&path, cfg.clone()).unwrap();
    assert_eq!(mmap_idx.index_sha256().len(), 64);
    // Repeated label interned once
    assert_eq!(mmap_idx.reader().metadata().labels, vec!["mmmu_val_001"]);
    assert_eq!(mmap_idx.reader().metadata().eval_image_count, 2);

    let probes = vec![
        // Clean
        ImageSample {
            raw_bytes: Some(b"clean".to_vec()),
            grayscale: Some(make_checker_gray(64, 64)),
            embedding: Some(vec![0.0, 0.0, 0.0, 1.0]),
            ..Default::default()
        },
        // Layer 1 exact
        ImageSample {
            raw_bytes: Some(b"exact-bytes-001".to_vec()),
            ..Default::default()
        },
        // Layer 2 pHash (resized + brighter)
        ImageSample {
            raw_bytes: Some(b"resized-bytes".to_vec()),
            grayscale: Some(make_rich_gray(96, 96, 15)),
            embedding: Some(vec![0.0, 0.0, 0.0, 1.0]),
            ..Default::default()
        },
        // Layer 3 semantic vector
        ImageSample {
            raw_bytes: Some(b"cropped-bytes".to_vec()),
            grayscale: Some(make_checker_gray(64, 64)),
            embedding: Some(vec![0.79, 0.61, 0.05, 0.0]),
            ..Default::default()
        },
    ];

    let mem_res = mem.screen_batch(&probes).unwrap();
    let mmap_res = mmap_idx.screen_batch(&probes).unwrap();
    assert_eq!(mem_res, mmap_res);

    // Concurrent shared mmap across threads
    let shared = Arc::new(mmap_idx);
    let mut handles = Vec::new();
    for _ in 0..4 {
        let s = Arc::clone(&shared);
        let p = path.clone();
        let c = cfg.clone();
        let probe = probes[3].clone();
        handles.push(thread::spawn(move || {
            let own = MmapVisionIndex::open(&p, c).unwrap();
            assert!(s.screen(&probe).unwrap().contaminated);
            assert!(own.screen(&probe).unwrap().contaminated);
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    // Fail-closed on truncated and trailing-garbage .vdecn files
    let raw = std::fs::read(&path).unwrap();
    let trunc = dir.path().join("trunc.vdecn");
    std::fs::write(&trunc, &raw[..raw.len() - 4]).unwrap();
    assert!(matches!(
        VdecnReader::open(&trunc),
        Err(DecontamError::InvalidIndex { .. })
    ));

    let extra = dir.path().join("extra.vdecn");
    let mut bad = raw;
    bad.extend_from_slice(b"junk");
    std::fs::write(&extra, &bad).unwrap();
    assert!(matches!(
        VdecnReader::open(&extra),
        Err(DecontamError::InvalidIndex { .. })
    ));
}
