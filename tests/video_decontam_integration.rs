use std::sync::Arc;

use tempfile::tempdir;

use decontam_rs::audio::{AudioMatchReason, AudioSample, EvalAudio};
use decontam_rs::text::{
    BuilderConfig, EvalItem, MatchReason, NgramConfig, TextDecontamIndex, TextIndexBuilder,
};
use decontam_rs::video::format::VIDEO_CONTAINER_FILE;
use decontam_rs::video::{
    EvalVideo, MmapVideoIndex, TemporalKeyframeConfig, VddecnReader, VideoConfig,
    VideoDecontamIndex, VideoFrame, VideoMatchReason, VideoSample,
};
use decontam_rs::vision::{EvalImage, ImageSample};
use decontam_rs::DecontamError;

#[test]
fn video_funnel_enforces_temporal_consensus_and_audio_asr_tracks() {
    let dir = tempdir().unwrap();
    let text_path = dir.path().join("video_asr.decn");

    let mut tb = TextIndexBuilder::new(BuilderConfig {
        ngram: NgramConfig { order: 6 },
        wrapped_paragraph: None,
        short_item: None,
    })
    .unwrap();
    tb.add_eval_item(&EvalItem {
        text: "In this physics lecture we derive the escape velocity from Mars".to_owned(),
        ..Default::default()
    });
    tb.write_to_path(&text_path).unwrap();
    let text_idx = Arc::new(TextDecontamIndex::open(&text_path).unwrap());

    let cfg = VideoConfig {
        check_exact_sha256: true,
        keyframes: Some(TemporalKeyframeConfig {
            min_matching_frames: 3,
            window_ms: Some(10_000),
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut idx = VideoDecontamIndex::new(cfg, Some(4), Some(4), Some(text_idx)).unwrap();

    idx.add_eval_video(&EvalVideo {
        label: "video_mme_001".to_owned(),
        raw_bytes: Some(b"exact-mp4-bytes-001".to_vec()),
        keyframes: vec![
            EvalImage {
                phash64: Some(0x1111_2222_3333_4444),
                embedding: Some(vec![1.0, 0.0, 0.0, 0.0]),
                ..Default::default()
            },
            EvalImage {
                phash64: Some(0x5555_6666_7777_8888),
                embedding: Some(vec![0.0, 1.0, 0.0, 0.0]),
                ..Default::default()
            },
            EvalImage {
                phash64: Some(0x9999_aaaa_bbbb_cccc),
                embedding: Some(vec![0.0, 0.0, 1.0, 0.0]),
                ..Default::default()
            },
        ],
        audio: Some(EvalAudio {
            raw_bytes: Some(b"eval-audio-track-001".to_vec()),
            embedding: Some(vec![0.8, 0.6, 0.0, 0.0]),
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap();

    // 1. Single stray matching frame (e.g. generic black/logo frame) -> NOT flagged!
    let stray = idx
        .screen(&VideoSample {
            keyframes: vec![
                VideoFrame {
                    timestamp_ms: 0,
                    image: ImageSample {
                        phash64: Some(0x1111_2222_3333_4444),
                        ..Default::default()
                    },
                },
                VideoFrame {
                    timestamp_ms: 2_000,
                    image: ImageSample {
                        phash64: Some(0xffff_ffff_ffff_ffff),
                        ..Default::default()
                    },
                },
            ],
            ..Default::default()
        })
        .unwrap();
    assert!(!stray.contaminated);

    // 2. 3 matching frames spread 30s apart (> 10s window) -> NOT flagged!
    let too_spread = idx
        .screen(&VideoSample {
            keyframes: vec![
                VideoFrame {
                    timestamp_ms: 0,
                    image: ImageSample {
                        phash64: Some(0x1111_2222_3333_4444),
                        ..Default::default()
                    },
                },
                VideoFrame {
                    timestamp_ms: 30_000,
                    image: ImageSample {
                        phash64: Some(0x5555_6666_7777_8888),
                        ..Default::default()
                    },
                },
                VideoFrame {
                    timestamp_ms: 60_000,
                    image: ImageSample {
                        phash64: Some(0x9999_aaaa_bbbb_cccc),
                        ..Default::default()
                    },
                },
            ],
            ..Default::default()
        })
        .unwrap();
    assert!(!too_spread.contaminated);

    // 3. 3 matching frames inside a 7s window (mix of near-pHash + semantic vector) -> FLAGGED!
    let clip_hit = idx
        .screen(&VideoSample {
            keyframes: vec![
                VideoFrame {
                    timestamp_ms: 15_000,
                    image: ImageSample {
                        phash64: Some(0x1111_2222_3333_4444 ^ (1u64 << 2)),
                        ..Default::default()
                    },
                },
                VideoFrame {
                    timestamp_ms: 18_000,
                    image: ImageSample {
                        embedding: Some(vec![0.05, 0.99, 0.0, 0.0]),
                        ..Default::default()
                    },
                },
                VideoFrame {
                    timestamp_ms: 22_000,
                    image: ImageSample {
                        phash64: Some(0x9999_aaaa_bbbb_cccc),
                        ..Default::default()
                    },
                },
            ],
            ..Default::default()
        })
        .unwrap();
    assert!(clip_hit.contaminated);
    assert_eq!(
        clip_hit.reasons,
        vec![VideoMatchReason::TemporalKeyframeMatch {
            label: "video_mme_001".to_owned(),
            matched_frames: 3,
            window_start_ms: 15_000,
            window_end_ms: 22_000,
        }]
    );

    // 4. Exact video SHA-256 hit
    let exact_hit = idx
        .screen(&VideoSample {
            raw_bytes: Some(b"exact-mp4-bytes-001".to_vec()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(
        exact_hit.reasons,
        vec![VideoMatchReason::ExactSha256 {
            label: "video_mme_001".to_owned()
        }]
    );

    // 5. Re-edited video with completely different visuals, caught via audio track + ASR transcript!
    let audio_hit = idx
        .screen(&VideoSample {
            audio: Some(AudioSample {
                embedding: Some(vec![0.79, 0.61, 0.02, 0.0]),
                transcript: Some(
                    "In this physics lecture we derive the escape velocity from Mars today."
                        .to_owned(),
                ),
                ..Default::default()
            }),
            ..Default::default()
        })
        .unwrap();
    assert!(audio_hit.contaminated);
    assert!(audio_hit.reasons.iter().any(|r| matches!(
        r,
        VideoMatchReason::AudioTrackMatch { reasons }
            if reasons.iter().any(|ar| matches!(ar, AudioMatchReason::SemanticVector { .. }))
            && reasons.iter().any(|ar| matches!(
                ar,
                AudioMatchReason::TranscriptMatch { reasons: tr }
                    if tr.contains(&MatchReason::NgramMatch(6))
            ))
    )));

    // 6. Rayon parallel batch parity
    let batch = vec![
        VideoSample {
            raw_bytes: Some(b"exact-mp4-bytes-001".to_vec()),
            ..Default::default()
        },
        VideoSample {
            raw_bytes: Some(b"clean-video".to_vec()),
            ..Default::default()
        },
    ];
    let seq: Vec<_> = batch.iter().map(|s| idx.screen(s).unwrap()).collect();
    let par = idx.screen_batch(&batch).unwrap();
    assert_eq!(seq, par);
}

#[test]
fn video_bundle_save_and_mmap_open_match_in_memory_and_fail_closed() {
    let dir = tempdir().unwrap();
    let text_path = dir.path().join("asr.decn");
    let bundle_dir = dir.path().join("video_bundle");

    let mut tb = TextIndexBuilder::new(BuilderConfig {
        ngram: NgramConfig { order: 6 },
        wrapped_paragraph: None,
        short_item: None,
    })
    .unwrap();
    tb.add_eval_item(&EvalItem {
        text: "In this physics lecture we derive the escape velocity from Mars".to_owned(),
        ..Default::default()
    });
    tb.write_to_path(&text_path).unwrap();
    let text_idx = Arc::new(TextDecontamIndex::open(&text_path).unwrap());

    let cfg = VideoConfig {
        check_exact_sha256: true,
        keyframes: Some(TemporalKeyframeConfig {
            min_matching_frames: 2,
            window_ms: Some(10_000),
            ..Default::default()
        }),
        ..Default::default()
    };

    let mut mem =
        VideoDecontamIndex::new(cfg.clone(), Some(4), Some(4), Some(Arc::clone(&text_idx)))
            .unwrap();
    mem.add_eval_video(&EvalVideo {
        label: "video_mme_002".to_owned(),
        raw_bytes: Some(b"mp4-exact-002".to_vec()),
        keyframes: vec![
            EvalImage {
                phash64: Some(0x1111_2222_3333_4444),
                embedding: Some(vec![1.0, 0.0, 0.0, 0.0]),
                ..Default::default()
            },
            EvalImage {
                phash64: Some(0x5555_6666_7777_8888),
                embedding: Some(vec![0.0, 1.0, 0.0, 0.0]),
                ..Default::default()
            },
        ],
        audio: Some(EvalAudio {
            raw_bytes: Some(b"audio-track-002".to_vec()),
            embedding: Some(vec![0.8, 0.6, 0.0, 0.0]),
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap();
    mem.save_to_dir(&bundle_dir).unwrap();

    let mmap_idx = MmapVideoIndex::open(&bundle_dir, cfg, Some(Arc::clone(&text_idx))).unwrap();
    assert_eq!(mmap_idx.index_sha256().len(), 64);
    assert!(mmap_idx.reader().metadata().has_keyframes_vdecn);
    assert!(mmap_idx.reader().metadata().has_audio_adecn);

    let probes = vec![
        VideoSample {
            raw_bytes: Some(b"clean".to_vec()),
            ..Default::default()
        },
        VideoSample {
            raw_bytes: Some(b"mp4-exact-002".to_vec()),
            ..Default::default()
        },
        VideoSample {
            keyframes: vec![
                VideoFrame {
                    timestamp_ms: 1_000,
                    image: ImageSample {
                        phash64: Some(0x1111_2222_3333_4444),
                        ..Default::default()
                    },
                },
                VideoFrame {
                    timestamp_ms: 5_000,
                    image: ImageSample {
                        embedding: Some(vec![0.01, 0.99, 0.0, 0.0]),
                        ..Default::default()
                    },
                },
            ],
            ..Default::default()
        },
        VideoSample {
            audio: Some(AudioSample {
                embedding: Some(vec![0.79, 0.61, 0.02, 0.0]),
                transcript: Some(
                    "In this physics lecture we derive the escape velocity from Mars now."
                        .to_owned(),
                ),
                ..Default::default()
            }),
            ..Default::default()
        },
    ];

    assert_eq!(
        mem.screen_batch(&probes).unwrap(),
        mmap_idx.screen_batch(&probes).unwrap()
    );

    // Fail-closed on corrupted video.vddecn
    let vddecn_path = bundle_dir.join(VIDEO_CONTAINER_FILE);
    let mut raw = std::fs::read(&vddecn_path).unwrap();
    raw.push(0x99);
    let bad_path = dir.path().join("bad.vddecn");
    std::fs::write(&bad_path, &raw).unwrap();
    assert!(matches!(
        VddecnReader::open(&bad_path),
        Err(DecontamError::InvalidIndex { .. })
    ));
}
