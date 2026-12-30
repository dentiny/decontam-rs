use std::collections::HashMap;

use arrow_array::RecordBatch;
use decontam_audio::AudioMatchReason;
use decontam_core::{DecontamError, Result};
use decontam_text::{DocumentRef, ScreenOptions};
use decontam_video::{find_temporal_consensus, MmapVideoIndex, VideoMatchReason};
use rayon::prelude::*;

use crate::columns::{
    append_decontam_columns, EmbeddingColumnView, Sha256ColumnView, StringColumnView,
    U32ListColumnView, U64ListColumnView,
};

/// Column-mapping configuration for screening a video Arrow [`RecordBatch`].
#[derive(Debug, Clone)]
pub struct VideoBatchConfig {
    /// Optional 32-byte encoded video SHA-256 column (`FixedSizeBinary(32)` or `Binary`).
    pub sha256_col: Option<String>,
    /// Optional keyframe timestamps in milliseconds (`List(UInt64)` or `LargeList(UInt64)`).
    pub keyframe_timestamps_ms_col: Option<String>,
    /// Optional keyframe 64-bit pHashes aligned 1:1 with `keyframe_timestamps_ms_col` (`List(UInt64)` / `LargeList(UInt64)`).
    pub keyframe_phashes_col: Option<String>,
    /// Optional audio track acoustic sub-fingerprints (`List(UInt32)` / `LargeList(UInt32)`).
    pub audio_fingerprints_col: Option<String>,
    /// Optional audio track semantic embedding (`FixedSizeList(Float32)`).
    pub audio_embedding_col: Option<String>,
    /// Optional ASR transcript column (`Utf8`, `LargeUtf8`, or `Utf8View`).
    pub transcript_col: Option<String>,
    /// Name of the appended boolean contamination column (default `"contaminated"`).
    pub contaminated_col: String,
    /// Name of the appended JSON reasons string column (default `"decontam_reasons"`).
    pub reasons_col: String,
    /// Optional name of the appended index SHA-256 audit column (default `Some("decontam_index_sha256")`).
    pub index_sha256_col: Option<String>,
}

impl Default for VideoBatchConfig {
    fn default() -> Self {
        Self {
            sha256_col: None,
            keyframe_timestamps_ms_col: None,
            keyframe_phashes_col: None,
            audio_fingerprints_col: None,
            audio_embedding_col: None,
            transcript_col: None,
            contaminated_col: "contaminated".to_owned(),
            reasons_col: "decontam_reasons".to_owned(),
            index_sha256_col: Some("decontam_index_sha256".to_owned()),
        }
    }
}

/// Screen a video Arrow [`RecordBatch`] zero-copy in parallel against an [`MmapVideoIndex`]
/// across all 3 layers (Exact video SHA-256, temporal sliding-window keyframe pHash consensus,
/// and audio/ASR track screening).
pub fn screen_video_batch(
    index: &MmapVideoIndex,
    batch: &RecordBatch,
    cfg: &VideoBatchConfig,
) -> Result<RecordBatch> {
    let sha_col = cfg
        .sha256_col
        .as_deref()
        .map(|name| Sha256ColumnView::from_batch(batch, name))
        .transpose()?;
    let kf_ts_col = cfg
        .keyframe_timestamps_ms_col
        .as_deref()
        .map(|name| U64ListColumnView::from_batch(batch, name))
        .transpose()?;
    let kf_phash_col = cfg
        .keyframe_phashes_col
        .as_deref()
        .map(|name| U64ListColumnView::from_batch(batch, name))
        .transpose()?;
    let audio_fp_col = cfg
        .audio_fingerprints_col
        .as_deref()
        .map(|name| U32ListColumnView::from_batch(batch, name))
        .transpose()?;
    let audio_emb_col = cfg
        .audio_embedding_col
        .as_deref()
        .map(|name| EmbeddingColumnView::from_batch(batch, name))
        .transpose()?;
    let transcript_col = cfg
        .transcript_col
        .as_deref()
        .map(|name| StringColumnView::from_batch(batch, name))
        .transpose()?;

    let vcfg = index.config();
    let vreader = index.reader();
    let kf_index = index.keyframes_index();
    let audio_index = index.audio_index();
    let text_opts = ScreenOptions::default();
    let num_rows = batch.num_rows();

    let row_results: Result<Vec<(bool, String)>> = (0..num_rows)
        .into_par_iter()
        .map(|row| {
            let mut reasons = Vec::new();

            // Layer 1: Exact video SHA-256
            if vcfg.check_exact_sha256 && vreader.header().exact_count > 0 {
                if let Some(d) = sha_col.as_ref().and_then(|c| c.get(row)) {
                    if let Some(label) = vreader.query_exact_sha256(&d) {
                        reasons.push(VideoMatchReason::ExactSha256 {
                            label: label.to_owned(),
                        });
                    }
                }
            }

            // Layer 2: Temporal sliding-window keyframe pHash consensus
            if let (Some(kf_cfg), Some(vidx)) = (&vcfg.keyframes, kf_index) {
                if let Some(phash_cfg) = &kf_cfg.vision.phash {
                    if let (Some(timestamps), Some(phashes)) = (
                        kf_ts_col.as_ref().and_then(|c| c.get(row)),
                        kf_phash_col.as_ref().and_then(|c| c.get(row)),
                    ) {
                        if timestamps.len() != phashes.len() {
                            return Err(DecontamError::InvalidConfig(format!(
                                "row {row}: keyframe_timestamps_ms len ({}) != keyframe_phashes len ({})",
                                timestamps.len(),
                                phashes.len()
                            )));
                        }
                        let mut hits_by_label: HashMap<String, Vec<u64>> = HashMap::new();
                        for (&ts, &ph) in timestamps.iter().zip(phashes.iter()) {
                            if let Some(m) = vidx
                                .reader()
                                .query_phash(ph, phash_cfg.max_hamming_distance)
                            {
                                hits_by_label.entry(m.label).or_default().push(ts);
                            }
                        }

                        let mut labels: Vec<String> = hits_by_label.keys().cloned().collect();
                        labels.sort();
                        for label in labels {
                            let ts_vec = hits_by_label.get_mut(&label).expect("label exists");
                            if let Some(c) = find_temporal_consensus(
                                ts_vec,
                                kf_cfg.min_matching_frames,
                                kf_cfg.window_ms,
                            ) {
                                reasons.push(VideoMatchReason::TemporalKeyframeMatch {
                                    label,
                                    matched_frames: c.matched_frames,
                                    window_start_ms: c.window_start_ms,
                                    window_end_ms: c.window_end_ms,
                                });
                            }
                        }
                    }
                }
            }

            // Layer 3: Audio track & ASR transcript bridge
            if let Some(aidx) = audio_index {
                let acfg = aidx.config();
                let areader = aidx.reader();
                let mut audio_reasons = Vec::new();

                if let Some(acoustic_cfg) = &acfg.acoustic {
                    if areader.header().clip_count > 0 {
                        if let Some(fps) = audio_fp_col.as_ref().and_then(|c| c.get(row)) {
                            if let Some(m) = areader.query_acoustic(fps, acoustic_cfg) {
                                audio_reasons.push(AudioMatchReason::AcousticFingerprint {
                                    label: m.label,
                                    bit_error_rate: m.bit_error_rate,
                                    matched_frames: m.matched_frames,
                                    frame_offset: m.frame_offset,
                                });
                            }
                        }
                    }
                }

                if let Some(vec_cfg) = &acfg.vector {
                    if areader.header().vector_count > 0 {
                        if let Some(emb) = audio_emb_col.as_ref().and_then(|c| c.get(row)) {
                            if let Some(m) = areader.query_vector(emb, vec_cfg.cosine_threshold)? {
                                audio_reasons.push(AudioMatchReason::SemanticVector {
                                    label: m.label,
                                    cosine_similarity: m.cosine_similarity,
                                });
                            }
                        }
                    }
                }

                if acfg.check_transcript {
                    if let (Some(tidx), Some(text)) = (
                        aidx.transcript_index(),
                        transcript_col.as_ref().and_then(|c| c.get(row)),
                    ) {
                        let res = tidx.screen_ref(
                            DocumentRef {
                                text,
                                ..Default::default()
                            },
                            &text_opts,
                        );
                        if res.contaminated {
                            audio_reasons.push(AudioMatchReason::TranscriptMatch {
                                reasons: res.reasons,
                            });
                        }
                    }
                }

                if !audio_reasons.is_empty() {
                    reasons.push(VideoMatchReason::AudioTrackMatch {
                        reasons: audio_reasons,
                    });
                }
            }

            let contaminated = !reasons.is_empty();
            let reasons_json =
                serde_json::to_string(&reasons).unwrap_or_else(|_| "[]".to_owned());
            Ok((contaminated, reasons_json))
        })
        .collect();
    let row_results = row_results?;

    append_decontam_columns(
        batch,
        &row_results,
        &cfg.contaminated_col,
        &cfg.reasons_col,
        cfg.index_sha256_col.as_deref(),
        index.index_sha256(),
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::types::{Float32Type, UInt64Type};
    use arrow_array::{
        Array, BooleanArray, FixedSizeBinaryArray, FixedSizeListArray, ListArray, StringArray,
    };
    use arrow_schema::{DataType, Field, Schema};
    use decontam_audio::EvalAudio;
    use decontam_text::{
        BuilderConfig, EvalItem, NgramConfig, TextDecontamIndex, TextIndexBuilder,
    };
    use decontam_video::{EvalVideo, TemporalKeyframeConfig, VideoConfig, VideoDecontamIndex};
    use decontam_vision::EvalImage;
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn screens_video_record_batch_zero_copy_with_temporal_consensus_and_audio() {
        let dir = tempdir().unwrap();
        let text_path = dir.path().join("video_asr.decn");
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

        let eval_sha = [0x77u8; 32];
        let h1 = 0x1111_2222_3333_4444u64;
        let h2 = 0x5555_6666_7777_8888u64;
        let h3 = 0x9999_aaaa_bbbb_ccccu64;

        let vcfg = VideoConfig {
            check_exact_sha256: true,
            keyframes: Some(TemporalKeyframeConfig {
                min_matching_frames: 3,
                window_ms: Some(10_000),
                ..Default::default()
            }),
            ..Default::default()
        };

        let mut mem =
            VideoDecontamIndex::new(vcfg.clone(), None, Some(4), Some(Arc::clone(&text_idx)))
                .unwrap();
        mem.add_eval_video(&EvalVideo {
            label: "video_mme_01".to_owned(),
            sha256: Some(eval_sha),
            keyframes: vec![
                EvalImage {
                    phash64: Some(h1),
                    ..Default::default()
                },
                EvalImage {
                    phash64: Some(h2),
                    ..Default::default()
                },
                EvalImage {
                    phash64: Some(h3),
                    ..Default::default()
                },
            ],
            audio: Some(EvalAudio {
                embedding: Some(vec![0.8, 0.6, 0.0, 0.0]),
                ..Default::default()
            }),
            ..Default::default()
        })
        .unwrap();
        mem.save_to_dir(&bundle_dir).unwrap();
        let mmap_idx = MmapVideoIndex::open(&bundle_dir, vcfg, Some(text_idx)).unwrap();

        let sha_arr = Arc::new(
            FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                vec![None, Some(eval_sha.as_slice()), None, None].into_iter(),
                32,
            )
            .unwrap(),
        );
        let ts_arr = Arc::new(ListArray::from_iter_primitive::<UInt64Type, _, _>(vec![
            Some(vec![Some(0)]), // single stray frame -> suppressed!
            None,
            Some(vec![Some(1_000), Some(4_000), Some(8_000)]), // 3 frames in 7s -> match!
            None,
        ]));
        let ph_arr = Arc::new(ListArray::from_iter_primitive::<UInt64Type, _, _>(vec![
            Some(vec![Some(h1)]),
            None,
            Some(vec![Some(h1 ^ (1u64 << 2)), Some(h2), Some(h3)]),
            None,
        ]));
        let emb_arr = Arc::new(
            FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
                vec![
                    None,
                    None,
                    None,
                    Some(vec![Some(0.79), Some(0.61), Some(0.02), Some(0.0)]),
                ],
                4,
            ),
        );
        let transcript_arr = Arc::new(StringArray::from(vec![
            None,
            None,
            None,
            Some("In this physics lecture we derive the escape velocity from Mars today"),
        ]));

        let schema = Arc::new(Schema::new(vec![
            Field::new("sha256", DataType::FixedSizeBinary(32), true),
            Field::new("kf_ts", ts_arr.data_type().clone(), true),
            Field::new("kf_phash", ph_arr.data_type().clone(), true),
            Field::new("audio_emb", emb_arr.data_type().clone(), true),
            Field::new("transcript", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![sha_arr, ts_arr, ph_arr, emb_arr, transcript_arr],
        )
        .unwrap();

        let cfg = VideoBatchConfig {
            sha256_col: Some("sha256".to_owned()),
            keyframe_timestamps_ms_col: Some("kf_ts".to_owned()),
            keyframe_phashes_col: Some("kf_phash".to_owned()),
            audio_embedding_col: Some("audio_emb".to_owned()),
            transcript_col: Some("transcript".to_owned()),
            ..Default::default()
        };
        let out = screen_video_batch(&mmap_idx, &batch, &cfg).unwrap();

        for i in 0..5 {
            assert!(Arc::ptr_eq(out.column(i), batch.column(i)));
        }
        let contaminated = out
            .column_by_name("contaminated")
            .unwrap()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        assert!(!contaminated.value(0)); // single stray frame suppressed
        assert!(contaminated.value(1));
        assert!(contaminated.value(2));
        assert!(contaminated.value(3));

        let reasons = out
            .column_by_name("decontam_reasons")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert!(reasons.value(1).contains("exact_sha256"));
        assert!(reasons.value(2).contains("temporal_keyframe_match"));
        assert!(reasons.value(3).contains("audio_track_match"));
    }
}
