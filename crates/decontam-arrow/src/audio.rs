use arrow_array::RecordBatch;
use decontam_audio::{AudioMatchReason, MmapAudioIndex};
use decontam_core::Result;
use decontam_text::{DocumentRef, ScreenOptions};
use rayon::prelude::*;

use crate::columns::{
    append_decontam_columns, EmbeddingColumnView, Sha256ColumnView, StringColumnView,
    U32ListColumnView,
};

/// Column-mapping configuration for screening an audio Arrow [`RecordBatch`].
#[derive(Debug, Clone)]
pub struct AudioBatchConfig {
    /// Optional 32-byte SHA-256 column (`FixedSizeBinary(32)` or `Binary`).
    pub sha256_col: Option<String>,
    /// Optional acoustic sub-fingerprint column (`List(UInt32)` or `LargeList(UInt32)`).
    pub fingerprints_col: Option<String>,
    /// Optional audio embedding column (`FixedSizeList(Float32)`).
    pub embedding_col: Option<String>,
    /// Optional ASR transcript column (`Utf8`, `LargeUtf8`, or `Utf8View`).
    pub transcript_col: Option<String>,
    /// Name of the appended boolean contamination column (default `"contaminated"`).
    pub contaminated_col: String,
    /// Name of the appended JSON reasons string column (default `"decontam_reasons"`).
    pub reasons_col: String,
    /// Optional name of the appended index SHA-256 audit column (default `Some("decontam_index_sha256")`).
    pub index_sha256_col: Option<String>,
}

impl Default for AudioBatchConfig {
    fn default() -> Self {
        Self {
            sha256_col: None,
            fingerprints_col: None,
            embedding_col: None,
            transcript_col: None,
            contaminated_col: "contaminated".to_owned(),
            reasons_col: "decontam_reasons".to_owned(),
            index_sha256_col: Some("decontam_index_sha256".to_owned()),
        }
    }
}

/// Screen an audio Arrow [`RecordBatch`] zero-copy in parallel against an [`MmapAudioIndex`]
/// across all 4 layers (Exact SHA-256, acoustic `u32` fingerprints, L2 `f32` vectors, and ASR
/// transcripts bridged through an attached `.decn` text index).
pub fn screen_audio_batch(
    index: &MmapAudioIndex,
    batch: &RecordBatch,
    cfg: &AudioBatchConfig,
) -> Result<RecordBatch> {
    let sha_col = cfg
        .sha256_col
        .as_deref()
        .map(|name| Sha256ColumnView::from_batch(batch, name))
        .transpose()?;
    let fp_col = cfg
        .fingerprints_col
        .as_deref()
        .map(|name| U32ListColumnView::from_batch(batch, name))
        .transpose()?;
    let emb_col = cfg
        .embedding_col
        .as_deref()
        .map(|name| EmbeddingColumnView::from_batch(batch, name))
        .transpose()?;
    let transcript_col = cfg
        .transcript_col
        .as_deref()
        .map(|name| StringColumnView::from_batch(batch, name))
        .transpose()?;

    let reader = index.reader();
    let acfg = index.config();
    let text_idx = index.transcript_index();
    let text_opts = ScreenOptions::default();
    let num_rows = batch.num_rows();

    let row_results: Result<Vec<(bool, String)>> = (0..num_rows)
        .into_par_iter()
        .map(|row| {
            let mut reasons = Vec::new();

            if acfg.check_exact_sha256 && reader.header().exact_count > 0 {
                if let Some(d) = sha_col.as_ref().and_then(|c| c.get(row)) {
                    if let Some(label) = reader.query_exact_sha256(&d) {
                        reasons.push(AudioMatchReason::ExactSha256 {
                            label: label.to_owned(),
                        });
                    }
                }
            }

            if let Some(acoustic_cfg) = &acfg.acoustic {
                if reader.header().clip_count > 0 {
                    if let Some(fps) = fp_col.as_ref().and_then(|c| c.get(row)) {
                        if let Some(m) = reader.query_acoustic(fps, acoustic_cfg) {
                            reasons.push(AudioMatchReason::AcousticFingerprint {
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
                if reader.header().vector_count > 0 {
                    if let Some(emb) = emb_col.as_ref().and_then(|c| c.get(row)) {
                        if let Some(m) = reader.query_vector(emb, vec_cfg.cosine_threshold)? {
                            reasons.push(AudioMatchReason::SemanticVector {
                                label: m.label,
                                cosine_similarity: m.cosine_similarity,
                            });
                        }
                    }
                }
            }

            if acfg.check_transcript {
                if let (Some(tidx), Some(text)) =
                    (text_idx, transcript_col.as_ref().and_then(|c| c.get(row)))
                {
                    let res = tidx.screen_ref(
                        DocumentRef {
                            text,
                            ..Default::default()
                        },
                        &text_opts,
                    );
                    if res.contaminated {
                        reasons.push(AudioMatchReason::TranscriptMatch {
                            reasons: res.reasons,
                        });
                    }
                }
            }

            let contaminated = !reasons.is_empty();
            let reasons_json = serde_json::to_string(&reasons).unwrap_or_else(|_| "[]".to_owned());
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

    use arrow_array::types::{Float32Type, UInt32Type};
    use arrow_array::{
        Array, BooleanArray, FixedSizeBinaryArray, FixedSizeListArray, ListArray, StringArray,
    };
    use arrow_schema::{DataType, Field, Schema};
    use decontam_audio::{AudioConfig, AudioDecontamIndex, EvalAudio};
    use decontam_text::{
        BuilderConfig, EvalItem, NgramConfig, TextDecontamIndex, TextIndexBuilder,
    };
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn screens_audio_record_batch_zero_copy_across_all_four_layers() {
        let dir = tempdir().unwrap();
        let text_path = dir.path().join("asr.decn");
        let audio_path = dir.path().join("audio.adecn");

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

        let eval_sha = [0x33u8; 32];
        let eval_fps: Vec<u32> = (0..24u32)
            .map(|i| 0x1000_0001u32.wrapping_mul(i + 1))
            .collect();
        let mut embedded_fps: Vec<Option<u32>> = (0..4u32).map(|i| Some(0xdead_0000 + i)).collect();
        embedded_fps.extend(eval_fps.iter().map(|&v| Some(v)));

        let mut mem =
            AudioDecontamIndex::new(AudioConfig::default(), Some(4), Some(Arc::clone(&text_idx)))
                .unwrap();
        mem.add_eval_audio(&EvalAudio {
            label: "librispeech_01".to_owned(),
            sha256: Some(eval_sha),
            fingerprints: Some(eval_fps),
            embedding: Some(vec![0.8, 0.6, 0.0, 0.0]),
            ..Default::default()
        })
        .unwrap();
        mem.save_to_path(&audio_path).unwrap();
        let mmap_idx =
            MmapAudioIndex::open(&audio_path, AudioConfig::default(), Some(text_idx)).unwrap();

        let sha_arr = Arc::new(
            FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                vec![None, Some(eval_sha.as_slice()), None, None, None].into_iter(),
                32,
            )
            .unwrap(),
        );
        let fp_arr = Arc::new(ListArray::from_iter_primitive::<UInt32Type, _, _>(vec![
            None,
            None,
            Some(embedded_fps),
            None,
            None,
        ]));
        let emb_arr = Arc::new(
            FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
                vec![
                    Some(vec![Some(0.0), Some(0.0), Some(1.0), Some(0.0)]),
                    None,
                    None,
                    Some(vec![Some(0.79), Some(0.61), Some(0.02), Some(0.0)]),
                    None,
                ],
                4,
            ),
        );
        let transcript_arr = Arc::new(StringArray::from(vec![
            Some("clean spoken sentence"),
            None,
            None,
            None,
            Some("Re-spoken: the quick brown fox jumps over the lazy dog today"),
        ]));

        let schema = Arc::new(Schema::new(vec![
            Field::new("sha256", DataType::FixedSizeBinary(32), true),
            Field::new("fingerprints", fp_arr.data_type().clone(), true),
            Field::new("embedding", emb_arr.data_type().clone(), true),
            Field::new("transcript", DataType::Utf8, true),
        ]));
        let batch =
            RecordBatch::try_new(schema, vec![sha_arr, fp_arr, emb_arr, transcript_arr]).unwrap();

        let cfg = AudioBatchConfig {
            sha256_col: Some("sha256".to_owned()),
            fingerprints_col: Some("fingerprints".to_owned()),
            embedding_col: Some("embedding".to_owned()),
            transcript_col: Some("transcript".to_owned()),
            ..Default::default()
        };
        let out = screen_audio_batch(&mmap_idx, &batch, &cfg).unwrap();

        for i in 0..4 {
            assert!(Arc::ptr_eq(out.column(i), batch.column(i)));
        }
        let contaminated = out
            .column_by_name("contaminated")
            .unwrap()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        assert!(!contaminated.value(0));
        assert!(contaminated.value(1));
        assert!(contaminated.value(2));
        assert!(contaminated.value(3));
        assert!(contaminated.value(4));

        let reasons = out
            .column_by_name("decontam_reasons")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert!(reasons.value(1).contains("exact_sha256"));
        assert!(reasons.value(2).contains("acoustic_fingerprint"));
        assert!(reasons.value(3).contains("semantic_vector"));
        assert!(reasons.value(4).contains("transcript_match"));
    }
}
