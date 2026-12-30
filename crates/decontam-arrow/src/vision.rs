use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, FixedSizeBinaryArray, FixedSizeListArray,
    Float32Array, RecordBatch, StringArray, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use decontam_core::{DecontamError, Result};
use decontam_vision::{MmapVisionIndex, VisionMatchReason};
use rayon::prelude::*;

/// Column-mapping configuration for screening a vision Arrow [`RecordBatch`].
#[derive(Debug, Clone)]
pub struct VisionBatchConfig {
    /// Optional 32-byte SHA-256 column (`FixedSizeBinary(32)` or `Binary`).
    pub sha256_col: Option<String>,
    /// Optional 64-bit pHash column (`UInt64`).
    pub phash_col: Option<String>,
    /// Optional embedding column (`FixedSizeList(Float32)`).
    pub embedding_col: Option<String>,
    /// Name of the appended boolean contamination column (default `"contaminated"`).
    pub contaminated_col: String,
    /// Name of the appended JSON reasons string column (default `"decontam_reasons"`).
    pub reasons_col: String,
    /// Optional name of the appended index SHA-256 audit column (default `Some("decontam_index_sha256")`).
    pub index_sha256_col: Option<String>,
}

impl Default for VisionBatchConfig {
    fn default() -> Self {
        Self {
            sha256_col: None,
            phash_col: None,
            embedding_col: None,
            contaminated_col: "contaminated".to_owned(),
            reasons_col: "decontam_reasons".to_owned(),
            index_sha256_col: Some("decontam_index_sha256".to_owned()),
        }
    }
}

enum Sha256ColumnView<'a> {
    Fixed32(&'a FixedSizeBinaryArray),
    Binary(&'a BinaryArray),
}

impl<'a> Sha256ColumnView<'a> {
    fn from_batch(batch: &'a RecordBatch, col_name: &str) -> Result<Self> {
        let col = batch.column_by_name(col_name).ok_or_else(|| {
            DecontamError::InvalidConfig(format!("missing Arrow column {col_name:?}"))
        })?;
        match col.data_type() {
            DataType::FixedSizeBinary(32) => Ok(Self::Fixed32(
                col.as_any()
                    .downcast_ref::<FixedSizeBinaryArray>()
                    .expect("FixedSizeBinary(32)"),
            )),
            DataType::Binary => Ok(Self::Binary(
                col.as_any().downcast_ref::<BinaryArray>().expect("Binary"),
            )),
            other => Err(DecontamError::InvalidConfig(format!(
                "sha256 column {col_name:?} must be FixedSizeBinary(32) or Binary; got {other:?}"
            ))),
        }
    }

    #[inline]
    fn get(&self, row: usize) -> Option<[u8; 32]> {
        let bytes = match self {
            Self::Fixed32(arr) => (!arr.is_null(row)).then(|| arr.value(row))?,
            Self::Binary(arr) => (!arr.is_null(row)).then(|| arr.value(row))?,
        };
        bytes.try_into().ok()
    }
}

struct EmbeddingColumnView<'a> {
    list: &'a FixedSizeListArray,
    values: &'a [f32],
    dim: usize,
}

impl<'a> EmbeddingColumnView<'a> {
    fn from_batch(batch: &'a RecordBatch, col_name: &str) -> Result<Self> {
        let col = batch.column_by_name(col_name).ok_or_else(|| {
            DecontamError::InvalidConfig(format!("missing Arrow column {col_name:?}"))
        })?;
        let list = col
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .ok_or_else(|| {
                DecontamError::InvalidConfig(format!(
                    "embedding column {col_name:?} must be FixedSizeList(Float32); got {:?}",
                    col.data_type()
                ))
            })?;
        let float_arr = list
            .values()
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| {
                DecontamError::InvalidConfig(format!(
                    "embedding column {col_name:?} child values must be Float32; got {:?}",
                    list.values().data_type()
                ))
            })?;
        let dim = list.value_length() as usize;
        Ok(Self {
            list,
            values: float_arr.values(),
            dim,
        })
    }

    /// Zero-copy `&[f32]` slice directly into the Arrow `Float32Array` buffer.
    #[inline]
    fn get(&self, row: usize) -> Option<&'a [f32]> {
        if self.list.is_null(row) {
            return None;
        }
        let start = row * self.dim;
        Some(&self.values[start..start + self.dim])
    }
}

/// Screen a vision Arrow [`RecordBatch`] zero-copy in parallel against an [`MmapVisionIndex`].
///
/// Original columns are preserved zero-copy via `Arc::clone`; `contaminated`, `decontam_reasons`,
/// and optional `decontam_index_sha256` columns are appended.
pub fn screen_vision_batch(
    index: &MmapVisionIndex,
    batch: &RecordBatch,
    cfg: &VisionBatchConfig,
) -> Result<RecordBatch> {
    let sha_col = cfg
        .sha256_col
        .as_deref()
        .map(|name| Sha256ColumnView::from_batch(batch, name))
        .transpose()?;

    let phash_col: Option<&UInt64Array> = cfg
        .phash_col
        .as_deref()
        .map(|name| {
            let col = batch.column_by_name(name).ok_or_else(|| {
                DecontamError::InvalidConfig(format!("missing Arrow column {name:?}"))
            })?;
            col.as_any().downcast_ref::<UInt64Array>().ok_or_else(|| {
                DecontamError::InvalidConfig(format!(
                    "phash column {name:?} must be UInt64; got {:?}",
                    col.data_type()
                ))
            })
        })
        .transpose()?;

    let emb_col = cfg
        .embedding_col
        .as_deref()
        .map(|name| EmbeddingColumnView::from_batch(batch, name))
        .transpose()?;

    let reader = index.reader();
    let vcfg = index.config();
    let num_rows = batch.num_rows();

    let row_results: Result<Vec<(bool, String)>> = (0..num_rows)
        .into_par_iter()
        .map(|row| {
            let mut reasons = Vec::new();

            if vcfg.check_exact_sha256 && reader.header().exact_count > 0 {
                if let Some(d) = sha_col.as_ref().and_then(|c| c.get(row)) {
                    if let Some(label) = reader.query_exact_sha256(&d) {
                        reasons.push(VisionMatchReason::ExactSha256 {
                            label: label.to_owned(),
                        });
                    }
                }
            }

            if let Some(phash_cfg) = &vcfg.phash {
                if reader.header().phash_count > 0 {
                    if let Some(arr) = phash_col {
                        if !arr.is_null(row) {
                            if let Some(m) =
                                reader.query_phash(arr.value(row), phash_cfg.max_hamming_distance)
                            {
                                reasons.push(VisionMatchReason::Phash {
                                    label: m.label,
                                    hamming_distance: m.hamming_distance,
                                });
                            }
                        }
                    }
                }
            }

            if let Some(vec_cfg) = &vcfg.vector {
                if reader.header().vector_count > 0 {
                    if let Some(emb) = emb_col.as_ref().and_then(|c| c.get(row)) {
                        if let Some(m) = reader.query_vector(emb, vec_cfg.cosine_threshold)? {
                            reasons.push(VisionMatchReason::SemanticVector {
                                label: m.label,
                                cosine_similarity: m.cosine_similarity,
                            });
                        }
                    }
                }
            }

            let contaminated = !reasons.is_empty();
            let reasons_json = serde_json::to_string(&reasons).unwrap_or_else(|_| "[]".to_owned());
            Ok((contaminated, reasons_json))
        })
        .collect();
    let row_results = row_results?;

    let contaminated_arr = BooleanArray::from_iter(row_results.iter().map(|(c, _)| Some(*c)));
    let reasons_arr = StringArray::from_iter_values(row_results.iter().map(|(_, r)| r.as_str()));

    let mut fields: Vec<Arc<Field>> = batch.schema().fields().iter().cloned().collect();
    let mut columns: Vec<ArrayRef> = batch.columns().to_vec();

    fields.push(Arc::new(Field::new(
        &cfg.contaminated_col,
        DataType::Boolean,
        false,
    )));
    columns.push(Arc::new(contaminated_arr));

    fields.push(Arc::new(Field::new(
        &cfg.reasons_col,
        DataType::Utf8,
        false,
    )));
    columns.push(Arc::new(reasons_arr));

    if let Some(sha_col_name) = &cfg.index_sha256_col {
        let sha = index.index_sha256();
        let sha_arr = StringArray::from_iter_values(std::iter::repeat_n(sha, num_rows));
        fields.push(Arc::new(Field::new(sha_col_name, DataType::Utf8, false)));
        columns.push(Arc::new(sha_arr));
    }

    let out_schema = Arc::new(Schema::new_with_metadata(
        fields,
        batch.schema().metadata().clone(),
    ));
    RecordBatch::try_new(out_schema, columns)
        .map_err(|err| DecontamError::InvalidConfig(format!("failed to build output batch: {err}")))
}

#[cfg(test)]
mod tests {
    use arrow_array::types::Float32Type;
    use tempfile::tempdir;

    use super::*;
    use decontam_vision::{EvalImage, VisionConfig, VisionDecontamIndex};

    #[test]
    fn screens_vision_record_batch_zero_copy_across_all_three_layers() {
        let dir = tempdir().unwrap();
        let idx_path = dir.path().join("vision.vdecn");

        let eval_sha = [0x42u8; 32];
        let eval_phash = 0x1234_5678_9abc_def0u64;

        let mut mem = VisionDecontamIndex::new(VisionConfig::default(), Some(4)).unwrap();
        mem.add_eval_image(&EvalImage {
            label: "mmmu_01".to_owned(),
            sha256: Some(eval_sha),
            phash64: Some(eval_phash),
            embedding: Some(vec![0.8, 0.6, 0.0, 0.0]),
            ..Default::default()
        })
        .unwrap();
        mem.save_to_path(&idx_path).unwrap();
        let mmap_idx = MmapVisionIndex::open(&idx_path, VisionConfig::default()).unwrap();

        let sha_arr = Arc::new(
            FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                vec![None, Some(eval_sha.as_slice()), None, None].into_iter(),
                32,
            )
            .unwrap(),
        );
        let phash_arr = Arc::new(UInt64Array::from(vec![
            Some(0xffff_ffff_ffff_ffff),
            None,
            Some(eval_phash ^ (1u64 << 2)),
            None,
        ]));
        let emb_arr = Arc::new(
            FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
                vec![
                    Some(vec![Some(0.0), Some(0.0), Some(1.0), Some(0.0)]),
                    None,
                    None,
                    Some(vec![Some(0.79), Some(0.61), Some(0.02), Some(0.0)]),
                ],
                4,
            ),
        );

        let schema = Arc::new(Schema::new(vec![
            Field::new("sha256", DataType::FixedSizeBinary(32), true),
            Field::new("phash64", DataType::UInt64, true),
            Field::new("embedding", emb_arr.data_type().clone(), true),
        ]));
        let batch = RecordBatch::try_new(schema, vec![sha_arr, phash_arr, emb_arr]).unwrap();

        let cfg = VisionBatchConfig {
            sha256_col: Some("sha256".to_owned()),
            phash_col: Some("phash64".to_owned()),
            embedding_col: Some("embedding".to_owned()),
            ..Default::default()
        };
        let out = screen_vision_batch(&mmap_idx, &batch, &cfg).unwrap();

        // Zero-copy preservation of all 3 original columns
        assert!(Arc::ptr_eq(out.column(0), batch.column(0)));
        assert!(Arc::ptr_eq(out.column(1), batch.column(1)));
        assert!(Arc::ptr_eq(out.column(2), batch.column(2)));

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

        let reasons = out
            .column_by_name("decontam_reasons")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(reasons.value(0), "[]");
        assert!(reasons.value(1).contains("exact_sha256"));
        assert!(reasons.value(2).contains("phash"));
        assert!(reasons.value(3).contains("semantic_vector"));
    }
}
