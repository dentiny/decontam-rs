use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, FixedSizeBinaryArray, FixedSizeListArray,
    Float32Array, LargeListArray, LargeStringArray, ListArray, RecordBatch, StringArray,
    StringViewArray, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use decontam_core::{DecontamError, Result};

/// Zero-copy borrowed view over Arrow `Utf8`, `LargeUtf8`, or `Utf8View` columns.
pub(crate) enum StringColumnView<'a> {
    Utf8(&'a StringArray),
    LargeUtf8(&'a LargeStringArray),
    Utf8View(&'a StringViewArray),
}

impl<'a> StringColumnView<'a> {
    pub(crate) fn from_batch(batch: &'a RecordBatch, col_name: &str) -> Result<Self> {
        let col = batch.column_by_name(col_name).ok_or_else(|| {
            DecontamError::InvalidConfig(format!("missing Arrow column {col_name:?}"))
        })?;
        match col.data_type() {
            DataType::Utf8 => Ok(Self::Utf8(
                col.as_any()
                    .downcast_ref::<StringArray>()
                    .expect("Utf8 downcast"),
            )),
            DataType::LargeUtf8 => Ok(Self::LargeUtf8(
                col.as_any()
                    .downcast_ref::<LargeStringArray>()
                    .expect("LargeUtf8 downcast"),
            )),
            DataType::Utf8View => Ok(Self::Utf8View(
                col.as_any()
                    .downcast_ref::<StringViewArray>()
                    .expect("Utf8View downcast"),
            )),
            other => Err(DecontamError::InvalidConfig(format!(
                "column {col_name:?} must be Utf8, LargeUtf8, or Utf8View; got {other:?}"
            ))),
        }
    }

    #[inline]
    pub(crate) fn get(&self, row: usize) -> Option<&'a str> {
        match self {
            Self::Utf8(arr) => (!arr.is_null(row)).then(|| arr.value(row)),
            Self::LargeUtf8(arr) => (!arr.is_null(row)).then(|| arr.value(row)),
            Self::Utf8View(arr) => (!arr.is_null(row)).then(|| arr.value(row)),
        }
    }
}

/// Zero-copy borrowed view over Arrow `FixedSizeBinary(32)` or `Binary` SHA-256 columns.
pub(crate) enum Sha256ColumnView<'a> {
    Fixed32(&'a FixedSizeBinaryArray),
    Binary(&'a BinaryArray),
}

impl<'a> Sha256ColumnView<'a> {
    pub(crate) fn from_batch(batch: &'a RecordBatch, col_name: &str) -> Result<Self> {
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
    pub(crate) fn get(&self, row: usize) -> Option<[u8; 32]> {
        let bytes = match self {
            Self::Fixed32(arr) => (!arr.is_null(row)).then(|| arr.value(row))?,
            Self::Binary(arr) => (!arr.is_null(row)).then(|| arr.value(row))?,
        };
        bytes.try_into().ok()
    }
}

/// Zero-copy borrowed view over Arrow `FixedSizeList(Float32)` embedding columns.
pub(crate) struct EmbeddingColumnView<'a> {
    list: &'a FixedSizeListArray,
    values: &'a [f32],
    dim: usize,
}

impl<'a> EmbeddingColumnView<'a> {
    pub(crate) fn from_batch(batch: &'a RecordBatch, col_name: &str) -> Result<Self> {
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
    pub(crate) fn get(&self, row: usize) -> Option<&'a [f32]> {
        if self.list.is_null(row) {
            return None;
        }
        let start = row * self.dim;
        Some(&self.values[start..start + self.dim])
    }
}

/// Zero-copy borrowed view over Arrow `List(UInt32)` or `LargeList(UInt32)` columns
/// (used for audio acoustic sub-fingerprints).
pub(crate) enum U32ListColumnView<'a> {
    List {
        arr: &'a ListArray,
        values: &'a [u32],
    },
    LargeList {
        arr: &'a LargeListArray,
        values: &'a [u32],
    },
}

impl<'a> U32ListColumnView<'a> {
    pub(crate) fn from_batch(batch: &'a RecordBatch, col_name: &str) -> Result<Self> {
        let col = batch.column_by_name(col_name).ok_or_else(|| {
            DecontamError::InvalidConfig(format!("missing Arrow column {col_name:?}"))
        })?;
        if let Some(arr) = col.as_any().downcast_ref::<ListArray>() {
            let vals = arr
                .values()
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| {
                    DecontamError::InvalidConfig(format!(
                        "column {col_name:?} child values must be UInt32; got {:?}",
                        arr.values().data_type()
                    ))
                })?;
            return Ok(Self::List {
                arr,
                values: vals.values(),
            });
        }
        if let Some(arr) = col.as_any().downcast_ref::<LargeListArray>() {
            let vals = arr
                .values()
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| {
                    DecontamError::InvalidConfig(format!(
                        "column {col_name:?} child values must be UInt32; got {:?}",
                        arr.values().data_type()
                    ))
                })?;
            return Ok(Self::LargeList {
                arr,
                values: vals.values(),
            });
        }
        Err(DecontamError::InvalidConfig(format!(
            "column {col_name:?} must be List(UInt32) or LargeList(UInt32); got {:?}",
            col.data_type()
        )))
    }

    #[inline]
    pub(crate) fn get(&self, row: usize) -> Option<&'a [u32]> {
        match self {
            Self::List { arr, values } => {
                if arr.is_null(row) {
                    return None;
                }
                let offsets = arr.value_offsets();
                Some(&values[offsets[row] as usize..offsets[row + 1] as usize])
            }
            Self::LargeList { arr, values } => {
                if arr.is_null(row) {
                    return None;
                }
                let offsets = arr.value_offsets();
                Some(&values[offsets[row] as usize..offsets[row + 1] as usize])
            }
        }
    }
}

/// Zero-copy borrowed view over Arrow `List(UInt64)` or `LargeList(UInt64)` columns
/// (used for video keyframe timestamps and keyframe pHash arrays).
pub(crate) enum U64ListColumnView<'a> {
    List {
        arr: &'a ListArray,
        values: &'a [u64],
    },
    LargeList {
        arr: &'a LargeListArray,
        values: &'a [u64],
    },
}

impl<'a> U64ListColumnView<'a> {
    pub(crate) fn from_batch(batch: &'a RecordBatch, col_name: &str) -> Result<Self> {
        let col = batch.column_by_name(col_name).ok_or_else(|| {
            DecontamError::InvalidConfig(format!("missing Arrow column {col_name:?}"))
        })?;
        if let Some(arr) = col.as_any().downcast_ref::<ListArray>() {
            let vals = arr
                .values()
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(|| {
                    DecontamError::InvalidConfig(format!(
                        "column {col_name:?} child values must be UInt64; got {:?}",
                        arr.values().data_type()
                    ))
                })?;
            return Ok(Self::List {
                arr,
                values: vals.values(),
            });
        }
        if let Some(arr) = col.as_any().downcast_ref::<LargeListArray>() {
            let vals = arr
                .values()
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(|| {
                    DecontamError::InvalidConfig(format!(
                        "column {col_name:?} child values must be UInt64; got {:?}",
                        arr.values().data_type()
                    ))
                })?;
            return Ok(Self::LargeList {
                arr,
                values: vals.values(),
            });
        }
        Err(DecontamError::InvalidConfig(format!(
            "column {col_name:?} must be List(UInt64) or LargeList(UInt64); got {:?}",
            col.data_type()
        )))
    }

    #[inline]
    pub(crate) fn get(&self, row: usize) -> Option<&'a [u64]> {
        match self {
            Self::List { arr, values } => {
                if arr.is_null(row) {
                    return None;
                }
                let offsets = arr.value_offsets();
                Some(&values[offsets[row] as usize..offsets[row + 1] as usize])
            }
            Self::LargeList { arr, values } => {
                if arr.is_null(row) {
                    return None;
                }
                let offsets = arr.value_offsets();
                Some(&values[offsets[row] as usize..offsets[row + 1] as usize])
            }
        }
    }
}

/// Append `contaminated`, `decontam_reasons`, and optional `decontam_index_sha256` columns
/// onto `batch` while preserving every original column zero-copy via `Arc::clone`.
pub(crate) fn append_decontam_columns(
    batch: &RecordBatch,
    row_results: &[(bool, String)],
    contaminated_col: &str,
    reasons_col: &str,
    index_sha256_col: Option<&str>,
    index_sha256: &str,
) -> Result<RecordBatch> {
    let num_rows = batch.num_rows();
    let contaminated_arr = BooleanArray::from_iter(row_results.iter().map(|(c, _)| Some(*c)));
    let reasons_arr = StringArray::from_iter_values(row_results.iter().map(|(_, r)| r.as_str()));

    let mut fields: Vec<Arc<Field>> = batch.schema().fields().iter().cloned().collect();
    let mut columns: Vec<ArrayRef> = batch.columns().to_vec();

    fields.push(Arc::new(Field::new(
        contaminated_col,
        DataType::Boolean,
        false,
    )));
    columns.push(Arc::new(contaminated_arr));

    fields.push(Arc::new(Field::new(reasons_col, DataType::Utf8, false)));
    columns.push(Arc::new(reasons_arr));

    if let Some(sha_col) = index_sha256_col {
        let sha_arr = StringArray::from_iter_values(std::iter::repeat_n(index_sha256, num_rows));
        fields.push(Arc::new(Field::new(sha_col, DataType::Utf8, false)));
        columns.push(Arc::new(sha_arr));
    }

    let out_schema = Arc::new(Schema::new_with_metadata(
        fields,
        batch.schema().metadata().clone(),
    ));
    RecordBatch::try_new(out_schema, columns)
        .map_err(|err| DecontamError::InvalidConfig(format!("failed to build output batch: {err}")))
}
