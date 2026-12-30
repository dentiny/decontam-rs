//! Zero-copy Apache Arrow `RecordBatch` decontamination adapters (`decontam-arrow`).
//!
//! Operates directly on Arrow columnar arrays (`StringArray`, `LargeStringArray`,
//! `StringViewArray`, `FixedSizeBinaryArray`, `UInt64Array`, `FixedSizeListArray<Float32>`)
//! without any Parquet dependency. All original columns are preserved zero-copy via
//! `Arc::clone` while lightweight `contaminated`, `decontam_reasons`, and optional
//! `decontam_index_sha256` columns are appended.

pub mod text;
pub mod vision;

pub use text::{screen_text_batch, TextBatchConfig};
pub use vision::{screen_vision_batch, VisionBatchConfig};
