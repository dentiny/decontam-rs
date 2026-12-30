//! Zero-copy Apache Arrow `RecordBatch` decontamination adapters (`decontam-arrow`)
//! covering all four modalities: **text, vision, audio, and video** (zero Parquet dependencies).
//!
//! All original columns are preserved zero-copy via `Arc::clone` while lightweight
//! `contaminated` (`BooleanArray`), `decontam_reasons` (`StringArray`), and optional
//! `decontam_index_sha256` (`StringArray`) columns are appended.

pub mod audio;
mod columns;
pub mod screener;
pub mod text;
pub mod video;
pub mod vision;

pub use audio::{screen_audio_batch, AudioBatchConfig};
pub use screener::{
    AudioBatchScreener, RecordBatchScreener, TextBatchScreener, VideoBatchScreener,
    VisionBatchScreener,
};
pub use text::{screen_text_batch, TextBatchConfig};
pub use video::{screen_video_batch, VideoBatchConfig};
pub use vision::{screen_vision_batch, VisionBatchConfig};
