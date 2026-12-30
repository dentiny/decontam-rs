//! Fast, `mmap`-backed multimodal (text, vision, audio, video) benchmark decontamination library in Rust.
//!
//! This root facade crate re-exports the workspace sub-crates (`decontam-core`,
//! `decontam-norm`, `decontam-text`, `decontam-vision`, `decontam-audio`, `decontam-video`)
//! under a single unified namespace.

pub use decontam_audio as audio;
pub use decontam_core as core;
pub use decontam_core::error;
pub use decontam_core::{
    annotate_monotonic, DecontamError, DecontamScreener, IndexFormat, MmapIndexReader, Result,
    RowAnnotation, ScreeningOutcome,
};
pub use decontam_norm as norm;
pub use decontam_text as text;
pub use decontam_video as video;
pub use decontam_vision as vision;
