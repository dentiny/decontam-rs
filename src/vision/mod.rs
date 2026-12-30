//! Vision decontamination primitives: 3-layer image funnel combining exact SHA-256,
//! 64-bit DCT perceptual hashing (POPCNT Hamming search), and L2-normalized semantic
//! vector cosine similarity — both in-memory and read-only `mmap`-backed (`.vdecn`).
//!
//! Designed as a standalone module (future `decontam-vision` crate).

pub mod config;
pub mod format;
pub mod index;
pub mod phash;
pub mod reader;
pub mod vector;
pub(crate) mod writer;

pub use config::{PhashConfig, VectorConfig, VisionConfig};
pub use index::{
    sha256_bytes, EvalImage, GrayscaleImage, ImageSample, VisionDecontamIndex, VisionMatchReason,
    VisionScreenResult,
};
pub use phash::{compute_dct_phash64, hamming_distance, PhashIndex, PhashMatch};
pub use reader::{MmapVisionIndex, VdecnReader};
pub use vector::{VectorIndex, VectorMatch};
