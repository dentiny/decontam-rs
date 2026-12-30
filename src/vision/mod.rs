//! Vision decontamination primitives: 3-layer image funnel combining exact SHA-256,
//! 64-bit DCT perceptual hashing (POPCNT Hamming search), and L2-normalized semantic
//! vector cosine similarity.
//!
//! Designed as a standalone module (future `decontam-vision` crate).

pub mod config;
pub mod index;
pub mod phash;
pub mod vector;

pub use config::{PhashConfig, VectorConfig, VisionConfig};
pub use index::{
    sha256_bytes, EvalImage, GrayscaleImage, ImageSample, VisionDecontamIndex, VisionMatchReason,
    VisionScreenResult,
};
pub use phash::{compute_dct_phash64, hamming_distance, PhashIndex, PhashMatch};
pub use vector::{VectorIndex, VectorMatch};
