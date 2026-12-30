//! Vision decontamination primitives: perceptual hashing (pHash-64 + POPCNT Hamming search)
//! and semantic embedding cosine similarity.
//!
//! Designed as a standalone module (future `decontam-vision` crate).

pub mod config;
pub mod phash;

pub use config::{PhashConfig, VectorConfig, VisionConfig};
pub use phash::{compute_dct_phash64, hamming_distance, PhashIndex, PhashMatch};
