//! Vision decontamination crate (`decontam-vision`): 3-layer image funnel combining
//! exact SHA-256, 64-bit DCT perceptual hashing (POPCNT Hamming search), and
//! L2-normalized semantic vector cosine similarity — both in-memory and `.vdecn` `mmap`.

pub mod config;
pub mod format;
pub mod index;
pub mod phash;
pub mod reader;
mod writer;

pub use config::{PhashConfig, VectorConfig, VisionConfig};
pub use decontam_core::vector::{self, VectorIndex, VectorMatch};
pub use index::{
    sha256_bytes, EvalImage, GrayscaleImage, ImageSample, VisionDecontamIndex, VisionMatchReason,
    VisionScreenResult,
};
pub use phash::{compute_dct_phash64, hamming_distance, PhashIndex, PhashMatch, PhashMihBands};
pub use reader::{MmapVisionIndex, VdecnReader};
