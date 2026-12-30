//! Audio decontamination crate (`decontam-audio`): 4-layer funnel combining exact SHA-256,
//! Haitsma-Kalker acoustic sub-fingerprinting with time-offset voting, semantic audio
//! vector cosine similarity, and ASR transcript text bridging — both in-memory and `.adecn` `mmap`.

pub mod config;
pub mod fingerprint;
pub mod format;
pub mod index;
pub mod reader;
mod writer;

pub use config::{AcousticConfig, AudioConfig, AudioVectorConfig};
pub use fingerprint::{
    compute_acoustic_fingerprints, resample_linear_mono, AcousticFingerprintIndex, AcousticMatch,
    TARGET_SAMPLE_RATE,
};
pub use index::{
    AudioDecontamIndex, AudioMatchReason, AudioSample, AudioScreenResult, EvalAudio, PcmAudio,
};
pub use reader::{AdecnReader, MmapAudioIndex};
