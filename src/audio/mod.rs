//! Audio decontamination primitives: 4-layer funnel combining exact SHA-256,
//! Haitsma-Kalker acoustic sub-fingerprinting with time-offset voting, semantic audio
//! vector cosine similarity, and ASR transcript text bridging.
//!
//! Designed as a standalone module (future `decontam-audio` crate).

pub mod config;
pub mod fingerprint;
pub mod index;

pub use config::{AcousticConfig, AudioConfig, AudioVectorConfig};
pub use fingerprint::{
    compute_acoustic_fingerprints, resample_linear_mono, AcousticFingerprintIndex, AcousticMatch,
    TARGET_SAMPLE_RATE,
};
pub use index::{
    AudioDecontamIndex, AudioMatchReason, AudioSample, AudioScreenResult, EvalAudio, PcmAudio,
};
