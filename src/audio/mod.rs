//! Audio decontamination primitives: Haitsma-Kalker acoustic sub-fingerprinting
//! with time-offset voting and Hamming bit-error-rate verification.
//!
//! Designed as a standalone module (future `decontam-audio` crate).

pub mod config;
pub mod fingerprint;

pub use config::{AcousticConfig, AudioConfig, AudioVectorConfig};
pub use fingerprint::{
    compute_acoustic_fingerprints, resample_linear_mono, AcousticFingerprintIndex, AcousticMatch,
    TARGET_SAMPLE_RATE,
};
