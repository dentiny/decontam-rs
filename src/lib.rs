//! Fast, mmap-backed benchmark decontamination library in Rust.
//!
//! Organized into decoupled modality modules so they can be promoted into
//! Cargo workspace crates (`decontam-norm`, `decontam-text`, `decontam-vision`,
//! `decontam-audio`, ...) cleanly once interfaces stabilize.

pub mod audio;
pub mod error;
pub mod norm;
pub mod text;
pub mod vision;

pub use error::{DecontamError, Result};
