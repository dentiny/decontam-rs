//! Fast, mmap-backed benchmark decontamination library in Rust.

pub mod error;
pub mod format;
pub mod normalize;

pub use error::{DecontamError, Result};
