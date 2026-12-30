//! Shared foundation primitives for the `decontam-rs` workspace:
//! fail-closed errors, alignment-safe binary mmap helpers, label interning,
//! and L2-normalized semantic vector search.

pub mod binary;
pub mod error;
pub mod intern;
pub mod vector;

pub use binary::{
    binary_search_sha256, dot_product_le_f32, hex_encode, read_le_u32, read_le_u64, sha256_bytes,
};
pub use error::{DecontamError, Result};
pub use intern::LabelInterner;
pub use vector::{l2_normalize, VectorIndex, VectorMatch};
