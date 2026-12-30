//! Shared foundation primitives for the `decontam-rs` workspace:
//! fail-closed errors, container traits (`IndexFormat`, `MappedContainer`, `MmapIndexReader`),
//! unified screening & monotonic annotation traits (`ScreeningOutcome`, `DecontamScreener`,
//! `RowAnnotation`, `annotate_monotonic`), alignment-safe binary mmap helpers, label interning,
//! and L2-normalized semantic vector search.

pub mod binary;
pub mod container;
pub mod error;
pub mod intern;
pub mod screening;
pub mod vector;

pub use binary::{
    binary_search_sha256, dot_product_le_f32, hex_encode, read_le_u32, read_le_u64, sha256_bytes,
    validate_label_id_section, write_exact_sha256_section,
};
pub use container::{
    write_atomic_container, IndexFormat, MappedContainer, MmapIndexReader, CONTAINER_HEADER_SIZE,
};
pub use error::{DecontamError, Result};
pub use intern::{intern_and_sort_sha256, ExactSha256Entry, LabelInterner};
pub use screening::{annotate_monotonic, DecontamScreener, RowAnnotation, ScreeningOutcome};
pub use vector::{l2_normalize, VectorIndex, VectorMatch};
