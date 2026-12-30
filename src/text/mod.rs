//! Text decontamination index format, builder, and mmap query engine.
//!
//! Designed as a standalone module (future `decontam-text` crate) built on top of [`crate::norm`].

pub mod builder;
pub mod format;

pub use builder::{
    BuildSummary, BuilderConfig, EvalItem, NgramConfig, ShortItemConfig, TextIndexBuilder,
    WrappedParagraphConfig,
};
