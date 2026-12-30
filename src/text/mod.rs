//! Text decontamination index format, builder, and mmap query engine.
//!
//! Designed as a standalone module (future `decontam-text` crate) built on top of [`crate::norm`].

pub mod builder;
pub mod config;
pub mod format;
mod long_text;
mod misc;
mod short_text;

pub use builder::TextIndexBuilder;
pub use config::{
    BuildSummary, BuilderConfig, EvalItem, NgramConfig, ShortItemConfig, WrappedParagraphConfig,
};
