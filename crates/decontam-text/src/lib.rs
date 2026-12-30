//! Text decontamination index format, builder, and mmap query engine (`decontam-text`).

pub mod builder;
pub mod config;
pub mod format;
pub mod index;
mod long_text;
mod misc;
pub mod reader;
mod short_text;
mod writer;

pub use builder::TextIndexBuilder;
pub use config::{
    BuildSummary, BuilderConfig, EvalItem, NgramConfig, ShortItemConfig, WrappedParagraphConfig,
};
pub use index::{
    annotate_monotonic, Document, DocumentRef, MatchReason, RowAnnotation, ScreenOptions,
    ScreenResult, TextDecontamIndex,
};
pub use reader::DecnReader;
