use std::path::PathBuf;
use thiserror::Error;

/// Fail-closed errors returned while building, opening, or querying a decontamination index.
#[derive(Debug, Error)]
pub enum DecontamError {
    #[error("I/O error at {path:?}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("corrupted or unsupported index file {path:?}: {reason}")]
    InvalidIndex { path: PathBuf, reason: String },

    #[error("JSON serialization/deserialization error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, DecontamError>;
