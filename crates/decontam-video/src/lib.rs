//! Video decontamination crate (`decontam-video`): 3-layer funnel combining exact video
//! SHA-256, temporal sliding-window keyframe consensus (`decontam-vision`), and audio / ASR
//! transcript track screening (`decontam-audio`) — both in-memory and `mmap`-backed bundles.

pub mod config;
pub mod format;
pub mod index;
pub mod reader;
mod writer;

pub use config::{TemporalKeyframeConfig, VideoConfig};
pub use index::{
    find_temporal_consensus, EvalVideo, TemporalConsensus, VideoDecontamIndex, VideoFrame,
    VideoMatchReason, VideoSample, VideoScreenResult,
};
pub use reader::{MmapVideoIndex, VddecnReader};
