//! Video decontamination crate (`decontam-video`): 3-layer funnel combining exact video
//! SHA-256, temporal sliding-window keyframe consensus (`decontam-vision`), and audio / ASR
//! transcript track screening (`decontam-audio`).

pub mod config;
pub mod index;

pub use config::{TemporalKeyframeConfig, VideoConfig};
pub use index::{
    EvalVideo, VideoDecontamIndex, VideoFrame, VideoMatchReason, VideoSample, VideoScreenResult,
};
