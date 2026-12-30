use decontam_audio::AudioConfig;
use decontam_core::{DecontamError, Result};
use decontam_vision::VisionConfig;
use serde::{Deserialize, Serialize};

/// Configuration for temporal sliding-window keyframe consensus.
///
/// Requiring multiple frame hits within a bounded timestamp window suppresses
/// single-frame false positives (such as black fades, title cards, or channel logos)
/// while catching benchmark video clips embedded inside longer videos.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TemporalKeyframeConfig {
    /// Minimum number of matched keyframes for the same benchmark video label (default: 3).
    pub min_matching_frames: usize,
    /// Optional sliding timestamp window width in milliseconds (default: `Some(10_000)` = 10 s).
    /// When `None`, matches anywhere in the video count toward `min_matching_frames`.
    pub window_ms: Option<u64>,
    /// Per-frame vision screening thresholds (Exact SHA-256, pHash-64, semantic vector).
    pub vision: VisionConfig,
}

impl Default for TemporalKeyframeConfig {
    fn default() -> Self {
        Self {
            min_matching_frames: 3,
            window_ms: Some(10_000),
            vision: VisionConfig::default(),
        }
    }
}

impl TemporalKeyframeConfig {
    pub fn validate(&self) -> Result<()> {
        if self.min_matching_frames == 0 {
            return Err(DecontamError::InvalidConfig(
                "video.keyframes.min_matching_frames must be >= 1".to_owned(),
            ));
        }
        self.vision.validate()?;
        Ok(())
    }
}

/// Top-level configuration for the 3-layer video decontamination funnel:
/// exact video byte SHA-256 -> temporal sliding-window keyframe consensus -> audio/ASR track screening.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VideoConfig {
    /// Check exact SHA-256 digest of raw encoded video bytes (default: true).
    pub check_exact_sha256: bool,
    /// Optional temporal keyframe screening (`None` disables frame screening).
    pub keyframes: Option<TemporalKeyframeConfig>,
    /// Optional audio-track screening via `decontam-audio` (`None` disables audio screening).
    pub audio: Option<AudioConfig>,
}

impl Default for VideoConfig {
    fn default() -> Self {
        Self {
            check_exact_sha256: true,
            keyframes: Some(TemporalKeyframeConfig::default()),
            audio: Some(AudioConfig::default()),
        }
    }
}

impl VideoConfig {
    pub fn validate(&self) -> Result<()> {
        if let Some(kf) = &self.keyframes {
            kf.validate()?;
        }
        if let Some(a) = &self.audio {
            a.validate()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_video_config() {
        assert!(VideoConfig::default().validate().is_ok());

        let bad_kf = TemporalKeyframeConfig {
            min_matching_frames: 0,
            ..Default::default()
        };
        assert!(matches!(
            bad_kf.validate(),
            Err(DecontamError::InvalidConfig(_))
        ));
    }
}
