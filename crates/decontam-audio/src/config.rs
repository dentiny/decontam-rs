use serde::{Deserialize, Serialize};

use decontam_core::{DecontamError, Result};

/// Configuration for acoustic sub-fingerprint matching (Philips / Haitsma-Kalker style).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AcousticConfig {
    /// Minimum number of contiguous aligned frames required to declare a match (default: 16, ~0.25s @ 16kHz).
    pub min_match_frames: usize,
    /// Maximum average Hamming bit-error rate in `[0.0, 0.5]` across the aligned window (default: 0.20).
    pub max_bit_error_rate: f32,
}

impl Default for AcousticConfig {
    fn default() -> Self {
        Self {
            min_match_frames: 16,
            max_bit_error_rate: 0.20,
        }
    }
}

impl AcousticConfig {
    pub fn validate(&self) -> Result<()> {
        if self.min_match_frames == 0 {
            return Err(DecontamError::InvalidConfig(
                "acoustic.min_match_frames must be >= 1".to_owned(),
            ));
        }
        if !self.max_bit_error_rate.is_finite()
            || self.max_bit_error_rate < 0.0
            || self.max_bit_error_rate > 0.5
        {
            return Err(DecontamError::InvalidConfig(format!(
                "acoustic.max_bit_error_rate must be in [0.0, 0.5], got {}",
                self.max_bit_error_rate
            )));
        }
        Ok(())
    }
}

/// Configuration for L2-normalized audio embedding cosine similarity (e.g., CLAP / WavLM / Whisper encoder).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AudioVectorConfig {
    /// Minimum cosine similarity in `(0.0, 1.0]` flagged as a semantic match (default: 0.92).
    pub cosine_threshold: f32,
}

impl Default for AudioVectorConfig {
    fn default() -> Self {
        Self {
            cosine_threshold: 0.92,
        }
    }
}

impl AudioVectorConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.cosine_threshold.is_finite()
            || self.cosine_threshold <= 0.0
            || self.cosine_threshold > 1.0
        {
            return Err(DecontamError::InvalidConfig(format!(
                "audio.vector.cosine_threshold must be in (0.0, 1.0], got {}",
                self.cosine_threshold
            )));
        }
        Ok(())
    }
}

/// Top-level configuration for the audio decontamination funnel:
/// exact byte SHA-256 -> acoustic sub-fingerprints -> semantic audio vector (+ optional ASR transcript bridge).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AudioConfig {
    /// Check exact SHA-256 digest of raw audio bytes (default: true).
    pub check_exact_sha256: bool,
    /// Optional acoustic fingerprint matching (`None` disables it).
    pub acoustic: Option<AcousticConfig>,
    /// Optional audio embedding cosine-similarity matching (`None` disables it).
    pub vector: Option<AudioVectorConfig>,
    /// Whether to screen supplied ASR transcripts against an attached text index (default: true).
    pub check_transcript: bool,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            check_exact_sha256: true,
            acoustic: Some(AcousticConfig::default()),
            vector: Some(AudioVectorConfig::default()),
            check_transcript: true,
        }
    }
}

impl AudioConfig {
    pub fn validate(&self) -> Result<()> {
        if let Some(a) = &self.acoustic {
            a.validate()?;
        }
        if let Some(v) = &self.vector {
            v.validate()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_audio_subconfigs() {
        assert!(AudioConfig::default().validate().is_ok());

        let bad_frames = AcousticConfig {
            min_match_frames: 0,
            max_bit_error_rate: 0.2,
        };
        assert!(matches!(
            bad_frames.validate(),
            Err(DecontamError::InvalidConfig(_))
        ));

        for bad_ber in [-0.1, 0.51, f32::NAN, f32::INFINITY] {
            let cfg = AcousticConfig {
                min_match_frames: 8,
                max_bit_error_rate: bad_ber,
            };
            assert!(matches!(
                cfg.validate(),
                Err(DecontamError::InvalidConfig(_))
            ));
        }

        let bad_vec = AudioVectorConfig {
            cosine_threshold: 0.0,
        };
        assert!(matches!(
            bad_vec.validate(),
            Err(DecontamError::InvalidConfig(_))
        ));
    }
}
