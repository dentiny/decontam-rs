use serde::{Deserialize, Serialize};

use decontam_core::{DecontamError, Result};

/// Configuration for 64-bit perceptual hash (pHash) Hamming-distance screening.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PhashConfig {
    /// Maximum Hamming distance (differing bits out of 64) considered a near-duplicate match (default: 4).
    pub max_hamming_distance: u32,
}

impl Default for PhashConfig {
    fn default() -> Self {
        Self {
            max_hamming_distance: 4,
        }
    }
}

impl PhashConfig {
    pub fn validate(&self) -> Result<()> {
        if self.max_hamming_distance > 64 {
            return Err(DecontamError::InvalidConfig(format!(
                "phash.max_hamming_distance must be in [0, 64], got {}",
                self.max_hamming_distance
            )));
        }
        Ok(())
    }
}

/// Configuration for L2-normalized embedding cosine-similarity screening (e.g., CLIP / SigLIP / DINOv2).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VectorConfig {
    /// Minimum cosine similarity in `(0.0, 1.0]` flagged as a semantic match (default: 0.92).
    pub cosine_threshold: f32,
}

impl Default for VectorConfig {
    fn default() -> Self {
        Self {
            cosine_threshold: 0.92,
        }
    }
}

impl VectorConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.cosine_threshold.is_finite()
            || self.cosine_threshold <= 0.0
            || self.cosine_threshold > 1.0
        {
            return Err(DecontamError::InvalidConfig(format!(
                "vector.cosine_threshold must be in (0.0, 1.0], got {}",
                self.cosine_threshold
            )));
        }
        Ok(())
    }
}

/// Top-level configuration for the 3-layer image decontamination funnel:
/// exact byte SHA-256 -> perceptual hash Hamming distance -> semantic vector cosine similarity.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VisionConfig {
    /// Check exact SHA-256 digest of raw image bytes (default: true).
    pub check_exact_sha256: bool,
    /// Optional 64-bit pHash screening (`None` disables it).
    pub phash: Option<PhashConfig>,
    /// Optional embedding cosine-similarity screening (`None` disables it).
    pub vector: Option<VectorConfig>,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            check_exact_sha256: true,
            phash: Some(PhashConfig::default()),
            vector: Some(VectorConfig::default()),
        }
    }
}

impl VisionConfig {
    pub fn validate(&self) -> Result<()> {
        if let Some(p) = &self.phash {
            p.validate()?;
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
    fn validates_phash_and_vector_configs() {
        assert!(VisionConfig::default().validate().is_ok());

        let bad_phash = PhashConfig {
            max_hamming_distance: 65,
        };
        assert!(matches!(
            bad_phash.validate(),
            Err(DecontamError::InvalidConfig(_))
        ));

        for bad in [0.0, -0.5, 1.01, f32::NAN, f32::INFINITY] {
            let cfg = VectorConfig {
                cosine_threshold: bad,
            };
            assert!(matches!(
                cfg.validate(),
                Err(DecontamError::InvalidConfig(_))
            ));
        }
    }
}
