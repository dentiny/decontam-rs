use std::collections::HashMap;
use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::Result;
use crate::vision::config::VisionConfig;
use crate::vision::phash::{compute_dct_phash64, PhashIndex};
use crate::vision::vector::VectorIndex;
use crate::vision::writer::{write_vdecn_file, LabelInterner, VisionWritePayload};

/// Compute the 32-byte SHA-256 digest of raw image bytes.
pub fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Optional grayscale pixel buffer used to compute `pHash-64` on the fly when no precomputed hash is given.
#[derive(Debug, Clone)]
pub struct GrayscaleImage {
    pub pixels: Vec<u8>,
    pub width: usize,
    pub height: usize,
}

/// Benchmark image record inserted into [`VisionDecontamIndex`].
#[derive(Debug, Clone, Default)]
pub struct EvalImage {
    pub label: String,
    /// Optional raw encoded image bytes (JPEG/PNG/WebP) for exact SHA-256 deduplication.
    pub raw_bytes: Option<Vec<u8>>,
    /// Optional precomputed exact SHA-256 digest (used if `raw_bytes` is `None`).
    pub sha256: Option<[u8; 32]>,
    /// Optional precomputed 64-bit DCT pHash.
    pub phash64: Option<u64>,
    /// Optional grayscale pixels to compute `pHash-64` automatically when `phash64` is `None`.
    pub grayscale: Option<GrayscaleImage>,
    /// Optional semantic embedding (e.g., CLIP / SigLIP / DINOv2).
    pub embedding: Option<Vec<f32>>,
}

/// Training image sample screened against [`VisionDecontamIndex`].
#[derive(Debug, Clone, Default)]
pub struct ImageSample {
    pub raw_bytes: Option<Vec<u8>>,
    pub sha256: Option<[u8; 32]>,
    pub phash64: Option<u64>,
    pub grayscale: Option<GrayscaleImage>,
    pub embedding: Option<Vec<f32>>,
}

/// Reason why an [`ImageSample`] was flagged as contaminated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VisionMatchReason {
    ExactSha256 {
        label: String,
    },
    Phash {
        label: String,
        hamming_distance: u32,
    },
    SemanticVector {
        label: String,
        cosine_similarity: f32,
    },
}

/// Output of screening one [`ImageSample`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionScreenResult {
    pub contaminated: bool,
    pub reasons: Vec<VisionMatchReason>,
}

/// Unified 3-layer image decontamination funnel:
/// 1. Exact byte SHA-256 (`O(1)` hash lookup — catches verbatim copies)
/// 2. 64-bit DCT perceptual hash (`PhashIndex` — catches resizes, JPEG re-encoding, brightness shifts)
/// 3. L2-normalized semantic vector (`VectorIndex` — catches crops, borders, screenshots, watermarks)
#[derive(Debug, Clone)]
pub struct VisionDecontamIndex {
    config: VisionConfig,
    exact_sha256: HashMap<[u8; 32], String>,
    phash: PhashIndex,
    vector: Option<VectorIndex>,
    eval_image_count: u64,
}

impl VisionDecontamIndex {
    /// Create a new vision decontamination index.
    ///
    /// Pass `embedding_dim: Some(dim)` when semantic vector screening is enabled.
    pub fn new(config: VisionConfig, embedding_dim: Option<usize>) -> Result<Self> {
        config.validate()?;
        let vector = match (&config.vector, embedding_dim) {
            (Some(_), Some(dim)) => Some(VectorIndex::new(dim)?),
            _ => None,
        };
        Ok(Self {
            config,
            exact_sha256: HashMap::new(),
            phash: PhashIndex::new(),
            vector,
            eval_image_count: 0,
        })
    }

    pub fn config(&self) -> &VisionConfig {
        &self.config
    }

    pub fn exact_count(&self) -> usize {
        self.exact_sha256.len()
    }

    pub fn phash_count(&self) -> usize {
        self.phash.len()
    }

    pub fn vector_count(&self) -> usize {
        self.vector.as_ref().map_or(0, VectorIndex::len)
    }

    /// Insert one benchmark image into all enabled layers for which features are provided.
    pub fn add_eval_image(&mut self, img: &EvalImage) -> Result<()> {
        self.eval_image_count += 1;
        if self.config.check_exact_sha256 {
            let digest = img
                .sha256
                .or_else(|| img.raw_bytes.as_deref().map(sha256_bytes));
            if let Some(d) = digest {
                self.exact_sha256
                    .entry(d)
                    .or_insert_with(|| img.label.clone());
            }
        }

        if self.config.phash.is_some() {
            let hash = match (img.phash64, &img.grayscale) {
                (Some(h), _) => Some(h),
                (None, Some(g)) => Some(compute_dct_phash64(&g.pixels, g.width, g.height)?),
                (None, None) => None,
            };
            if let Some(h) = hash {
                self.phash.insert(h, img.label.clone());
            }
        }

        if self.config.vector.is_some() {
            if let Some(emb) = &img.embedding {
                let vec_idx = match &mut self.vector {
                    Some(v) => v,
                    None => {
                        self.vector = Some(VectorIndex::new(emb.len())?);
                        self.vector.as_mut().expect("just initialized")
                    }
                };
                vec_idx.insert(emb, img.label.clone())?;
            }
        }

        Ok(())
    }

    /// Screen one [`ImageSample`] through all enabled layers.
    pub fn screen(&self, sample: &ImageSample) -> Result<VisionScreenResult> {
        let mut reasons = Vec::new();

        // Layer 1: Exact SHA-256
        if self.config.check_exact_sha256 && !self.exact_sha256.is_empty() {
            let digest = sample
                .sha256
                .or_else(|| sample.raw_bytes.as_deref().map(sha256_bytes));
            if let Some(d) = digest {
                if let Some(label) = self.exact_sha256.get(&d) {
                    reasons.push(VisionMatchReason::ExactSha256 {
                        label: label.clone(),
                    });
                }
            }
        }

        // Layer 2: Perceptual hash (Hamming distance)
        if let Some(phash_cfg) = &self.config.phash {
            if !self.phash.is_empty() {
                let hash = match (sample.phash64, &sample.grayscale) {
                    (Some(h), _) => Some(h),
                    (None, Some(g)) => Some(compute_dct_phash64(&g.pixels, g.width, g.height)?),
                    (None, None) => None,
                };
                if let Some(h) = hash {
                    if let Some(m) = self.phash.query(h, phash_cfg.max_hamming_distance) {
                        reasons.push(VisionMatchReason::Phash {
                            label: m.label,
                            hamming_distance: m.hamming_distance,
                        });
                    }
                }
            }
        }

        // Layer 3: Semantic embedding cosine similarity
        if let (Some(vec_cfg), Some(vec_idx)) = (&self.config.vector, &self.vector) {
            if let Some(emb) = &sample.embedding {
                if let Some(m) = vec_idx.query(emb, vec_cfg.cosine_threshold)? {
                    reasons.push(VisionMatchReason::SemanticVector {
                        label: m.label,
                        cosine_similarity: m.cosine_similarity,
                    });
                }
            }
        }

        Ok(VisionScreenResult {
            contaminated: !reasons.is_empty(),
            reasons,
        })
    }

    /// Screen a batch of image samples in parallel using Rayon.
    pub fn screen_batch(&self, samples: &[ImageSample]) -> Result<Vec<VisionScreenResult>> {
        samples.par_iter().map(|s| self.screen(s)).collect()
    }

    /// Persist all indexed layers atomically to a `.vdecn` file suitable for read-only `mmap` sharing.
    pub fn save_to_path(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut interner = LabelInterner::default();

        let mut exact_sorted: Vec<([u8; 32], u32)> = Vec::with_capacity(self.exact_sha256.len());
        for (&digest, label) in &self.exact_sha256 {
            exact_sorted.push((digest, interner.intern(label)?));
        }
        exact_sorted.sort_unstable_by_key(|(d, _)| *d);

        let mut phash_entries: Vec<(u64, u32)> = Vec::with_capacity(self.phash.len());
        for (hash, label) in self.phash.entries() {
            phash_entries.push((hash, interner.intern(label)?));
        }

        let (embedding_dim, vector_data, vector_label_ids) = match &self.vector {
            Some(v) if !v.is_empty() => {
                let mut lids = Vec::with_capacity(v.len());
                for label in v.labels() {
                    lids.push(interner.intern(label)?);
                }
                (v.dim() as u32, v.data(), lids)
            }
            _ => (0u32, &[][..], Vec::new()),
        };

        write_vdecn_file(
            path.as_ref(),
            VisionWritePayload {
                embedding_dim,
                eval_image_count: self.eval_image_count,
                exact_sorted: &exact_sorted,
                phash_entries: &phash_entries,
                vector_data,
                vector_label_ids: &vector_label_ids,
                labels: interner.into_labels(),
            },
        )
    }
}
