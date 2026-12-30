use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::audio::config::AudioConfig;
use crate::audio::fingerprint::{compute_acoustic_fingerprints, AcousticFingerprintIndex};
use crate::audio::writer::{write_adecn_file, AudioWritePayload, ClipWriteEntry, ExactWriteEntry};
use crate::error::Result;
use crate::text::{Document, MatchReason, ScreenOptions, TextDecontamIndex};
use crate::vision::writer::LabelInterner;
use crate::vision::VectorIndex;

fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Mono PCM waveform buffer used to compute acoustic sub-fingerprints on the fly.
#[derive(Debug, Clone)]
pub struct PcmAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

/// Benchmark audio record inserted into [`AudioDecontamIndex`].
#[derive(Debug, Clone, Default)]
pub struct EvalAudio {
    pub label: String,
    /// Optional raw encoded audio bytes (WAV/MP3/Opus/FLAC) for exact SHA-256 deduplication.
    pub raw_bytes: Option<Vec<u8>>,
    /// Optional precomputed 32-byte SHA-256 digest (used if `raw_bytes` is `None`).
    pub sha256: Option<[u8; 32]>,
    /// Optional precomputed acoustic sub-fingerprints.
    pub fingerprints: Option<Vec<u32>>,
    /// Optional mono PCM samples to compute acoustic sub-fingerprints when `fingerprints` is `None`.
    pub pcm: Option<PcmAudio>,
    /// Optional semantic audio embedding (e.g., CLAP / WavLM / Whisper encoder).
    pub embedding: Option<Vec<f32>>,
}

/// Training audio sample screened against [`AudioDecontamIndex`].
#[derive(Debug, Clone, Default)]
pub struct AudioSample {
    pub raw_bytes: Option<Vec<u8>>,
    pub sha256: Option<[u8; 32]>,
    pub fingerprints: Option<Vec<u32>>,
    pub pcm: Option<PcmAudio>,
    pub embedding: Option<Vec<f32>>,
    /// Optional ASR transcript screened via the attached [`TextDecontamIndex`].
    pub transcript: Option<String>,
}

/// Reason why an [`AudioSample`] was flagged as contaminated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AudioMatchReason {
    ExactSha256 {
        label: String,
    },
    AcousticFingerprint {
        label: String,
        bit_error_rate: f32,
        matched_frames: usize,
        frame_offset: isize,
    },
    SemanticVector {
        label: String,
        cosine_similarity: f32,
    },
    TranscriptMatch {
        reasons: Vec<MatchReason>,
    },
}

/// Output of screening one [`AudioSample`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioScreenResult {
    pub contaminated: bool,
    pub reasons: Vec<AudioMatchReason>,
}

/// Unified 4-layer audio decontamination funnel:
/// 1. Exact audio byte SHA-256 (`O(1)` lookup — verbatim file copies)
/// 2. Acoustic sub-fingerprinting (`AcousticFingerprintIndex` — volume/codec/noise & embedded sub-clips)
/// 3. Semantic audio embeddings (`VectorIndex` — re-encoded/perturbed audio cosine similarity)
/// 4. ASR transcript bridge (`TextDecontamIndex` — catches re-spoken speech with completely different audio!)
#[derive(Debug, Clone)]
pub struct AudioDecontamIndex {
    config: AudioConfig,
    exact_sha256: HashMap<[u8; 32], String>,
    acoustic: AcousticFingerprintIndex,
    vector: Option<VectorIndex>,
    transcript_index: Option<Arc<TextDecontamIndex>>,
    eval_audio_count: u64,
}

impl AudioDecontamIndex {
    /// Create a new audio decontamination index.
    ///
    /// Pass `embedding_dim: Some(dim)` if semantic audio vectors will be indexed,
    /// and `transcript_index: Some(Arc<TextDecontamIndex>)` to bridge ASR transcripts
    /// directly through the `.decn` mmap text decontamination engine.
    pub fn new(
        config: AudioConfig,
        embedding_dim: Option<usize>,
        transcript_index: Option<Arc<TextDecontamIndex>>,
    ) -> Result<Self> {
        config.validate()?;
        let vector = match (&config.vector, embedding_dim) {
            (Some(_), Some(dim)) => Some(VectorIndex::new(dim)?),
            _ => None,
        };
        Ok(Self {
            config,
            exact_sha256: HashMap::new(),
            acoustic: AcousticFingerprintIndex::new(),
            vector,
            transcript_index,
            eval_audio_count: 0,
        })
    }

    pub fn config(&self) -> &AudioConfig {
        &self.config
    }

    pub fn exact_count(&self) -> usize {
        self.exact_sha256.len()
    }

    pub fn acoustic_count(&self) -> usize {
        self.acoustic.len()
    }

    pub fn vector_count(&self) -> usize {
        self.vector.as_ref().map_or(0, VectorIndex::len)
    }

    /// Insert one benchmark audio item into all enabled audio layers.
    pub fn add_eval_audio(&mut self, item: &EvalAudio) -> Result<()> {
        self.eval_audio_count += 1;
        if self.config.check_exact_sha256 {
            let digest = item
                .sha256
                .or_else(|| item.raw_bytes.as_deref().map(sha256_bytes));
            if let Some(d) = digest {
                self.exact_sha256
                    .entry(d)
                    .or_insert_with(|| item.label.clone());
            }
        }

        if self.config.acoustic.is_some() {
            let fps = match (&item.fingerprints, &item.pcm) {
                (Some(f), _) => Some(f.clone()),
                (None, Some(p)) => Some(compute_acoustic_fingerprints(&p.samples, p.sample_rate)?),
                (None, None) => None,
            };
            if let Some(f) = fps {
                self.acoustic.insert(f, item.label.clone());
            }
        }

        if self.config.vector.is_some() {
            if let Some(emb) = &item.embedding {
                let vec_idx = match &mut self.vector {
                    Some(v) => v,
                    None => {
                        self.vector = Some(VectorIndex::new(emb.len())?);
                        self.vector.as_mut().expect("just initialized")
                    }
                };
                vec_idx.insert(emb, item.label.clone())?;
            }
        }

        Ok(())
    }

    /// Screen one [`AudioSample`] across all enabled layers.
    pub fn screen(&self, sample: &AudioSample) -> Result<AudioScreenResult> {
        let mut reasons = Vec::new();

        // Layer 1: Exact SHA-256
        if self.config.check_exact_sha256 && !self.exact_sha256.is_empty() {
            let digest = sample
                .sha256
                .or_else(|| sample.raw_bytes.as_deref().map(sha256_bytes));
            if let Some(d) = digest {
                if let Some(label) = self.exact_sha256.get(&d) {
                    reasons.push(AudioMatchReason::ExactSha256 {
                        label: label.clone(),
                    });
                }
            }
        }

        // Layer 2: Acoustic fingerprint alignment
        if let Some(ac_cfg) = &self.config.acoustic {
            if !self.acoustic.is_empty() {
                let computed;
                let fps: Option<&[u32]> = match (&sample.fingerprints, &sample.pcm) {
                    (Some(f), _) => Some(f.as_slice()),
                    (None, Some(p)) => {
                        computed = compute_acoustic_fingerprints(&p.samples, p.sample_rate)?;
                        Some(computed.as_slice())
                    }
                    (None, None) => None,
                };
                if let Some(f) = fps {
                    if let Some(m) = self.acoustic.query(f, ac_cfg) {
                        reasons.push(AudioMatchReason::AcousticFingerprint {
                            label: m.label,
                            bit_error_rate: m.bit_error_rate,
                            matched_frames: m.matched_frames,
                            frame_offset: m.frame_offset,
                        });
                    }
                }
            }
        }

        // Layer 3: Semantic audio vector cosine similarity
        if let (Some(vec_cfg), Some(vec_idx)) = (&self.config.vector, &self.vector) {
            if let Some(emb) = &sample.embedding {
                if let Some(m) = vec_idx.query(emb, vec_cfg.cosine_threshold)? {
                    reasons.push(AudioMatchReason::SemanticVector {
                        label: m.label,
                        cosine_similarity: m.cosine_similarity,
                    });
                }
            }
        }

        // Layer 4: ASR transcript bridge through TextDecontamIndex
        if self.config.check_transcript {
            if let (Some(text_idx), Some(transcript)) = (&self.transcript_index, &sample.transcript)
            {
                let res = text_idx.screen(
                    &Document {
                        text: transcript.clone(),
                        ..Default::default()
                    },
                    &ScreenOptions::default(),
                );
                if res.contaminated {
                    reasons.push(AudioMatchReason::TranscriptMatch {
                        reasons: res.reasons,
                    });
                }
            }
        }

        Ok(AudioScreenResult {
            contaminated: !reasons.is_empty(),
            reasons,
        })
    }

    /// Screen a batch of audio samples in parallel using Rayon.
    pub fn screen_batch(&self, samples: &[AudioSample]) -> Result<Vec<AudioScreenResult>> {
        samples.par_iter().map(|s| self.screen(s)).collect()
    }

    /// Persist all indexed audio layers atomically to an `.adecn` file for read-only `mmap` sharing.
    pub fn save_to_path(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut interner = LabelInterner::default();

        let mut exact_sorted: Vec<ExactWriteEntry> = Vec::with_capacity(self.exact_sha256.len());
        for (&digest, label) in &self.exact_sha256 {
            exact_sorted.push(ExactWriteEntry {
                digest,
                label_id: interner.intern(label)?,
            });
        }
        exact_sorted.sort_unstable_by_key(|entry| entry.digest);

        let mut clips: Vec<ClipWriteEntry<'_>> = Vec::with_capacity(self.acoustic.len());
        for clip in self.acoustic.clips() {
            clips.push(ClipWriteEntry {
                fingerprints: clip.fingerprints,
                label_id: interner.intern(clip.label)?,
            });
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

        write_adecn_file(
            path.as_ref(),
            AudioWritePayload {
                embedding_dim,
                eval_audio_count: self.eval_audio_count,
                exact_sorted: &exact_sorted,
                clips: &clips,
                vector_data,
                vector_label_ids: &vector_label_ids,
                labels: interner.into_labels(),
            },
        )
    }
}
