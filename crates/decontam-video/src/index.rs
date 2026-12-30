use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use decontam_audio::{AudioDecontamIndex, AudioMatchReason, AudioSample, EvalAudio};
use decontam_core::{
    intern_and_sort_sha256, sha256_bytes, DecontamError, DecontamScreener, LabelInterner, Result,
    ScreeningOutcome,
};
use decontam_text::TextDecontamIndex;
use decontam_vision::{EvalImage, ImageSample, VisionDecontamIndex, VisionMatchReason};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::config::VideoConfig;
use crate::format::{
    VideoIndexMetadata, AUDIO_CONTAINER_FILE, KEYFRAMES_CONTAINER_FILE, VIDEO_CONTAINER_FILE,
};
use crate::writer::write_vddecn_file;

/// One sampled keyframe inside a [`VideoSample`] with its playback timestamp in milliseconds.
#[derive(Debug, Clone, Default)]
pub struct VideoFrame {
    pub timestamp_ms: u64,
    pub image: ImageSample,
}

/// Benchmark video record inserted into [`VideoDecontamIndex`].
#[derive(Debug, Clone, Default)]
pub struct EvalVideo {
    pub label: String,
    /// Optional raw encoded video bytes (MP4/MKV/WebM) for exact SHA-256 matching.
    pub raw_bytes: Option<Vec<u8>>,
    /// Optional precomputed 32-byte SHA-256 digest (used if `raw_bytes` is `None`).
    pub sha256: Option<[u8; 32]>,
    /// Sampled benchmark keyframes (their `label` is automatically overridden with `EvalVideo::label` if empty).
    pub keyframes: Vec<EvalImage>,
    /// Optional benchmark audio track features.
    pub audio: Option<EvalAudio>,
}

/// Training video sample screened against [`VideoDecontamIndex`].
#[derive(Debug, Clone, Default)]
pub struct VideoSample {
    pub raw_bytes: Option<Vec<u8>>,
    pub sha256: Option<[u8; 32]>,
    pub keyframes: Vec<VideoFrame>,
    pub audio: Option<AudioSample>,
}

/// Reason why a [`VideoSample`] was flagged as contaminated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VideoMatchReason {
    ExactSha256 {
        label: String,
    },
    TemporalKeyframeMatch {
        label: String,
        matched_frames: usize,
        window_start_ms: u64,
        window_end_ms: u64,
    },
    AudioTrackMatch {
        reasons: Vec<AudioMatchReason>,
    },
}

/// Output of screening one [`VideoSample`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoScreenResult {
    pub contaminated: bool,
    pub reasons: Vec<VideoMatchReason>,
}

impl ScreeningOutcome for VideoScreenResult {
    #[inline]
    fn is_contaminated(&self) -> bool {
        self.contaminated
    }
}

/// Dense temporal window satisfying keyframe consensus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TemporalConsensus {
    pub matched_frames: usize,
    pub window_start_ms: u64,
    pub window_end_ms: u64,
}

/// Unified 3-layer video decontamination engine composing `decontam-vision` and `decontam-audio`:
/// 1. Exact encoded video byte SHA-256 (`O(1)`)
/// 2. Temporal sliding-window keyframe consensus over `VisionDecontamIndex` (suppresses stray 1-frame hits)
/// 3. Audio track & optional `.decn` ASR transcript screening over `AudioDecontamIndex`
#[derive(Debug, Clone)]
pub struct VideoDecontamIndex {
    config: VideoConfig,
    exact_sha256: HashMap<[u8; 32], String>,
    vision: Option<VisionDecontamIndex>,
    audio: Option<AudioDecontamIndex>,
    eval_video_count: u64,
}

impl VideoDecontamIndex {
    /// Create a new video decontamination index.
    ///
    /// Pass optional embedding dimensions for vision keyframes and/or audio tracks,
    /// plus an optional `Arc<TextDecontamIndex>` for Layer-4 ASR transcript screening.
    pub fn new(
        config: VideoConfig,
        vision_embedding_dim: Option<usize>,
        audio_embedding_dim: Option<usize>,
        transcript_index: Option<Arc<TextDecontamIndex>>,
    ) -> Result<Self> {
        config.validate()?;
        let vision = match &config.keyframes {
            Some(kf) => Some(VisionDecontamIndex::new(
                kf.vision.clone(),
                vision_embedding_dim,
            )?),
            None => None,
        };
        let audio = match &config.audio {
            Some(ac) => Some(AudioDecontamIndex::new(
                ac.clone(),
                audio_embedding_dim,
                transcript_index,
            )?),
            None => None,
        };
        Ok(Self {
            config,
            exact_sha256: HashMap::new(),
            vision,
            audio,
            eval_video_count: 0,
        })
    }

    pub fn config(&self) -> &VideoConfig {
        &self.config
    }

    pub fn eval_video_count(&self) -> u64 {
        self.eval_video_count
    }

    /// Insert one benchmark video into all enabled layers.
    pub fn add_eval_video(&mut self, video: &EvalVideo) -> Result<()> {
        self.eval_video_count += 1;

        if self.config.check_exact_sha256 {
            let digest = video
                .sha256
                .or_else(|| video.raw_bytes.as_deref().map(sha256_bytes));
            if let Some(d) = digest {
                self.exact_sha256
                    .entry(d)
                    .or_insert_with(|| video.label.clone());
            }
        }

        if let Some(vision_idx) = &mut self.vision {
            for frame in &video.keyframes {
                let mut owned = frame.clone();
                if owned.label.is_empty() {
                    owned.label = video.label.clone();
                }
                vision_idx.add_eval_image(&owned)?;
            }
        }

        if let (Some(audio_idx), Some(eval_audio)) = (&mut self.audio, &video.audio) {
            let mut owned = eval_audio.clone();
            if owned.label.is_empty() {
                owned.label = video.label.clone();
            }
            audio_idx.add_eval_audio(&owned)?;
        }

        Ok(())
    }

    /// Screen one [`VideoSample`] across exact SHA-256, temporal keyframe consensus, and audio/ASR.
    pub fn screen(&self, sample: &VideoSample) -> Result<VideoScreenResult> {
        let mut reasons = Vec::new();

        // Layer 1: Exact video SHA-256
        if self.config.check_exact_sha256 && !self.exact_sha256.is_empty() {
            let digest = sample
                .sha256
                .or_else(|| sample.raw_bytes.as_deref().map(sha256_bytes));
            if let Some(d) = digest {
                if let Some(label) = self.exact_sha256.get(&d) {
                    reasons.push(VideoMatchReason::ExactSha256 {
                        label: label.clone(),
                    });
                }
            }
        }

        // Layer 2: Temporal sliding-window keyframe consensus
        if let (Some(kf_cfg), Some(vision_idx)) = (&self.config.keyframes, &self.vision) {
            if !sample.keyframes.is_empty() {
                let mut hits_by_label: HashMap<String, Vec<u64>> = HashMap::new();
                for frame in &sample.keyframes {
                    let res = vision_idx.screen(&frame.image)?;
                    if !res.contaminated {
                        continue;
                    }
                    // Deduplicate labels within a single frame so one frame counts at most once per label.
                    let mut frame_labels = HashSet::new();
                    for reason in res.reasons {
                        let lbl = match reason {
                            VisionMatchReason::ExactSha256 { label }
                            | VisionMatchReason::Phash { label, .. }
                            | VisionMatchReason::SemanticVector { label, .. } => label,
                        };
                        if frame_labels.insert(lbl.clone()) {
                            hits_by_label
                                .entry(lbl)
                                .or_default()
                                .push(frame.timestamp_ms);
                        }
                    }
                }

                // Deterministic label ordering for reproducible output.
                let mut labels: Vec<String> = hits_by_label.keys().cloned().collect();
                labels.sort();
                for label in labels {
                    let timestamps = hits_by_label.get_mut(&label).expect("label exists");
                    if let Some(consensus) = find_temporal_consensus(
                        timestamps,
                        kf_cfg.min_matching_frames,
                        kf_cfg.window_ms,
                    ) {
                        reasons.push(VideoMatchReason::TemporalKeyframeMatch {
                            label,
                            matched_frames: consensus.matched_frames,
                            window_start_ms: consensus.window_start_ms,
                            window_end_ms: consensus.window_end_ms,
                        });
                    }
                }
            }
        }

        // Layer 3: Audio track & ASR transcript bridge
        if let (Some(audio_idx), Some(audio_sample)) = (&self.audio, &sample.audio) {
            let res = audio_idx.screen(audio_sample)?;
            if res.contaminated {
                reasons.push(VideoMatchReason::AudioTrackMatch {
                    reasons: res.reasons,
                });
            }
        }

        Ok(VideoScreenResult {
            contaminated: !reasons.is_empty(),
            reasons,
        })
    }

    /// Screen a batch of videos in parallel using Rayon.
    pub fn screen_batch(&self, samples: &[VideoSample]) -> Result<Vec<VideoScreenResult>> {
        samples.par_iter().map(|s| self.screen(s)).collect()
    }

    /// Persist this video index atomically as a self-contained bundle directory:
    /// - `video.vddecn` (exact video SHA-256 + bundle manifest)
    /// - `keyframes.vdecn` (when keyframe features are present)
    /// - `audio.adecn` (when audio track features are present)
    pub fn save_to_dir(&self, dir: impl AsRef<Path>) -> Result<()> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir).map_err(|source| DecontamError::Io {
            path: dir.to_path_buf(),
            source,
        })?;

        let has_keyframes_vdecn = match &self.vision {
            Some(v) if v.exact_count() > 0 || v.phash_count() > 0 || v.vector_count() > 0 => {
                v.save_to_path(dir.join(KEYFRAMES_CONTAINER_FILE))?;
                true
            }
            _ => false,
        };

        let has_audio_adecn = match &self.audio {
            Some(a) if a.exact_count() > 0 || a.acoustic_count() > 0 || a.vector_count() > 0 => {
                a.save_to_path(dir.join(AUDIO_CONTAINER_FILE))?;
                true
            }
            _ => false,
        };

        let mut interner = LabelInterner::default();
        let exact_sorted = intern_and_sort_sha256(&self.exact_sha256, &mut interner)?;

        let metadata = VideoIndexMetadata {
            labels: interner.into_labels(),
            eval_video_count: self.eval_video_count,
            has_keyframes_vdecn,
            has_audio_adecn,
        };

        write_vddecn_file(&dir.join(VIDEO_CONTAINER_FILE), &exact_sorted, &metadata)
    }
}

impl DecontamScreener for VideoDecontamIndex {
    type Sample = VideoSample;
    type Outcome = VideoScreenResult;

    fn screen_sample(&self, sample: &VideoSample) -> Result<VideoScreenResult> {
        self.screen(sample)
    }
}

/// Two-pointer sliding window over sorted frame timestamps returning the densest window
/// meeting `min_frames` within `window_ms` (or spanning the entire video if `window_ms` is `None`).
pub fn find_temporal_consensus(
    timestamps: &mut [u64],
    min_frames: usize,
    window_ms: Option<u64>,
) -> Option<TemporalConsensus> {
    if timestamps.len() < min_frames {
        return None;
    }
    timestamps.sort_unstable();

    let Some(max_span) = window_ms else {
        return Some(TemporalConsensus {
            matched_frames: timestamps.len(),
            window_start_ms: timestamps[0],
            window_end_ms: *timestamps.last().expect("non-empty"),
        });
    };

    let mut left = 0usize;
    let mut best: Option<TemporalConsensus> = None;

    for right in 0..timestamps.len() {
        while timestamps[right].saturating_sub(timestamps[left]) > max_span {
            left += 1;
        }
        let count = right - left + 1;
        if count >= min_frames && best.is_none_or(|b| count > b.matched_frames) {
            best = Some(TemporalConsensus {
                matched_frames: count,
                window_start_ms: timestamps[left],
                window_end_ms: timestamps[right],
            });
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sliding_window_consensus_enforces_count_and_time_span() {
        // 3 frames within 8s <= 10s -> match!
        let mut ts = vec![12_000, 2_000, 10_000, 50_000];
        let c = find_temporal_consensus(&mut ts, 3, Some(10_000)).unwrap();
        assert_eq!(c.matched_frames, 3);
        assert_eq!(c.window_start_ms, 2_000);
        assert_eq!(c.window_end_ms, 12_000);

        // 3 frames spread 25s apart -> fails 10s window, succeeds with window=None
        let mut spread = vec![0, 25_000, 50_000];
        assert!(find_temporal_consensus(&mut spread, 3, Some(10_000)).is_none());
        let unbounded = find_temporal_consensus(&mut spread, 3, None).unwrap();
        assert_eq!(unbounded.matched_frames, 3);
    }
}
