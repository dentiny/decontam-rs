use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use decontam_audio::MmapAudioIndex;
use decontam_core::{
    binary_search_sha256, read_le_u32, sha256_bytes, DecontamError, MappedContainer,
    MmapIndexReader, Result,
};
use decontam_text::TextDecontamIndex;
use decontam_vision::{MmapVisionIndex, VisionMatchReason};
use rayon::prelude::*;

use crate::config::VideoConfig;
use crate::format::{
    VideoFormat, VideoIndexHeader, VideoIndexMetadata, AUDIO_CONTAINER_FILE,
    KEYFRAMES_CONTAINER_FILE, VIDEO_CONTAINER_FILE, VIDEO_HEADER_SIZE,
};
use crate::index::{find_temporal_consensus, VideoMatchReason, VideoSample, VideoScreenResult};

/// Read-only `mmap` reader for `video.vddecn` (exact video SHA-256 + bundle manifest).
#[derive(Debug)]
pub struct VddecnReader {
    container: MappedContainer<VideoFormat>,
    exact_digests: Range<usize>,
    exact_labels: Range<usize>,
}

impl MmapIndexReader for VddecnReader {
    type Header = VideoIndexHeader;
    type Metadata = VideoIndexMetadata;

    fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open(path)
    }

    #[inline]
    fn header(&self) -> &VideoIndexHeader {
        self.container.header()
    }

    #[inline]
    fn metadata(&self) -> &VideoIndexMetadata {
        self.container.metadata()
    }

    #[inline]
    fn sha256_hex(&self) -> &str {
        self.container.sha256_hex()
    }
}

impl VddecnReader {
    /// Open and strictly validate a `video.vddecn` file via read-only `mmap` (fail-closed).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let container = MappedContainer::<VideoFormat>::open(path_ref)?;
        let count = container.header().exact_count as usize;
        let digests_end = VIDEO_HEADER_SIZE + count * 32;
        let labels_end = digests_end + count * 4;
        let exact_digests = VIDEO_HEADER_SIZE..digests_end;
        let exact_labels = digests_end..labels_end;

        let bytes = container.bytes();
        let num_labels = container.metadata().labels.len();
        let sec = &bytes[exact_labels.clone()];
        for i in 0..count {
            let lid = read_le_u32(sec, i) as usize;
            if lid >= num_labels {
                return Err(DecontamError::InvalidIndex {
                    path: path_ref.to_path_buf(),
                    reason: format!(
                        "exact_labels[{i}] label_id {lid} out of bounds (labels.len() = {num_labels})"
                    ),
                });
            }
        }

        Ok(Self {
            container,
            exact_digests,
            exact_labels,
        })
    }

    #[inline]
    pub fn header(&self) -> &VideoIndexHeader {
        self.container.header()
    }

    #[inline]
    pub fn metadata(&self) -> &VideoIndexMetadata {
        self.container.metadata()
    }

    #[inline]
    pub fn sha256_hex(&self) -> &str {
        self.container.sha256_hex()
    }

    /// Zero-copy binary search over sorted 32-byte exact video SHA-256 digests.
    pub fn query_exact_sha256(&self, digest: &[u8; 32]) -> Option<&str> {
        let bytes = self.container.bytes();
        let idx = binary_search_sha256(&bytes[self.exact_digests.clone()], digest)?;
        let lid = read_le_u32(&bytes[self.exact_labels.clone()], idx) as usize;
        Some(self.metadata().labels[lid].as_str())
    }
}

/// Read-only `mmap`-backed 3-layer video decontamination index composing:
/// - `video.vddecn` (`VddecnReader`) for exact video SHA-256
/// - `keyframes.vdecn` (`MmapVisionIndex`) for temporal keyframe consensus
/// - `audio.adecn` (`MmapAudioIndex`) + optional `.decn` (`TextDecontamIndex`) for audio/ASR
#[derive(Debug)]
pub struct MmapVideoIndex {
    config: VideoConfig,
    reader: VddecnReader,
    keyframes: Option<MmapVisionIndex>,
    audio: Option<MmapAudioIndex>,
}

impl MmapVideoIndex {
    /// Open a persisted video index bundle directory (`video.vddecn` + sibling `.vdecn`/`.adecn`).
    pub fn open(
        bundle_dir: impl AsRef<Path>,
        config: VideoConfig,
        transcript_index: Option<Arc<TextDecontamIndex>>,
    ) -> Result<Self> {
        config.validate()?;
        let dir = bundle_dir.as_ref();
        let reader = VddecnReader::open(dir.join(VIDEO_CONTAINER_FILE))?;
        let meta = reader.metadata();

        let keyframes = match (&config.keyframes, meta.has_keyframes_vdecn) {
            (Some(kf_cfg), true) => Some(MmapVisionIndex::open(
                dir.join(KEYFRAMES_CONTAINER_FILE),
                kf_cfg.vision.clone(),
            )?),
            _ => None,
        };

        let audio = match (&config.audio, meta.has_audio_adecn) {
            (Some(ac_cfg), true) => Some(MmapAudioIndex::open(
                dir.join(AUDIO_CONTAINER_FILE),
                ac_cfg.clone(),
                transcript_index,
            )?),
            _ => None,
        };

        Ok(Self {
            config,
            reader,
            keyframes,
            audio,
        })
    }

    #[inline]
    pub fn index_sha256(&self) -> &str {
        self.reader.sha256_hex()
    }

    #[inline]
    pub fn reader(&self) -> &VddecnReader {
        &self.reader
    }

    #[inline]
    pub fn config(&self) -> &VideoConfig {
        &self.config
    }

    #[inline]
    pub fn keyframes_index(&self) -> Option<&MmapVisionIndex> {
        self.keyframes.as_ref()
    }

    #[inline]
    pub fn audio_index(&self) -> Option<&MmapAudioIndex> {
        self.audio.as_ref()
    }

    /// Screen one [`VideoSample`] across all enabled `mmap` layers.
    pub fn screen(&self, sample: &VideoSample) -> Result<VideoScreenResult> {
        let mut reasons = Vec::new();

        if self.config.check_exact_sha256 && self.reader.header().exact_count > 0 {
            let digest = sample
                .sha256
                .or_else(|| sample.raw_bytes.as_deref().map(sha256_bytes));
            if let Some(d) = digest {
                if let Some(label) = self.reader.query_exact_sha256(&d) {
                    reasons.push(VideoMatchReason::ExactSha256 {
                        label: label.to_owned(),
                    });
                }
            }
        }

        if let (Some(kf_cfg), Some(vision_idx)) = (&self.config.keyframes, &self.keyframes) {
            if !sample.keyframes.is_empty() {
                let mut hits_by_label: HashMap<String, Vec<u64>> = HashMap::new();
                for frame in &sample.keyframes {
                    let res = vision_idx.screen(&frame.image)?;
                    if !res.contaminated {
                        continue;
                    }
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
}
