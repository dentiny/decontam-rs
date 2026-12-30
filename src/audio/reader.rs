use std::collections::HashMap;
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use memmap2::{Mmap, MmapOptions};
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::audio::config::{AcousticConfig, AudioConfig};
use crate::audio::fingerprint::{compute_acoustic_fingerprints, AcousticMatch};
use crate::audio::format::{
    AudioIndexHeader, AudioIndexMetadata, AUDIO_HEADER_SIZE, CLIP_DESC_SIZE,
};
use crate::audio::index::{AudioMatchReason, AudioSample, AudioScreenResult};
use crate::error::{DecontamError, Result};
use crate::text::{Document, ScreenOptions, TextDecontamIndex};
use crate::vision::format::{binary_search_sha256, dot_product_le_f32, read_le_u32};
use crate::vision::vector::{l2_normalize, VectorMatch};

#[derive(Debug, Clone)]
struct AudioSectionRanges {
    exact_digests: Range<usize>,
    exact_labels: Range<usize>,
    clip_descs: Range<usize>,
    fp_frames: Range<usize>,
    vector_data: Range<usize>,
    vector_labels: Range<usize>,
}

#[derive(Debug, Clone, Copy)]
struct MappedClipMeta {
    fp_offset: usize,
    fp_len: usize,
    label_id: usize,
}

/// Read-only `mmap`-backed reader for an `.adecn` audio decontamination index.
///
/// Keeps exact SHA-256 digests, acoustic `u32` sub-fingerprints, and L2-normalized `f32`
/// vectors zero-copy in OS Page Cache, building only a lightweight 16-bit half-band
/// inverted index on open for fast Shazam-style time-offset voting.
#[derive(Debug)]
pub struct AdecnReader {
    mmap: Mmap,
    header: AudioIndexHeader,
    ranges: AudioSectionRanges,
    clips: Vec<MappedClipMeta>,
    lo16_index: HashMap<u16, Vec<(usize, usize)>>,
    hi16_index: HashMap<u16, Vec<(usize, usize)>>,
    metadata: AudioIndexMetadata,
    sha256_hex: String,
}

impl AdecnReader {
    /// Open and strictly validate an `.adecn` file via read-only `mmap` (fail-closed).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|source| DecontamError::Io {
            path: path.to_path_buf(),
            source,
        })?;

        // SAFETY: `.adecn` files are opened read-only and published via atomic temp-file rename.
        let mmap = unsafe {
            MmapOptions::new()
                .map(&file)
                .map_err(|source| DecontamError::Io {
                    path: path.to_path_buf(),
                    source,
                })?
        };

        let bytes = &mmap[..];
        let header = AudioIndexHeader::decode(bytes, path)?;

        let payload_u64 = header
            .payload_byte_len()
            .ok_or_else(|| DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: "header payload byte length overflows u64".to_owned(),
            })?;
        let payload_len =
            usize::try_from(payload_u64).map_err(|_| DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: "payload byte length exceeds platform usize".to_owned(),
            })?;
        let meta_len_off = AUDIO_HEADER_SIZE.checked_add(payload_len).ok_or_else(|| {
            DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: "metadata offset overflows usize".to_owned(),
            }
        })?;
        let meta_json_start =
            meta_len_off
                .checked_add(4)
                .ok_or_else(|| DecontamError::InvalidIndex {
                    path: path.to_path_buf(),
                    reason: "metadata start overflows usize".to_owned(),
                })?;

        if bytes.len() < meta_json_start {
            return Err(DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: format!(
                    "truncated file: got {} bytes, need at least {meta_json_start}",
                    bytes.len()
                ),
            });
        }

        let meta_len = u32::from_le_bytes(
            bytes[meta_len_off..meta_json_start]
                .try_into()
                .expect("4-byte slice"),
        ) as usize;
        let expected_size =
            meta_json_start
                .checked_add(meta_len)
                .ok_or_else(|| DecontamError::InvalidIndex {
                    path: path.to_path_buf(),
                    reason: "metadata length overflows usize".to_owned(),
                })?;
        if bytes.len() != expected_size {
            return Err(DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: format!(
                    "file size mismatch: got {} bytes, expected {expected_size}",
                    bytes.len()
                ),
            });
        }

        let metadata: AudioIndexMetadata =
            serde_json::from_slice(&bytes[meta_json_start..expected_size]).map_err(|err| {
                DecontamError::InvalidIndex {
                    path: path.to_path_buf(),
                    reason: format!("invalid audio metadata JSON trailer: {err}"),
                }
            })?;

        let ranges = compute_audio_ranges(&header);
        let num_labels = metadata.labels.len();

        // Validate exact & vector label IDs
        for (sec_name, range) in [
            ("exact_labels", &ranges.exact_labels),
            ("vector_labels", &ranges.vector_labels),
        ] {
            let sec = &bytes[range.clone()];
            for i in 0..(sec.len() / 4) {
                let lid = read_le_u32(sec, i) as usize;
                if lid >= num_labels {
                    return Err(DecontamError::InvalidIndex {
                        path: path.to_path_buf(),
                        reason: format!(
                            "{sec_name}[{i}] label_id {lid} out of bounds (labels.len() = {num_labels})"
                        ),
                    });
                }
            }
        }

        // Parse and validate clip descriptors + build 16-bit half-band inverted tables
        let clip_count = header.clip_count as usize;
        let total_frames = header.total_fp_frames as usize;
        let desc_sec = &bytes[ranges.clip_descs.clone()];
        let fp_sec = &bytes[ranges.fp_frames.clone()];

        let mut clips = Vec::with_capacity(clip_count);
        let mut lo16_index: HashMap<u16, Vec<(usize, usize)>> = HashMap::new();
        let mut hi16_index: HashMap<u16, Vec<(usize, usize)>> = HashMap::new();

        for clip_id in 0..clip_count {
            let off = clip_id * CLIP_DESC_SIZE;
            let fp_offset = u64::from_le_bytes(desc_sec[off..off + 8].try_into().unwrap()) as usize;
            let fp_len =
                u32::from_le_bytes(desc_sec[off + 8..off + 12].try_into().unwrap()) as usize;
            let label_id =
                u32::from_le_bytes(desc_sec[off + 12..off + 16].try_into().unwrap()) as usize;

            if label_id >= num_labels {
                return Err(DecontamError::InvalidIndex {
                    path: path.to_path_buf(),
                    reason: format!(
                        "clip[{clip_id}] label_id {label_id} out of bounds (labels.len() = {num_labels})"
                    ),
                });
            }
            if fp_offset
                .checked_add(fp_len)
                .is_none_or(|end| end > total_frames)
            {
                return Err(DecontamError::InvalidIndex {
                    path: path.to_path_buf(),
                    reason: format!(
                        "clip[{clip_id}] frame range {fp_offset}..+{fp_len} exceeds total_fp_frames {total_frames}"
                    ),
                });
            }

            for f in 0..fp_len {
                let fp = read_le_u32(fp_sec, fp_offset + f);
                lo16_index
                    .entry((fp & 0xffff) as u16)
                    .or_default()
                    .push((clip_id, f));
                hi16_index
                    .entry((fp >> 16) as u16)
                    .or_default()
                    .push((clip_id, f));
            }

            clips.push(MappedClipMeta {
                fp_offset,
                fp_len,
                label_id,
            });
        }

        let digest = Sha256::digest(bytes);
        let sha256_hex = hex_encode(&digest);

        Ok(Self {
            mmap,
            header,
            ranges,
            clips,
            lo16_index,
            hi16_index,
            metadata,
            sha256_hex,
        })
    }

    #[inline]
    pub fn header(&self) -> &AudioIndexHeader {
        &self.header
    }

    #[inline]
    pub fn metadata(&self) -> &AudioIndexMetadata {
        &self.metadata
    }

    #[inline]
    pub fn sha256_hex(&self) -> &str {
        &self.sha256_hex
    }

    pub fn query_exact_sha256(&self, digest: &[u8; 32]) -> Option<&str> {
        let idx = binary_search_sha256(&self.mmap[self.ranges.exact_digests.clone()], digest)?;
        let lid = read_le_u32(&self.mmap[self.ranges.exact_labels.clone()], idx) as usize;
        Some(self.metadata.labels[lid].as_str())
    }

    /// Zero-copy acoustic fingerprint alignment verified directly over mapped `u32` frames.
    pub fn query_acoustic(&self, query_fps: &[u32], cfg: &AcousticConfig) -> Option<AcousticMatch> {
        let win = cfg.min_match_frames;
        if self.clips.is_empty() || query_fps.len() < win {
            return None;
        }

        let mut votes: HashMap<(usize, isize), usize> = HashMap::new();
        for (q_idx, &q_fp) in query_fps.iter().enumerate() {
            let lo = (q_fp & 0xffff) as u16;
            let hi = (q_fp >> 16) as u16;
            if let Some(hits) = self.lo16_index.get(&lo) {
                for &(clip_id, e_idx) in hits {
                    *votes
                        .entry((clip_id, q_idx as isize - e_idx as isize))
                        .or_insert(0) += 1;
                }
            }
            if let Some(hits) = self.hi16_index.get(&hi) {
                for &(clip_id, e_idx) in hits {
                    *votes
                        .entry((clip_id, q_idx as isize - e_idx as isize))
                        .or_insert(0) += 1;
                }
            }
        }

        let mut candidates: Vec<((usize, isize), usize)> = votes.into_iter().collect();
        candidates.sort_unstable_by_key(|b| std::cmp::Reverse(b.1));
        candidates.truncate(64);

        let fp_sec = &self.mmap[self.ranges.fp_frames.clone()];
        let mut best: Option<AcousticMatch> = None;

        for ((clip_id, offset), _) in candidates {
            let clip = self.clips[clip_id];
            if let Some(ber) = best_mapped_window_ber(query_fps, fp_sec, clip, offset, win) {
                if ber <= cfg.max_bit_error_rate
                    && best.as_ref().is_none_or(|b| ber < b.bit_error_rate)
                {
                    best = Some(AcousticMatch {
                        label: self.metadata.labels[clip.label_id].clone(),
                        bit_error_rate: ber,
                        matched_frames: win,
                        frame_offset: offset,
                    });
                    if ber == 0.0 {
                        break;
                    }
                }
            }
        }
        best
    }

    pub fn query_vector(&self, embedding: &[f32], threshold: f32) -> Result<Option<VectorMatch>> {
        if !threshold.is_finite() || threshold <= 0.0 || threshold > 1.0 {
            return Err(DecontamError::InvalidConfig(format!(
                "cosine threshold must be in (0.0, 1.0], got {threshold}"
            )));
        }
        let dim = self.header.embedding_dim as usize;
        if self.header.vector_count == 0 || dim == 0 {
            return Ok(None);
        }
        let query_unit = l2_normalize(embedding, dim)?;
        let vec_sec = &self.mmap[self.ranges.vector_data.clone()];
        let labels_sec = &self.mmap[self.ranges.vector_labels.clone()];
        let row_bytes = dim * 4;

        let mut best_idx: Option<usize> = None;
        let mut best_sim = f32::NEG_INFINITY;
        for (i, row) in vec_sec.chunks_exact(row_bytes).enumerate() {
            let sim = dot_product_le_f32(&query_unit, row);
            if sim > best_sim {
                best_sim = sim;
                best_idx = Some(i);
            }
        }

        match best_idx {
            Some(idx) if best_sim >= threshold => {
                let lid = read_le_u32(labels_sec, idx) as usize;
                Ok(Some(VectorMatch {
                    label: self.metadata.labels[lid].clone(),
                    cosine_similarity: best_sim.clamp(-1.0, 1.0),
                }))
            }
            _ => Ok(None),
        }
    }
}

fn best_mapped_window_ber(
    query: &[u32],
    fp_sec: &[u8],
    clip: MappedClipMeta,
    offset: isize,
    win: usize,
) -> Option<f32> {
    let q_start = offset.max(0) as usize;
    let e_start = (-offset).max(0) as usize;
    if q_start >= query.len() || e_start >= clip.fp_len {
        return None;
    }
    let overlap = (query.len() - q_start).min(clip.fp_len - e_start);
    if overlap < win {
        return None;
    }

    let mut window_bits: u32 = 0;
    for i in 0..win {
        let eval_fp = read_le_u32(fp_sec, clip.fp_offset + e_start + i);
        window_bits += (query[q_start + i] ^ eval_fp).count_ones();
    }
    let mut min_bits = window_bits;

    for i in win..overlap {
        let add_fp = read_le_u32(fp_sec, clip.fp_offset + e_start + i);
        let sub_fp = read_le_u32(fp_sec, clip.fp_offset + e_start + i - win);
        window_bits += (query[q_start + i] ^ add_fp).count_ones();
        window_bits -= (query[q_start + i - win] ^ sub_fp).count_ones();
        if window_bits < min_bits {
            min_bits = window_bits;
        }
    }

    Some((min_bits as f32) / ((win * 32) as f32))
}

/// Read-only `mmap`-backed 4-layer audio decontamination index (multi-process Page Cache shared).
#[derive(Debug)]
pub struct MmapAudioIndex {
    reader: AdecnReader,
    config: AudioConfig,
    transcript_index: Option<Arc<TextDecontamIndex>>,
}

impl MmapAudioIndex {
    pub fn open(
        path: impl AsRef<Path>,
        config: AudioConfig,
        transcript_index: Option<Arc<TextDecontamIndex>>,
    ) -> Result<Self> {
        config.validate()?;
        let reader = AdecnReader::open(path)?;
        Ok(Self {
            reader,
            config,
            transcript_index,
        })
    }

    #[inline]
    pub fn index_sha256(&self) -> &str {
        self.reader.sha256_hex()
    }

    #[inline]
    pub fn reader(&self) -> &AdecnReader {
        &self.reader
    }

    pub fn screen(&self, sample: &AudioSample) -> Result<AudioScreenResult> {
        let mut reasons = Vec::new();

        if self.config.check_exact_sha256 && self.reader.header().exact_count > 0 {
            let digest = sample.sha256.or_else(|| {
                sample.raw_bytes.as_deref().map(|b| {
                    let d = Sha256::digest(b);
                    let mut out = [0u8; 32];
                    out.copy_from_slice(&d);
                    out
                })
            });
            if let Some(d) = digest {
                if let Some(label) = self.reader.query_exact_sha256(&d) {
                    reasons.push(AudioMatchReason::ExactSha256 {
                        label: label.to_owned(),
                    });
                }
            }
        }

        if let Some(ac_cfg) = &self.config.acoustic {
            if self.reader.header().clip_count > 0 {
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
                    if let Some(m) = self.reader.query_acoustic(f, ac_cfg) {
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

        if let Some(vec_cfg) = &self.config.vector {
            if self.reader.header().vector_count > 0 {
                if let Some(emb) = &sample.embedding {
                    if let Some(m) = self.reader.query_vector(emb, vec_cfg.cosine_threshold)? {
                        reasons.push(AudioMatchReason::SemanticVector {
                            label: m.label,
                            cosine_similarity: m.cosine_similarity,
                        });
                    }
                }
            }
        }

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

    pub fn screen_batch(&self, samples: &[AudioSample]) -> Result<Vec<AudioScreenResult>> {
        samples.par_iter().map(|s| self.screen(s)).collect()
    }
}

fn compute_audio_ranges(header: &AudioIndexHeader) -> AudioSectionRanges {
    let mut cur = AUDIO_HEADER_SIZE;
    let mut next = |byte_len: usize| {
        let start = cur;
        cur += byte_len;
        start..cur
    };

    let exact_count = header.exact_count as usize;
    let clip_count = header.clip_count as usize;
    let total_frames = header.total_fp_frames as usize;
    let vector_count = header.vector_count as usize;
    let dim = header.embedding_dim as usize;

    let exact_digests = next(exact_count * 32);
    let exact_labels = next(exact_count * 4);
    let clip_descs = next(clip_count * CLIP_DESC_SIZE);
    let fp_frames = next(total_frames * 4);
    let vector_data = next(vector_count * dim * 4);
    let vector_labels = next(vector_count * 4);

    AudioSectionRanges {
        exact_digests,
        exact_labels,
        clip_descs,
        fp_frames,
        vector_data,
        vector_labels,
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}
