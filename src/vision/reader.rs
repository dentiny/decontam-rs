use std::fs::File;
use std::ops::Range;
use std::path::Path;

use memmap2::{Mmap, MmapOptions};
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::error::{DecontamError, Result};
use crate::vision::config::VisionConfig;
use crate::vision::format::{
    binary_search_sha256, dot_product_le_f32, read_le_u32, read_le_u64, VisionIndexHeader,
    VisionIndexMetadata, VISION_HEADER_SIZE,
};
use crate::vision::index::{sha256_bytes, ImageSample, VisionMatchReason, VisionScreenResult};
use crate::vision::phash::{compute_dct_phash64, hamming_distance, PhashMatch};
use crate::vision::vector::{l2_normalize, VectorMatch};

#[derive(Debug, Clone)]
struct VisionSectionRanges {
    exact_digests: Range<usize>,
    exact_labels: Range<usize>,
    phash_hashes: Range<usize>,
    phash_labels: Range<usize>,
    vector_data: Range<usize>,
    vector_labels: Range<usize>,
}

/// Read-only `mmap`-backed reader for a `.vdecn` vision decontamination index.
///
/// Serves exact SHA-256 binary search, `POPCNT` pHash scanning, and L2-normalized `f32`
/// cosine dot products directly over OS Page Cache without copying embeddings onto the heap.
#[derive(Debug)]
pub struct VdecnReader {
    mmap: Mmap,
    header: VisionIndexHeader,
    ranges: VisionSectionRanges,
    metadata: VisionIndexMetadata,
    sha256_hex: String,
}

impl VdecnReader {
    /// Open and strictly validate a `.vdecn` file via read-only `mmap` (fail-closed).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|source| DecontamError::Io {
            path: path.to_path_buf(),
            source,
        })?;

        // SAFETY: `.vdecn` files are opened read-only and published via atomic temp-file rename.
        let mmap = unsafe {
            MmapOptions::new()
                .map(&file)
                .map_err(|source| DecontamError::Io {
                    path: path.to_path_buf(),
                    source,
                })?
        };

        let bytes = &mmap[..];
        let header = VisionIndexHeader::decode(bytes, path)?;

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
        let meta_len_off = VISION_HEADER_SIZE.checked_add(payload_len).ok_or_else(|| {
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

        let metadata: VisionIndexMetadata =
            serde_json::from_slice(&bytes[meta_json_start..expected_size]).map_err(|err| {
                DecontamError::InvalidIndex {
                    path: path.to_path_buf(),
                    reason: format!("invalid vision metadata JSON trailer: {err}"),
                }
            })?;

        let ranges = compute_vision_ranges(&header);

        // Validate every stored label ID is in bounds (fail-closed against corrupted IDs).
        let num_labels = metadata.labels.len();
        for (sec_name, range) in [
            ("exact_labels", &ranges.exact_labels),
            ("phash_labels", &ranges.phash_labels),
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

        let digest = Sha256::digest(bytes);
        let sha256_hex = hex_encode(&digest);

        Ok(Self {
            mmap,
            header,
            ranges,
            metadata,
            sha256_hex,
        })
    }

    #[inline]
    pub fn header(&self) -> &VisionIndexHeader {
        &self.header
    }

    #[inline]
    pub fn metadata(&self) -> &VisionIndexMetadata {
        &self.metadata
    }

    #[inline]
    pub fn sha256_hex(&self) -> &str {
        &self.sha256_hex
    }

    /// Zero-copy binary search in the sorted exact SHA-256 section.
    pub fn query_exact_sha256(&self, digest: &[u8; 32]) -> Option<&str> {
        let idx = binary_search_sha256(&self.mmap[self.ranges.exact_digests.clone()], digest)?;
        let lid = read_le_u32(&self.mmap[self.ranges.exact_labels.clone()], idx) as usize;
        Some(self.metadata.labels[lid].as_str())
    }

    /// Zero-copy `POPCNT` Hamming scan over the mapped `u64` pHash section.
    pub fn query_phash(&self, query_hash: u64, max_hamming_distance: u32) -> Option<PhashMatch> {
        let count = self.header.phash_count as usize;
        if count == 0 {
            return None;
        }
        let hashes_sec = &self.mmap[self.ranges.phash_hashes.clone()];
        let labels_sec = &self.mmap[self.ranges.phash_labels.clone()];

        let mut best: Option<(usize, u64, u32)> = None;
        for i in 0..count {
            let h = read_le_u64(hashes_sec, i);
            let d = hamming_distance(query_hash, h);
            if d <= max_hamming_distance && best.is_none_or(|(_, _, bd)| d < bd) {
                best = Some((i, h, d));
                if d == 0 {
                    break;
                }
            }
        }
        best.map(|(idx, matched_hash, d)| {
            let lid = read_le_u32(labels_sec, idx) as usize;
            PhashMatch {
                label: self.metadata.labels[lid].clone(),
                matched_hash,
                hamming_distance: d,
            }
        })
    }

    /// Zero-copy L2-normalized cosine similarity scan directly over mapped `f32` rows.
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

/// Read-only `mmap`-backed 3-layer image decontamination index (multi-process Page Cache shared).
#[derive(Debug)]
pub struct MmapVisionIndex {
    reader: VdecnReader,
    config: VisionConfig,
}

impl MmapVisionIndex {
    /// Open a compiled `.vdecn` file with the given [`VisionConfig`] (fail-closed).
    pub fn open(path: impl AsRef<Path>, config: VisionConfig) -> Result<Self> {
        config.validate()?;
        let reader = VdecnReader::open(path)?;
        Ok(Self { reader, config })
    }

    #[inline]
    pub fn index_sha256(&self) -> &str {
        self.reader.sha256_hex()
    }

    #[inline]
    pub fn reader(&self) -> &VdecnReader {
        &self.reader
    }

    /// Screen one [`ImageSample`] through all enabled layers directly against the `mmap` file.
    pub fn screen(&self, sample: &ImageSample) -> Result<VisionScreenResult> {
        let mut reasons = Vec::new();

        if self.config.check_exact_sha256 && self.reader.header().exact_count > 0 {
            let digest = sample
                .sha256
                .or_else(|| sample.raw_bytes.as_deref().map(sha256_bytes));
            if let Some(d) = digest {
                if let Some(label) = self.reader.query_exact_sha256(&d) {
                    reasons.push(VisionMatchReason::ExactSha256 {
                        label: label.to_owned(),
                    });
                }
            }
        }

        if let Some(phash_cfg) = &self.config.phash {
            if self.reader.header().phash_count > 0 {
                let hash = match (sample.phash64, &sample.grayscale) {
                    (Some(h), _) => Some(h),
                    (None, Some(g)) => Some(compute_dct_phash64(&g.pixels, g.width, g.height)?),
                    (None, None) => None,
                };
                if let Some(h) = hash {
                    if let Some(m) = self.reader.query_phash(h, phash_cfg.max_hamming_distance) {
                        reasons.push(VisionMatchReason::Phash {
                            label: m.label,
                            hamming_distance: m.hamming_distance,
                        });
                    }
                }
            }
        }

        if let Some(vec_cfg) = &self.config.vector {
            if self.reader.header().vector_count > 0 {
                if let Some(emb) = &sample.embedding {
                    if let Some(m) = self.reader.query_vector(emb, vec_cfg.cosine_threshold)? {
                        reasons.push(VisionMatchReason::SemanticVector {
                            label: m.label,
                            cosine_similarity: m.cosine_similarity,
                        });
                    }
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
}

fn compute_vision_ranges(header: &VisionIndexHeader) -> VisionSectionRanges {
    let mut cur = VISION_HEADER_SIZE;
    let mut next = |byte_len: usize| {
        let start = cur;
        cur += byte_len;
        start..cur
    };

    let exact_count = header.exact_count as usize;
    let phash_count = header.phash_count as usize;
    let vector_count = header.vector_count as usize;
    let dim = header.embedding_dim as usize;

    let exact_digests = next(exact_count * 32);
    let exact_labels = next(exact_count * 4);
    let phash_hashes = next(phash_count * 8);
    let phash_labels = next(phash_count * 4);
    let vector_data = next(vector_count * dim * 4);
    let vector_labels = next(vector_count * 4);

    VisionSectionRanges {
        exact_digests,
        exact_labels,
        phash_hashes,
        phash_labels,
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
