use std::ops::Range;
use std::path::Path;

use rayon::prelude::*;

use crate::config::VisionConfig;
use crate::format::{VisionFormat, VisionIndexHeader, VisionIndexMetadata, VISION_HEADER_SIZE};
use crate::index::{ImageSample, VisionMatchReason, VisionScreenResult};
use crate::phash::{compute_dct_phash64, hamming_distance, PhashMatch, PhashMihBands};
use decontam_core::{
    binary_search_sha256, dot_product_le_f32, l2_normalize, read_le_u32, read_le_u64, sha256_bytes,
    DecontamError, MappedContainer, MmapIndexReader, Result, VectorMatch,
};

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
    container: MappedContainer<VisionFormat>,
    ranges: VisionSectionRanges,
    phash_mih: Option<PhashMihBands>,
}

impl MmapIndexReader for VdecnReader {
    type Header = VisionIndexHeader;
    type Metadata = VisionIndexMetadata;

    fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open(path)
    }

    #[inline]
    fn header(&self) -> &VisionIndexHeader {
        self.container.header()
    }

    #[inline]
    fn metadata(&self) -> &VisionIndexMetadata {
        self.container.metadata()
    }

    #[inline]
    fn sha256_hex(&self) -> &str {
        self.container.sha256_hex()
    }
}

impl VdecnReader {
    /// Open and strictly validate a `.vdecn` file via read-only `mmap` (fail-closed).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let container = MappedContainer::<VisionFormat>::open(path_ref)?;
        let ranges = compute_vision_ranges(container.header());

        // Validate every stored label ID is in bounds (fail-closed against corrupted IDs).
        let bytes = container.bytes();
        let num_labels = container.metadata().labels.len();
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
                        path: path_ref.to_path_buf(),
                        reason: format!(
                            "{sec_name}[{i}] label_id {lid} out of bounds (labels.len() = {num_labels})"
                        ),
                    });
                }
            }
        }

        let phash_mih = PhashMihBands::build(&bytes[ranges.phash_hashes.clone()]);
        Ok(Self {
            container,
            ranges,
            phash_mih,
        })
    }

    #[inline]
    pub fn header(&self) -> &VisionIndexHeader {
        self.container.header()
    }

    #[inline]
    pub fn metadata(&self) -> &VisionIndexMetadata {
        self.container.metadata()
    }

    #[inline]
    pub fn sha256_hex(&self) -> &str {
        self.container.sha256_hex()
    }

    /// Zero-copy binary search in the sorted exact SHA-256 section.
    pub fn query_exact_sha256(&self, digest: &[u8; 32]) -> Option<&str> {
        let bytes = self.container.bytes();
        let idx = binary_search_sha256(&bytes[self.ranges.exact_digests.clone()], digest)?;
        let lid = read_le_u32(&bytes[self.ranges.exact_labels.clone()], idx) as usize;
        Some(self.metadata().labels[lid].as_str())
    }

    /// Zero-copy `POPCNT` Hamming search over the mapped `u64` pHash section.
    ///
    /// Automatically uses 4-band CSR Multi-Index Hashing when `max_hamming_distance <= 3`
    /// and the table has `>= 256` entries, falling back to contiguous `POPCNT` scan otherwise.
    pub fn query_phash(&self, query_hash: u64, max_hamming_distance: u32) -> Option<PhashMatch> {
        let count = self.header().phash_count as usize;
        if count == 0 {
            return None;
        }
        let bytes = self.container.bytes();
        let hashes_sec = &bytes[self.ranges.phash_hashes.clone()];
        let labels_sec = &bytes[self.ranges.phash_labels.clone()];

        let best = if max_hamming_distance <= 3 {
            if let Some(mih) = &self.phash_mih {
                mih.query(hashes_sec, query_hash, max_hamming_distance)
            } else {
                scan_phash_linear(hashes_sec, count, query_hash, max_hamming_distance)
            }
        } else {
            scan_phash_linear(hashes_sec, count, query_hash, max_hamming_distance)
        };

        best.map(|(idx, matched_hash, d)| {
            let lid = read_le_u32(labels_sec, idx) as usize;
            PhashMatch {
                label: self.metadata().labels[lid].clone(),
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
        let dim = self.header().embedding_dim as usize;
        if self.header().vector_count == 0 || dim == 0 {
            return Ok(None);
        }
        let query_unit = l2_normalize(embedding, dim)?;
        let bytes = self.container.bytes();
        let vec_sec = &bytes[self.ranges.vector_data.clone()];
        let labels_sec = &bytes[self.ranges.vector_labels.clone()];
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
                    label: self.metadata().labels[lid].clone(),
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

    #[inline]
    pub fn config(&self) -> &VisionConfig {
        &self.config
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

fn scan_phash_linear(
    hashes_sec: &[u8],
    count: usize,
    query_hash: u64,
    max_hamming_distance: u32,
) -> Option<(usize, u64, u32)> {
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
    best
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
