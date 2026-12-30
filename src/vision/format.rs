use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{DecontamError, Result};

/// 8-byte magic header identifying a `decontam-rs` v1 mmap vision index file.
pub const VISION_MAGIC_V1: &[u8; 8] = b"VDECN001";

/// Fixed 64-byte header size (8-byte aligned).
pub const VISION_HEADER_SIZE: usize = 64;

/// Parsed 64-byte binary header for `.vdecn` vision index files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionIndexHeader {
    pub embedding_dim: u32,
    pub exact_count: u64,
    pub phash_count: u64,
    pub vector_count: u64,
}

/// JSON metadata trailer storing the deduplicated string-interned label table.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct VisionIndexMetadata {
    pub labels: Vec<String>,
    pub eval_image_count: u64,
}

impl VisionIndexHeader {
    pub fn encode(&self) -> [u8; VISION_HEADER_SIZE] {
        let mut buf = [0u8; VISION_HEADER_SIZE];
        buf[0..8].copy_from_slice(VISION_MAGIC_V1);
        buf[8..12].copy_from_slice(&self.embedding_dim.to_le_bytes());
        // 12..16 reserved (0)
        buf[16..24].copy_from_slice(&self.exact_count.to_le_bytes());
        buf[24..32].copy_from_slice(&self.phash_count.to_le_bytes());
        buf[32..40].copy_from_slice(&self.vector_count.to_le_bytes());
        // 40..64 reserved (0)
        buf
    }

    pub fn decode(bytes: &[u8], path: &Path) -> Result<Self> {
        if bytes.len() < VISION_HEADER_SIZE {
            return Err(DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: format!(
                    "file too small ({} bytes, need >= {VISION_HEADER_SIZE})",
                    bytes.len()
                ),
            });
        }
        if &bytes[0..8] != VISION_MAGIC_V1 {
            return Err(DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: "invalid magic bytes (expected VDECN001)".to_owned(),
            });
        }
        let embedding_dim = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let exact_count = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let phash_count = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
        let vector_count = u64::from_le_bytes(bytes[32..40].try_into().unwrap());

        if vector_count > 0 && embedding_dim == 0 {
            return Err(DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: "vector_count > 0 requires embedding_dim >= 1".to_owned(),
            });
        }

        Ok(Self {
            embedding_dim,
            exact_count,
            phash_count,
            vector_count,
        })
    }

    /// Checked total byte length of all binary payload sections between the header and `meta_len`.
    pub fn payload_byte_len(&self) -> Option<u64> {
        // Exact SHA-256: count * (32 bytes digest + 4 bytes u32 label_id)
        let exact_bytes = self.exact_count.checked_mul(36)?;
        // pHash-64: count * (8 bytes u64 + 4 bytes u32 label_id)
        let phash_bytes = self.phash_count.checked_mul(12)?;
        // Vectors: count * (embedding_dim * 4 bytes f32 + 4 bytes u32 label_id)
        let vec_row_bytes = (self.embedding_dim as u64).checked_mul(4)?.checked_add(4)?;
        let vector_bytes = self.vector_count.checked_mul(vec_row_bytes)?;

        exact_bytes
            .checked_add(phash_bytes)?
            .checked_add(vector_bytes)
    }
}

/// Zero-copy binary search over a sorted slice of contiguous 32-byte SHA-256 digests,
/// returning the matched entry index.
#[inline]
pub fn binary_search_sha256(section: &[u8], target: &[u8; 32]) -> Option<usize> {
    let count = section.len() / 32;
    if count == 0 {
        return None;
    }
    let mut lo = 0usize;
    let mut hi = count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let off = mid * 32;
        let entry = &section[off..off + 32];
        match entry.cmp(&target[..]) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => return Some(mid),
        }
    }
    None
}

/// Alignment-safe, zero-copy dot product between a query unit vector `&[f32]`
/// and a little-endian `f32` row mapped directly inside a `.vdecn` `mmap` slice.
#[inline]
pub fn dot_product_le_f32(query: &[f32], row_le_bytes: &[u8]) -> f32 {
    query
        .iter()
        .zip(row_le_bytes.chunks_exact(4))
        .map(|(&q, b)| q * f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .sum()
}

/// Alignment-safe read of the `idx`-th little-endian `u32` label ID from a byte slice.
#[inline]
pub fn read_le_u32(section: &[u8], idx: usize) -> u32 {
    let off = idx * 4;
    u32::from_le_bytes([
        section[off],
        section[off + 1],
        section[off + 2],
        section[off + 3],
    ])
}

/// Alignment-safe read of the `idx`-th little-endian `u64` from a byte slice.
#[inline]
pub fn read_le_u64(section: &[u8], idx: usize) -> u64 {
    let off = idx * 8;
    u64::from_le_bytes([
        section[off],
        section[off + 1],
        section[off + 2],
        section[off + 3],
        section[off + 4],
        section[off + 5],
        section[off + 6],
        section[off + 7],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_roundtrip_and_validation() {
        let h = VisionIndexHeader {
            embedding_dim: 1152,
            exact_count: 10,
            phash_count: 20,
            vector_count: 5,
        };
        let encoded = h.encode();
        let decoded = VisionIndexHeader::decode(&encoded, Path::new("v.vdecn")).unwrap();
        assert_eq!(h, decoded);
        assert_eq!(
            decoded.payload_byte_len(),
            Some(10 * 36 + 20 * 12 + 5 * (1152 * 4 + 4))
        );

        let bad_vec = VisionIndexHeader {
            embedding_dim: 0,
            exact_count: 0,
            phash_count: 0,
            vector_count: 1,
        }
        .encode();
        assert!(matches!(
            VisionIndexHeader::decode(&bad_vec, Path::new("bad.vdecn")),
            Err(DecontamError::InvalidIndex { .. })
        ));
    }

    #[test]
    fn binary_search_sha256_and_le_f32_dot_product() {
        let mut a = [0u8; 32];
        a[0] = 0x10;
        let mut b = [0u8; 32];
        b[0] = 0x50;
        let mut c = [0u8; 32];
        c[0] = 0xf0;
        let mut buf = Vec::new();
        buf.extend_from_slice(&a);
        buf.extend_from_slice(&b);
        buf.extend_from_slice(&c);

        assert_eq!(binary_search_sha256(&buf, &a), Some(0));
        assert_eq!(binary_search_sha256(&buf, &b), Some(1));
        assert_eq!(binary_search_sha256(&buf, &c), Some(2));
        assert_eq!(binary_search_sha256(&buf, &[0x20u8; 32]), None);

        let row = [0.6f32, 0.8f32];
        let mut row_bytes = Vec::new();
        for v in row {
            row_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let sim = dot_product_le_f32(&[0.6, 0.8], &row_bytes);
        assert!((sim - 1.0).abs() < 1e-6);
    }
}
