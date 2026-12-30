use std::path::Path;

use serde::{Deserialize, Serialize};

pub use decontam_core::{
    binary_search_sha256, dot_product_le_f32, read_le_u32, read_le_u64, DecontamError, IndexFormat,
    Result, CONTAINER_HEADER_SIZE,
};

/// 8-byte magic header identifying a `decontam-rs` v1 mmap vision index file.
pub const VISION_MAGIC_V1: &[u8; 8] = b"VDECN001";

/// Fixed 64-byte header size (8-byte aligned).
pub const VISION_HEADER_SIZE: usize = CONTAINER_HEADER_SIZE;

/// Format marker implementing [`IndexFormat`] for `.vdecn` vision containers.
#[derive(Debug)]
pub struct VisionFormat;

impl IndexFormat for VisionFormat {
    type Header = VisionIndexHeader;
    type Metadata = VisionIndexMetadata;
    const TMP_EXTENSION: &'static str = "vdecn";

    fn encode_header(header: &Self::Header) -> [u8; CONTAINER_HEADER_SIZE] {
        header.encode()
    }

    fn decode_header(bytes: &[u8], path: &Path) -> Result<Self::Header> {
        VisionIndexHeader::decode(bytes, path)
    }

    fn payload_byte_len(header: &Self::Header) -> Option<u64> {
        header.payload_byte_len()
    }
}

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
        buf[16..24].copy_from_slice(&self.exact_count.to_le_bytes());
        buf[24..32].copy_from_slice(&self.phash_count.to_le_bytes());
        buf[32..40].copy_from_slice(&self.vector_count.to_le_bytes());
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
        let exact_bytes = self.exact_count.checked_mul(36)?;
        let phash_bytes = self.phash_count.checked_mul(12)?;
        let vec_row_bytes = (self.embedding_dim as u64).checked_mul(4)?.checked_add(4)?;
        let vector_bytes = self.vector_count.checked_mul(vec_row_bytes)?;

        exact_bytes
            .checked_add(phash_bytes)?
            .checked_add(vector_bytes)
    }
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
}
