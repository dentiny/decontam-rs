use std::path::Path;

use serde::{Deserialize, Serialize};

use decontam_core::{DecontamError, IndexFormat, Result, CONTAINER_HEADER_SIZE};

/// 8-byte magic header identifying a `decontam-rs` v1 mmap audio index file.
pub const AUDIO_MAGIC_V1: &[u8; 8] = b"ADECN001";

/// Fixed 64-byte header size (8-byte aligned).
pub const AUDIO_HEADER_SIZE: usize = CONTAINER_HEADER_SIZE;

/// Format marker implementing [`IndexFormat`] for `.adecn` audio containers.
#[derive(Debug)]
pub struct AudioFormat;

impl IndexFormat for AudioFormat {
    type Header = AudioIndexHeader;
    type Metadata = AudioIndexMetadata;
    const TMP_EXTENSION: &'static str = "adecn";

    fn encode_header(header: &Self::Header) -> [u8; CONTAINER_HEADER_SIZE] {
        header.encode()
    }

    fn decode_header(bytes: &[u8], path: &Path) -> Result<Self::Header> {
        AudioIndexHeader::decode(bytes, path)
    }

    fn payload_byte_len(header: &Self::Header) -> Option<u64> {
        header.payload_byte_len()
    }
}

/// Size in bytes of one serialized acoustic clip descriptor:
/// `fp_offset: u64` (8) + `fp_len: u32` (4) + `label_id: u32` (4) = 16 bytes.
pub const CLIP_DESC_SIZE: usize = 16;

/// Parsed 64-byte binary header for `.adecn` audio index files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioIndexHeader {
    pub embedding_dim: u32,
    pub exact_count: u64,
    pub clip_count: u64,
    pub total_fp_frames: u64,
    pub vector_count: u64,
}

/// JSON metadata trailer storing the deduplicated string-interned label table.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct AudioIndexMetadata {
    pub labels: Vec<String>,
    pub eval_audio_count: u64,
}

impl AudioIndexHeader {
    pub fn encode(&self) -> [u8; AUDIO_HEADER_SIZE] {
        let mut buf = [0u8; AUDIO_HEADER_SIZE];
        buf[0..8].copy_from_slice(AUDIO_MAGIC_V1);
        buf[8..12].copy_from_slice(&self.embedding_dim.to_le_bytes());
        // 12..16 reserved (0)
        buf[16..24].copy_from_slice(&self.exact_count.to_le_bytes());
        buf[24..32].copy_from_slice(&self.clip_count.to_le_bytes());
        buf[32..40].copy_from_slice(&self.total_fp_frames.to_le_bytes());
        buf[40..48].copy_from_slice(&self.vector_count.to_le_bytes());
        // 48..64 reserved (0)
        buf
    }

    pub fn decode(bytes: &[u8], path: &Path) -> Result<Self> {
        if bytes.len() < AUDIO_HEADER_SIZE {
            return Err(DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: format!(
                    "file too small ({} bytes, need >= {AUDIO_HEADER_SIZE})",
                    bytes.len()
                ),
            });
        }
        if &bytes[0..8] != AUDIO_MAGIC_V1 {
            return Err(DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: "invalid magic bytes (expected ADECN001)".to_owned(),
            });
        }
        let embedding_dim = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let exact_count = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let clip_count = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
        let total_fp_frames = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
        let vector_count = u64::from_le_bytes(bytes[40..48].try_into().unwrap());

        if vector_count > 0 && embedding_dim == 0 {
            return Err(DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: "vector_count > 0 requires embedding_dim >= 1".to_owned(),
            });
        }

        Ok(Self {
            embedding_dim,
            exact_count,
            clip_count,
            total_fp_frames,
            vector_count,
        })
    }

    /// Checked total byte length of all binary payload sections between the header and `meta_len`.
    pub fn payload_byte_len(&self) -> Option<u64> {
        // Exact SHA-256: count * (32 bytes digest + 4 bytes u32 label_id)
        let exact_bytes = self.exact_count.checked_mul(36)?;
        // Acoustic clips: clip_count * 16 bytes desc + total_fp_frames * 4 bytes u32
        let clip_desc_bytes = self.clip_count.checked_mul(CLIP_DESC_SIZE as u64)?;
        let fp_bytes = self.total_fp_frames.checked_mul(4)?;
        // Vectors: count * (embedding_dim * 4 bytes f32 + 4 bytes u32 label_id)
        let vec_row_bytes = (self.embedding_dim as u64).checked_mul(4)?.checked_add(4)?;
        let vector_bytes = self.vector_count.checked_mul(vec_row_bytes)?;

        exact_bytes
            .checked_add(clip_desc_bytes)?
            .checked_add(fp_bytes)?
            .checked_add(vector_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_header_roundtrip_and_validation() {
        let h = AudioIndexHeader {
            embedding_dim: 512,
            exact_count: 5,
            clip_count: 3,
            total_fp_frames: 150,
            vector_count: 4,
        };
        let encoded = h.encode();
        let decoded = AudioIndexHeader::decode(&encoded, Path::new("a.adecn")).unwrap();
        assert_eq!(h, decoded);
        assert_eq!(
            decoded.payload_byte_len(),
            Some(5 * 36 + 3 * 16 + 150 * 4 + 4 * (512 * 4 + 4))
        );

        let bad_vec = AudioIndexHeader {
            embedding_dim: 0,
            exact_count: 0,
            clip_count: 0,
            total_fp_frames: 0,
            vector_count: 2,
        }
        .encode();
        assert!(matches!(
            AudioIndexHeader::decode(&bad_vec, Path::new("bad.adecn")),
            Err(DecontamError::InvalidIndex { .. })
        ));
    }
}
