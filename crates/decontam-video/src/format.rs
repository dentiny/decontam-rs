use std::path::Path;

use decontam_core::{DecontamError, IndexFormat, Result, CONTAINER_HEADER_SIZE};
use serde::{Deserialize, Serialize};

/// 8-byte magic header identifying a `decontam-rs` v1 mmap video manifest container (`.vddecn`).
pub const VIDEO_MAGIC_V1: &[u8; 8] = b"VDDECN01";

/// Fixed 64-byte header size (8-byte aligned).
pub const VIDEO_HEADER_SIZE: usize = CONTAINER_HEADER_SIZE;

/// Standard filenames inside a persisted video index bundle directory.
pub const VIDEO_CONTAINER_FILE: &str = "video.vddecn";
pub const KEYFRAMES_CONTAINER_FILE: &str = "keyframes.vdecn";
pub const AUDIO_CONTAINER_FILE: &str = "audio.adecn";

/// Format marker implementing [`IndexFormat`] for `.vddecn` video containers.
#[derive(Debug)]
pub struct VideoFormat;

impl IndexFormat for VideoFormat {
    type Header = VideoIndexHeader;
    type Metadata = VideoIndexMetadata;
    const TMP_EXTENSION: &'static str = "vddecn";

    fn encode_header(header: &Self::Header) -> [u8; CONTAINER_HEADER_SIZE] {
        header.encode()
    }

    fn decode_header(bytes: &[u8], path: &Path) -> Result<Self::Header> {
        VideoIndexHeader::decode(bytes, path)
    }

    fn payload_byte_len(header: &Self::Header) -> Option<u64> {
        header.payload_byte_len()
    }
}

/// Parsed 64-byte binary header for `.vddecn` video containers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoIndexHeader {
    /// Number of sorted exact 32-byte video SHA-256 entries.
    pub exact_count: u64,
}

/// JSON metadata trailer storing interned video labels and sibling `.vdecn`/`.adecn` bundle flags.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct VideoIndexMetadata {
    pub labels: Vec<String>,
    pub eval_video_count: u64,
    pub has_keyframes_vdecn: bool,
    pub has_audio_adecn: bool,
}

impl VideoIndexHeader {
    pub fn encode(&self) -> [u8; VIDEO_HEADER_SIZE] {
        let mut buf = [0u8; VIDEO_HEADER_SIZE];
        buf[0..8].copy_from_slice(VIDEO_MAGIC_V1);
        buf[8..16].copy_from_slice(&self.exact_count.to_le_bytes());
        buf
    }

    pub fn decode(bytes: &[u8], path: &Path) -> Result<Self> {
        if bytes.len() < VIDEO_HEADER_SIZE {
            return Err(DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: format!(
                    "file too small ({} bytes, need >= {VIDEO_HEADER_SIZE})",
                    bytes.len()
                ),
            });
        }
        if &bytes[0..8] != VIDEO_MAGIC_V1 {
            return Err(DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: "invalid magic bytes (expected VDDECN01)".to_owned(),
            });
        }
        let exact_count = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        Ok(Self { exact_count })
    }

    /// Exact SHA-256 section: `exact_count * (32 bytes digest + 4 bytes u32 label_id)`.
    pub fn payload_byte_len(&self) -> Option<u64> {
        self.exact_count.checked_mul(36)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_header_roundtrip_and_magic_validation() {
        let h = VideoIndexHeader { exact_count: 12 };
        let enc = h.encode();
        let dec = VideoIndexHeader::decode(&enc, Path::new("video.vddecn")).unwrap();
        assert_eq!(h, dec);
        assert_eq!(dec.payload_byte_len(), Some(12 * 36));

        let mut bad = enc;
        bad[0..8].copy_from_slice(b"BADMAGIC");
        assert!(matches!(
            VideoIndexHeader::decode(&bad, Path::new("bad.vddecn")),
            Err(DecontamError::InvalidIndex { .. })
        ));
    }
}
