use std::path::Path;

use serde::{Deserialize, Serialize};

use decontam_core::{DecontamError, IndexFormat, Result, CONTAINER_HEADER_SIZE};

/// 8-byte magic header identifying a `decontam-rs` v1 mmap text index file.
pub const MAGIC_V1: &[u8; 8] = b"DECNRS01";

/// Fixed 64-byte header size (multiple of 8 bytes for clean `u64` section alignment).
pub const HEADER_SIZE: usize = CONTAINER_HEADER_SIZE;

/// Format marker implementing [`IndexFormat`] for `.decn` text containers.
#[derive(Debug)]
pub struct TextFormat;

impl IndexFormat for TextFormat {
    type Header = IndexHeader;
    type Metadata = IndexMetadata;
    const TMP_EXTENSION: &'static str = "decn";

    fn encode_header(header: &Self::Header) -> [u8; CONTAINER_HEADER_SIZE] {
        header.encode()
    }

    fn decode_header(bytes: &[u8], path: &Path) -> Result<Self::Header> {
        IndexHeader::decode(bytes, path)
    }

    fn payload_byte_len(header: &Self::Header) -> Option<u64> {
        header.total_u64_entries()?.checked_mul(8)
    }
}

/// Allowed range of n-gram orders.
pub const MIN_NGRAM_ORDER: usize = 3;
pub const MAX_NGRAM_ORDER: usize = 64;

/// Parsed fixed-size binary header for `.decn` text index files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexHeader {
    pub ngram_order: u32,
    pub wrapped_window_chars: u32,
    pub short_lengths_mask: u64,
    pub ngram_count: u64,
    pub wrapped_count: u64,
    pub short_prefix3_count: u64,
    pub short_full_count: u64,
    pub url_count: u64,
}

/// JSON metadata trailer appended after the sorted `u64` hash sections.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct IndexMetadata {
    pub normalizer_version: String,
    pub repos: Vec<String>,
    pub canaries: Vec<String>,
    pub holdout_patterns: Vec<String>,
    pub eval_item_count: u64,
}

impl IndexHeader {
    pub fn encode(&self) -> [u8; HEADER_SIZE] {
        let mut buf = [0u8; HEADER_SIZE];
        buf[0..8].copy_from_slice(MAGIC_V1);
        buf[8..12].copy_from_slice(&self.ngram_order.to_le_bytes());
        buf[12..16].copy_from_slice(&self.wrapped_window_chars.to_le_bytes());
        buf[16..24].copy_from_slice(&self.short_lengths_mask.to_le_bytes());
        buf[24..32].copy_from_slice(&self.ngram_count.to_le_bytes());
        buf[32..40].copy_from_slice(&self.wrapped_count.to_le_bytes());
        buf[40..48].copy_from_slice(&self.short_prefix3_count.to_le_bytes());
        buf[48..56].copy_from_slice(&self.short_full_count.to_le_bytes());
        buf[56..64].copy_from_slice(&self.url_count.to_le_bytes());
        buf
    }

    pub fn decode(bytes: &[u8], path: &Path) -> Result<Self> {
        if bytes.len() < HEADER_SIZE {
            return Err(DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: format!(
                    "file too small ({} bytes, need >= {HEADER_SIZE})",
                    bytes.len()
                ),
            });
        }
        if &bytes[0..8] != MAGIC_V1 {
            return Err(DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: "invalid magic bytes (expected DECNRS01)".to_owned(),
            });
        }
        let ngram_order = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if !(MIN_NGRAM_ORDER..=MAX_NGRAM_ORDER).contains(&(ngram_order as usize)) {
            return Err(DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: format!(
                    "ngram_order {ngram_order} out of range [{MIN_NGRAM_ORDER}, {MAX_NGRAM_ORDER}]"
                ),
            });
        }
        Ok(Self {
            ngram_order,
            wrapped_window_chars: u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
            short_lengths_mask: u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
            ngram_count: u64::from_le_bytes(bytes[24..32].try_into().unwrap()),
            wrapped_count: u64::from_le_bytes(bytes[32..40].try_into().unwrap()),
            short_prefix3_count: u64::from_le_bytes(bytes[40..48].try_into().unwrap()),
            short_full_count: u64::from_le_bytes(bytes[48..56].try_into().unwrap()),
            url_count: u64::from_le_bytes(bytes[56..64].try_into().unwrap()),
        })
    }

    pub fn total_u64_entries(&self) -> Option<u64> {
        self.ngram_count
            .checked_add(self.wrapped_count)?
            .checked_add(self.short_prefix3_count)?
            .checked_add(self.short_full_count)?
            .checked_add(self.url_count)
    }
}

/// Zero-copy, alignment-safe binary search over a sorted little-endian `u64` byte slice.
#[inline]
pub fn binary_search_le_u64(section: &[u8], target: u64) -> bool {
    let count = section.len() / 8;
    if count == 0 {
        return false;
    }
    let mut lo = 0usize;
    let mut hi = count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let off = mid * 8;
        let val = u64::from_le_bytes([
            section[off],
            section[off + 1],
            section[off + 2],
            section[off + 3],
            section[off + 4],
            section[off + 5],
            section[off + 6],
            section[off + 7],
        ]);
        match val.cmp(&target) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => return true,
        }
    }
    false
}

const PREFIX_BUCKET_COUNT: usize = 1 << 16; // 65,536 buckets keyed by top 16 bits of u64
const MIN_PREFIX_BUCKET_ENTRIES: usize = 1024;

/// 65,536-bucket (256 KiB) in-memory prefix directory built on top of a sorted little-endian
/// `u64` section without modifying the `.decn` file format.
///
/// Keyed by the top 16 bits (`hash >> 48`), each lookup jumps straight to the tiny sub-slice
/// `[offsets[b] .. offsets[b + 1]]` before binary searching, slashing cache misses on large
/// `mmap` tables while remaining 100% exact.
#[derive(Debug, Clone)]
pub struct PrefixBuckets {
    offsets: Vec<u32>,
}

impl PrefixBuckets {
    /// Build a 16-bit prefix directory for a sorted little-endian `u64` section.
    ///
    /// Returns `None` for small sections (`< 1024` entries) where plain binary search
    /// already fits in L1 cache, or if `count > u32::MAX`.
    pub fn build(section: &[u8]) -> Option<Self> {
        let count = section.len() / 8;
        if count < MIN_PREFIX_BUCKET_ENTRIES || count > u32::MAX as usize {
            return None;
        }
        Self::build_unconditional(section)
    }

    /// Build a 16-bit prefix directory regardless of minimum entry threshold (useful for tests/benchmarks).
    pub fn build_unconditional(section: &[u8]) -> Option<Self> {
        let count = section.len() / 8;
        if count > u32::MAX as usize {
            return None;
        }
        let mut offsets = vec![0u32; PREFIX_BUCKET_COUNT + 1];
        for chunk in section.chunks_exact(8) {
            let val = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let b = (val >> 48) as usize;
            offsets[b + 1] += 1;
        }
        let mut acc = 0u32;
        for slot in &mut offsets {
            acc += *slot;
            *slot = acc;
        }
        Some(Self { offsets })
    }

    /// Exact membership check using the 16-bit prefix range followed by `binary_search_le_u64`.
    #[inline]
    pub fn contains(&self, section: &[u8], target: u64) -> bool {
        let b = (target >> 48) as usize;
        let lo = self.offsets[b] as usize;
        let hi = self.offsets[b + 1] as usize;
        if lo == hi {
            return false;
        }
        binary_search_le_u64(&section[lo * 8..hi * 8], target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_encode_decode_roundtrip() {
        let h = IndexHeader {
            ngram_order: 13,
            wrapped_window_chars: 80,
            short_lengths_mask: 0b10110,
            ngram_count: 100,
            wrapped_count: 25,
            short_prefix3_count: 10,
            short_full_count: 12,
            url_count: 4,
        };
        let encoded = h.encode();
        let decoded = IndexHeader::decode(&encoded, Path::new("test.decn")).unwrap();
        assert_eq!(h, decoded);
        assert_eq!(decoded.total_u64_entries(), Some(151));
    }

    #[test]
    fn header_rejects_truncated_and_bad_magic_and_bad_order() {
        let err = IndexHeader::decode(&[0u8; 16], Path::new("short.decn")).unwrap_err();
        assert!(matches!(err, DecontamError::InvalidIndex { .. }));

        let mut bad_magic = [0u8; HEADER_SIZE];
        bad_magic[0..8].copy_from_slice(b"BADMAGIC");
        let err = IndexHeader::decode(&bad_magic, Path::new("bad.decn")).unwrap_err();
        assert!(matches!(err, DecontamError::InvalidIndex { .. }));

        let mut bad_order = IndexHeader {
            ngram_order: 2,
            wrapped_window_chars: 0,
            short_lengths_mask: 0,
            ngram_count: 0,
            wrapped_count: 0,
            short_prefix3_count: 0,
            short_full_count: 0,
            url_count: 0,
        }
        .encode();
        let err = IndexHeader::decode(&bad_order, Path::new("order.decn")).unwrap_err();
        assert!(matches!(err, DecontamError::InvalidIndex { .. }));

        bad_order[8..12].copy_from_slice(&65u32.to_le_bytes());
        let err = IndexHeader::decode(&bad_order, Path::new("order65.decn")).unwrap_err();
        assert!(matches!(err, DecontamError::InvalidIndex { .. }));
    }

    #[test]
    fn header_total_entries_detects_overflow() {
        let h = IndexHeader {
            ngram_order: 13,
            wrapped_window_chars: 0,
            short_lengths_mask: 0,
            ngram_count: u64::MAX,
            wrapped_count: 1,
            short_prefix3_count: 0,
            short_full_count: 0,
            url_count: 0,
        };
        assert_eq!(h.total_u64_entries(), None);
    }

    #[test]
    fn binary_search_handles_empty_single_and_sorted_sections() {
        assert!(!binary_search_le_u64(&[], 42));

        let single = 42u64.to_le_bytes();
        assert!(binary_search_le_u64(&single, 42));
        assert!(!binary_search_le_u64(&single, 41));
        assert!(!binary_search_le_u64(&single, 43));

        let values = [0u64, 3, 17, 42, 1000, u64::MAX];
        let mut bytes = Vec::new();
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for v in values {
            assert!(binary_search_le_u64(&bytes, v));
        }
        assert!(!binary_search_le_u64(&bytes, 1));
        assert!(!binary_search_le_u64(&bytes, 18));
        assert!(!binary_search_le_u64(&bytes, u64::MAX - 1));
    }

    #[test]
    fn prefix_buckets_match_plain_binary_search_on_all_edge_cases() {
        let mut values: Vec<u64> = vec![
            0,
            1,
            (1u64 << 48) - 1,
            1u64 << 48,
            (1u64 << 48) + 7,
            (42u64 << 48) | 0x1234,
            (42u64 << 48) | 0x5678,
            (42u64 << 48) | 0xffff_ffff_ffff,
            u64::MAX - 1,
            u64::MAX,
        ];
        for i in 0..2048u64 {
            values.push(decontam_norm::hash_str_u64(&format!("gram-{i}")));
        }
        values.sort_unstable();
        values.dedup();

        let mut bytes = Vec::with_capacity(values.len() * 8);
        for &v in &values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }

        let buckets = PrefixBuckets::build(&bytes).expect("count >= 1024");
        for &v in &values {
            assert!(buckets.contains(&bytes, v));
            assert_eq!(
                buckets.contains(&bytes, v.wrapping_add(1)),
                binary_search_le_u64(&bytes, v.wrapping_add(1))
            );
        }
        // Empty bucket miss
        assert!(!buckets.contains(&bytes, (123u64 << 48) | 99));
        // Small section returns None from build()
        assert!(PrefixBuckets::build(&bytes[..80]).is_none());
    }
}
