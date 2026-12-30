use std::fs::File;
use std::ops::Range;
use std::path::Path;

use memmap2::{Mmap, MmapOptions};
use sha2::{Digest, Sha256};

use crate::error::{DecontamError, Result};
use crate::text::format::{
    binary_search_le_u64, IndexHeader, IndexMetadata, PrefixBuckets, HEADER_SIZE,
};

/// Validated byte ranges of all five sorted `u64` sections inside a `.decn` file.
#[derive(Debug, Clone)]
struct SectionRanges {
    ngram: Range<usize>,
    wrapped: Range<usize>,
    short_prefix3: Range<usize>,
    short_full: Range<usize>,
    url: Range<usize>,
}

/// Read-only `mmap`-backed reader for a compiled `.decn` text index file.
///
/// Multiple worker processes opening the same local `.decn` file share one copy
/// of the physical memory pages through the OS Page Cache.
#[derive(Debug)]
pub struct DecnReader {
    mmap: Mmap,
    header: IndexHeader,
    ranges: SectionRanges,
    ngram_buckets: Option<PrefixBuckets>,
    wrapped_buckets: Option<PrefixBuckets>,
    short_p3_buckets: Option<PrefixBuckets>,
    short_full_buckets: Option<PrefixBuckets>,
    metadata: IndexMetadata,
    sha256_hex: String,
}

impl DecnReader {
    /// Open and strictly validate a `.decn` file with read-only `mmap` (fail-closed).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|source| DecontamError::Io {
            path: path.to_path_buf(),
            source,
        })?;

        // SAFETY: The file is opened read-only and `.decn` files are written atomically
        // via temp-file + rename so readers never observe partial in-place mutations.
        let mmap = unsafe {
            MmapOptions::new()
                .map(&file)
                .map_err(|source| DecontamError::Io {
                    path: path.to_path_buf(),
                    source,
                })?
        };

        let bytes = &mmap[..];
        let header = IndexHeader::decode(bytes, path)?;

        let total_entries =
            header
                .total_u64_entries()
                .ok_or_else(|| DecontamError::InvalidIndex {
                    path: path.to_path_buf(),
                    reason: "header section counts overflow u64".to_owned(),
                })?;
        let u64_bytes =
            total_entries
                .checked_mul(8)
                .ok_or_else(|| DecontamError::InvalidIndex {
                    path: path.to_path_buf(),
                    reason: "header section byte length overflows u64".to_owned(),
                })?;
        let u64_bytes_usize =
            usize::try_from(u64_bytes).map_err(|_| DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: "section byte length exceeds platform usize".to_owned(),
            })?;
        let meta_len_off = HEADER_SIZE.checked_add(u64_bytes_usize).ok_or_else(|| {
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

        let metadata: IndexMetadata =
            serde_json::from_slice(&bytes[meta_json_start..expected_size]).map_err(|err| {
                DecontamError::InvalidIndex {
                    path: path.to_path_buf(),
                    reason: format!("invalid metadata JSON trailer: {err}"),
                }
            })?;

        let ranges = compute_section_ranges(&header);
        let ngram_buckets = PrefixBuckets::build(&bytes[ranges.ngram.clone()]);
        let wrapped_buckets = PrefixBuckets::build(&bytes[ranges.wrapped.clone()]);
        let short_p3_buckets = PrefixBuckets::build(&bytes[ranges.short_prefix3.clone()]);
        let short_full_buckets = PrefixBuckets::build(&bytes[ranges.short_full.clone()]);

        let digest = Sha256::digest(bytes);
        let sha256_hex = hex_encode(&digest);

        Ok(Self {
            mmap,
            header,
            ranges,
            ngram_buckets,
            wrapped_buckets,
            short_p3_buckets,
            short_full_buckets,
            metadata,
            sha256_hex,
        })
    }

    #[inline]
    pub fn header(&self) -> &IndexHeader {
        &self.header
    }

    #[inline]
    pub fn metadata(&self) -> &IndexMetadata {
        &self.metadata
    }

    /// Cached SHA-256 hex digest of the mapped `.decn` file for audit receipts.
    #[inline]
    pub fn sha256_hex(&self) -> &str {
        &self.sha256_hex
    }

    #[inline]
    pub fn contains_ngram(&self, hash: u64) -> bool {
        let sec = &self.mmap[self.ranges.ngram.clone()];
        match &self.ngram_buckets {
            Some(b) => b.contains(sec, hash),
            None => binary_search_le_u64(sec, hash),
        }
    }

    #[inline]
    pub fn contains_wrapped(&self, hash: u64) -> bool {
        let sec = &self.mmap[self.ranges.wrapped.clone()];
        match &self.wrapped_buckets {
            Some(b) => b.contains(sec, hash),
            None => binary_search_le_u64(sec, hash),
        }
    }

    #[inline]
    pub fn contains_short_prefix3(&self, hash: u64) -> bool {
        let sec = &self.mmap[self.ranges.short_prefix3.clone()];
        match &self.short_p3_buckets {
            Some(b) => b.contains(sec, hash),
            None => binary_search_le_u64(sec, hash),
        }
    }

    #[inline]
    pub fn contains_short_full(&self, hash: u64) -> bool {
        let sec = &self.mmap[self.ranges.short_full.clone()];
        match &self.short_full_buckets {
            Some(b) => b.contains(sec, hash),
            None => binary_search_le_u64(sec, hash),
        }
    }

    #[inline]
    pub fn contains_url(&self, hash: u64) -> bool {
        binary_search_le_u64(&self.mmap[self.ranges.url.clone()], hash)
    }

    #[inline]
    pub fn has_ngrams(&self) -> bool {
        !self.ranges.ngram.is_empty()
    }

    #[inline]
    pub fn has_wrapped(&self) -> bool {
        self.header.wrapped_window_chars > 0 && !self.ranges.wrapped.is_empty()
    }

    #[inline]
    pub fn has_short_items(&self) -> bool {
        self.header.short_lengths_mask != 0 && !self.ranges.short_full.is_empty()
    }
}

fn compute_section_ranges(header: &IndexHeader) -> SectionRanges {
    let mut cur = HEADER_SIZE;
    let mut next = |count: u64| {
        let start = cur;
        cur += (count as usize) * 8;
        start..cur
    };
    let ngram = next(header.ngram_count);
    let wrapped = next(header.wrapped_count);
    let short_prefix3 = next(header.short_prefix3_count);
    let short_full = next(header.short_full_count);
    let url = next(header.url_count);
    SectionRanges {
        ngram,
        wrapped,
        short_prefix3,
        short_full,
        url,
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

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;
    use crate::text::builder::TextIndexBuilder;
    use crate::text::config::{BuilderConfig, EvalItem, NgramConfig};

    #[test]
    fn rejects_truncated_and_trailing_garbage_files() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("valid.decn");

        let mut builder = TextIndexBuilder::new(BuilderConfig {
            ngram: NgramConfig { order: 4 },
            wrapped_paragraph: None,
            short_item: None,
        })
        .unwrap();
        builder.add_eval_item(&EvalItem {
            text: "one two three four five".to_owned(),
            ..Default::default()
        });
        builder.write_to_path(&path).unwrap();

        let original = std::fs::read(&path).unwrap();

        // Truncated file -> fail-closed
        let trunc_path = dir.path().join("trunc.decn");
        std::fs::write(&trunc_path, &original[..original.len() - 5]).unwrap();
        assert!(matches!(
            DecnReader::open(&trunc_path),
            Err(DecontamError::InvalidIndex { .. })
        ));

        // Trailing garbage bytes -> fail-closed
        let extra_path = dir.path().join("extra.decn");
        let mut with_extra = original.clone();
        with_extra.extend_from_slice(b"junk");
        std::fs::write(&extra_path, &with_extra).unwrap();
        assert!(matches!(
            DecnReader::open(&extra_path),
            Err(DecontamError::InvalidIndex { .. })
        ));

        // Valid file opens cleanly with 64-char SHA-256 hex digest
        let reader = DecnReader::open(&path).unwrap();
        assert_eq!(reader.sha256_hex().len(), 64);
        assert_eq!(reader.header().ngram_count, 2);
    }
}
