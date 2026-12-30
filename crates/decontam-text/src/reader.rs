use std::ops::Range;
use std::path::Path;

use decontam_core::{MappedContainer, MmapIndexReader, Result};

use crate::format::{
    binary_search_le_u64, IndexHeader, IndexMetadata, PrefixBuckets, TextFormat, HEADER_SIZE,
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
    container: MappedContainer<TextFormat>,
    ranges: SectionRanges,
    ngram_buckets: Option<PrefixBuckets>,
    wrapped_buckets: Option<PrefixBuckets>,
    short_p3_buckets: Option<PrefixBuckets>,
    short_full_buckets: Option<PrefixBuckets>,
}

impl MmapIndexReader for DecnReader {
    type Header = IndexHeader;
    type Metadata = IndexMetadata;

    fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open(path)
    }

    #[inline]
    fn header(&self) -> &IndexHeader {
        self.container.header()
    }

    #[inline]
    fn metadata(&self) -> &IndexMetadata {
        self.container.metadata()
    }

    #[inline]
    fn sha256_hex(&self) -> &str {
        self.container.sha256_hex()
    }
}

impl DecnReader {
    /// Open and strictly validate a `.decn` file with read-only `mmap` (fail-closed).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let container = MappedContainer::<TextFormat>::open(path)?;
        let ranges = compute_section_ranges(container.header());
        let bytes = container.bytes();

        let ngram_buckets = PrefixBuckets::build(&bytes[ranges.ngram.clone()]);
        let wrapped_buckets = PrefixBuckets::build(&bytes[ranges.wrapped.clone()]);
        let short_p3_buckets = PrefixBuckets::build(&bytes[ranges.short_prefix3.clone()]);
        let short_full_buckets = PrefixBuckets::build(&bytes[ranges.short_full.clone()]);

        Ok(Self {
            container,
            ranges,
            ngram_buckets,
            wrapped_buckets,
            short_p3_buckets,
            short_full_buckets,
        })
    }

    #[inline]
    pub fn header(&self) -> &IndexHeader {
        self.container.header()
    }

    #[inline]
    pub fn metadata(&self) -> &IndexMetadata {
        self.container.metadata()
    }

    /// Cached SHA-256 hex digest of the mapped `.decn` file for audit receipts.
    #[inline]
    pub fn sha256_hex(&self) -> &str {
        self.container.sha256_hex()
    }

    #[inline]
    pub fn contains_ngram(&self, hash: u64) -> bool {
        let sec = &self.container.bytes()[self.ranges.ngram.clone()];
        match &self.ngram_buckets {
            Some(b) => b.contains(sec, hash),
            None => binary_search_le_u64(sec, hash),
        }
    }

    #[inline]
    pub fn contains_wrapped(&self, hash: u64) -> bool {
        let sec = &self.container.bytes()[self.ranges.wrapped.clone()];
        match &self.wrapped_buckets {
            Some(b) => b.contains(sec, hash),
            None => binary_search_le_u64(sec, hash),
        }
    }

    #[inline]
    pub fn contains_short_prefix3(&self, hash: u64) -> bool {
        let sec = &self.container.bytes()[self.ranges.short_prefix3.clone()];
        match &self.short_p3_buckets {
            Some(b) => b.contains(sec, hash),
            None => binary_search_le_u64(sec, hash),
        }
    }

    #[inline]
    pub fn contains_short_full(&self, hash: u64) -> bool {
        let sec = &self.container.bytes()[self.ranges.short_full.clone()];
        match &self.short_full_buckets {
            Some(b) => b.contains(sec, hash),
            None => binary_search_le_u64(sec, hash),
        }
    }

    #[inline]
    pub fn contains_url(&self, hash: u64) -> bool {
        binary_search_le_u64(&self.container.bytes()[self.ranges.url.clone()], hash)
    }

    #[inline]
    pub fn has_ngrams(&self) -> bool {
        !self.ranges.ngram.is_empty()
    }

    #[inline]
    pub fn has_wrapped(&self) -> bool {
        self.header().wrapped_window_chars > 0 && !self.ranges.wrapped.is_empty()
    }

    #[inline]
    pub fn has_short_items(&self) -> bool {
        self.header().short_lengths_mask != 0 && !self.ranges.short_full.is_empty()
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

#[cfg(test)]
mod tests {
    use decontam_core::DecontamError;
    use tempfile::tempdir;

    use super::*;
    use crate::builder::TextIndexBuilder;
    use crate::config::{BuilderConfig, EvalItem, NgramConfig};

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

        let trunc_path = dir.path().join("trunc.decn");
        std::fs::write(&trunc_path, &original[..original.len() - 5]).unwrap();
        assert!(matches!(
            DecnReader::open(&trunc_path),
            Err(DecontamError::InvalidIndex { .. })
        ));

        let extra_path = dir.path().join("extra.decn");
        let mut with_extra = original;
        with_extra.extend_from_slice(b"junk");
        std::fs::write(&extra_path, &with_extra).unwrap();
        assert!(matches!(
            DecnReader::open(&extra_path),
            Err(DecontamError::InvalidIndex { .. })
        ));

        let reader = DecnReader::open(&path).unwrap();
        assert_eq!(reader.sha256_hex().len(), 64);
        assert_eq!(reader.header().ngram_count, 2);
    }
}
