use std::collections::{HashMap, HashSet};

use crate::norm::{hash_str_u64, TextNormalizer, TokenizedText};
use crate::text::config::{NgramConfig, WrappedParagraphConfig};

/// Finalized, sorted, deduplicated hash sections produced from long-text processing.
#[derive(Debug, Default)]
pub(crate) struct LongTextSections {
    pub ngram_hashes: Vec<u64>,
    pub wrapped_hashes: Vec<u64>,
    pub wrapped_window_chars: u32,
}

/// Collects both long-text defenses:
/// 1. Word-level sliding n-gram hashes (`ngram_hashes`)
/// 2. Character-level wrapped-paragraph hashes (`wrapped_hashes`) with document-frequency filtering
#[derive(Debug)]
pub(crate) struct LongTextCollector {
    ngram: NgramConfig,
    wrapped: Option<WrappedParagraphConfig>,
    ngram_hashes: Vec<u64>,
    wrapped_doc_freq: HashMap<u64, usize>,
}

impl LongTextCollector {
    pub(crate) fn new(ngram: NgramConfig, wrapped: Option<WrappedParagraphConfig>) -> Self {
        Self {
            ngram,
            wrapped,
            ngram_hashes: Vec::new(),
            wrapped_doc_freq: HashMap::new(),
        }
    }

    /// Append all word-level `n`-gram hashes from a tokenized document.
    pub(crate) fn add_ngrams(&mut self, tokens: &TokenizedText) -> usize {
        let before = self.ngram_hashes.len();
        self.ngram_hashes
            .extend(tokens.ngram_hashes(self.ngram.order));
        self.ngram_hashes.len() - before
    }

    /// Sample compact alphanumeric character windows to catch PDF/OCR line-break splits
    /// and whitespace-free languages.
    pub(crate) fn add_wrapped_windows<N: TextNormalizer>(&mut self, text: &str, normalizer: &N) {
        let Some(wp_cfg) = &self.wrapped else {
            return;
        };
        let win = wp_cfg.window_chars;
        let stride = wp_cfg.stride_chars;
        let compact = normalizer.compact_alnum(text);
        let chars: Vec<char> = compact.chars().collect();
        if chars.len() < win {
            return;
        }

        let mut seen_in_doc = HashSet::new();
        let mut pos = 0usize;
        while pos + win <= chars.len() {
            let window: String = chars[pos..pos + win].iter().collect();
            let h = hash_str_u64(&window);
            if seen_in_doc.insert(h) {
                *self.wrapped_doc_freq.entry(h).or_insert(0) += 1;
            }
            pos += stride;
        }

        // Always include the trailing window so suffix text is covered even when stride skips it.
        let tail_start = chars.len() - win;
        if tail_start > 0 && !tail_start.is_multiple_of(stride) {
            let window: String = chars[tail_start..].iter().collect();
            let h = hash_str_u64(&window);
            if seen_in_doc.insert(h) {
                *self.wrapped_doc_freq.entry(h).or_insert(0) += 1;
            }
        }
    }

    /// Sort, deduplicate, and drop high-frequency boilerplate wrapped windows.
    pub(crate) fn finalize(mut self) -> LongTextSections {
        self.ngram_hashes.sort_unstable();
        self.ngram_hashes.dedup();

        let (wrapped_window_chars, mut wrapped_hashes) = match &self.wrapped {
            Some(wp_cfg) => {
                let hashes: Vec<u64> = self
                    .wrapped_doc_freq
                    .into_iter()
                    .filter(|&(_, freq)| freq <= wp_cfg.max_doc_freq)
                    .map(|(h, _)| h)
                    .collect();
                (wp_cfg.window_chars as u32, hashes)
            }
            None => (0u32, Vec::new()),
        };
        wrapped_hashes.sort_unstable();

        LongTextSections {
            ngram_hashes: self.ngram_hashes,
            wrapped_hashes,
            wrapped_window_chars,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::norm::{compact_alnum, tokenize, DefaultNormalizer};

    #[test]
    fn collects_and_deduplicates_ngrams() {
        let mut collector = LongTextCollector::new(NgramConfig { order: 5 }, None);
        let t1 = tokenize("The quick brown fox jumps over the lazy dog");
        let t2 = tokenize("THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG!!");
        assert_eq!(collector.add_ngrams(&t1), 5);
        assert_eq!(collector.add_ngrams(&t2), 5);

        let out = collector.finalize();
        assert_eq!(out.ngram_hashes.len(), 5);
        assert_eq!(out.wrapped_window_chars, 0);
        assert!(out.wrapped_hashes.is_empty());
    }

    #[test]
    fn wrapped_windows_filter_high_doc_freq_boilerplate() {
        let wp = WrappedParagraphConfig {
            window_chars: 20,
            stride_chars: 10,
            max_doc_freq: 1,
        };
        let mut collector = LongTextCollector::new(NgramConfig::default(), Some(wp));
        let norm = DefaultNormalizer;

        let boilerplate = "Read the following passage carefully and select the best option";
        let unique = "A spacecraft orbits Mars at altitude 420 kilometers";

        collector.add_wrapped_windows(boilerplate, &norm);
        collector.add_wrapped_windows(boilerplate, &norm);
        collector.add_wrapped_windows(unique, &norm);

        let out = collector.finalize();
        assert_eq!(out.wrapped_window_chars, 20);

        let kept_win: String = compact_alnum(unique).chars().take(20).collect();
        let dropped_win: String = compact_alnum(boilerplate).chars().take(20).collect();
        assert!(out
            .wrapped_hashes
            .binary_search(&hash_str_u64(&kept_win))
            .is_ok());
        assert!(out
            .wrapped_hashes
            .binary_search(&hash_str_u64(&dropped_win))
            .is_err());
    }
}
