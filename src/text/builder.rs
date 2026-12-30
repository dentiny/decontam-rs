use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::error::{DecontamError, Result};
use crate::norm::{
    hash_str_u64, normalize_repo, normalize_url, DefaultNormalizer, TextNormalizer, TokenizedText,
};
use crate::text::format::{IndexHeader, IndexMetadata, MAX_NGRAM_ORDER, MIN_NGRAM_ORDER};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Configuration for word-level sliding n-gram indexing (primary defense).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NgramConfig {
    /// Number of consecutive tokens per sliding window (default: 13).
    pub order: usize,
}

impl Default for NgramConfig {
    fn default() -> Self {
        Self { order: 13 }
    }
}

impl NgramConfig {
    pub fn validate(&self) -> Result<()> {
        if !(MIN_NGRAM_ORDER..=MAX_NGRAM_ORDER).contains(&self.order) {
            return Err(DecontamError::InvalidConfig(format!(
                "ngram.order must be in [{MIN_NGRAM_ORDER}, {MAX_NGRAM_ORDER}], got {}",
                self.order
            )));
        }
        Ok(())
    }
}

/// Configuration for character-level wrapped-paragraph indexing (resilient to PDF/OCR line breaks
/// and whitespace-free languages).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WrappedParagraphConfig {
    /// Compact alphanumeric character window length (default: 80).
    pub window_chars: usize,
    /// Sampling stride in characters when indexing eval items (default: 20).
    pub stride_chars: usize,
    /// Maximum document frequency allowed before dropping a window as boilerplate (default: 5).
    pub max_doc_freq: usize,
}

impl Default for WrappedParagraphConfig {
    fn default() -> Self {
        Self {
            window_chars: 80,
            stride_chars: 20,
            max_doc_freq: 5,
        }
    }
}

impl WrappedParagraphConfig {
    pub fn validate(&self) -> Result<()> {
        if self.window_chars == 0 {
            return Err(DecontamError::InvalidConfig(
                "wrapped_paragraph.window_chars must be >= 1 (set wrapped_paragraph = None to disable)".to_owned(),
            ));
        }
        if self.stride_chars == 0 {
            return Err(DecontamError::InvalidConfig(
                "wrapped_paragraph.stride_chars must be >= 1".to_owned(),
            ));
        }
        if self.max_doc_freq == 0 {
            return Err(DecontamError::InvalidConfig(
                "wrapped_paragraph.max_doc_freq must be >= 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Configuration for short-item fallback indexing (eval items with fewer than `ngram.order` tokens).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ShortItemConfig {
    /// Minimum normalized character length required to index a short item (default: 15).
    pub min_chars: usize,
    /// Maximum document frequency allowed before dropping a short item as generic phrasing (default: 3).
    pub max_doc_freq: usize,
}

impl Default for ShortItemConfig {
    fn default() -> Self {
        Self {
            min_chars: 15,
            max_doc_freq: 3,
        }
    }
}

impl ShortItemConfig {
    pub fn validate(&self) -> Result<()> {
        if self.max_doc_freq == 0 {
            return Err(DecontamError::InvalidConfig(
                "short_item.max_doc_freq must be >= 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Top-level configuration for compiling a `.decn` text decontamination index.
///
/// Each optional defense uses `Option<...>` rather than magic zeros or boolean flags:
/// pass `None` to disable it cleanly.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BuilderConfig {
    /// Primary word-level sliding n-gram index.
    pub ngram: NgramConfig,
    /// Optional character-level wrapped-paragraph index (`None` disables it).
    pub wrapped_paragraph: Option<WrappedParagraphConfig>,
    /// Optional short-item fallback index (`None` disables it).
    pub short_item: Option<ShortItemConfig>,
}

impl Default for BuilderConfig {
    fn default() -> Self {
        Self {
            ngram: NgramConfig::default(),
            wrapped_paragraph: Some(WrappedParagraphConfig::default()),
            short_item: Some(ShortItemConfig::default()),
        }
    }
}

impl BuilderConfig {
    pub fn validate(&self) -> Result<()> {
        self.ngram.validate()?;
        if let Some(wp) = &self.wrapped_paragraph {
            wp.validate()?;
        }
        if let Some(si) = &self.short_item {
            si.validate()?;
        }
        Ok(())
    }
}

/// One benchmark / holdout record fed into [`TextIndexBuilder`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EvalItem {
    /// Primary question / prompt / problem text.
    pub text: String,
    /// Optional multiple-choice options (combined with `text` when `text` is shorter than `ngram.order`).
    #[serde(default)]
    pub choices: Vec<String>,
    /// Optional source URL belonging to the benchmark.
    #[serde(default)]
    pub url: Option<String>,
    /// Optional repository slug (`owner/repo`) belonging to the benchmark.
    #[serde(default)]
    pub repo: Option<String>,
    /// Optional canary string embedded in the benchmark.
    #[serde(default)]
    pub canary: Option<String>,
}

#[derive(Debug, Clone, Copy)]
struct ShortCandidate {
    prefix3_hash: u64,
    token_len: usize,
    doc_freq: usize,
}

/// Statistics returned after compiling a `.decn` index file.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BuildSummary {
    pub eval_item_count: u64,
    pub normalizer_version: String,
    pub ngram_order: usize,
    pub ngram_count: usize,
    pub wrapped_count: usize,
    pub short_item_count: usize,
    pub url_count: usize,
    pub repo_count: usize,
    pub canary_count: usize,
    pub holdout_pattern_count: usize,
}

/// Compiles benchmark / holdout corpora into a sorted, deduplicated, mmap-ready `.decn` file.
#[derive(Debug)]
pub struct TextIndexBuilder<N: TextNormalizer = DefaultNormalizer> {
    config: BuilderConfig,
    normalizer: N,
    ngram_hashes: Vec<u64>,
    wrapped_doc_freq: HashMap<u64, usize>,
    short_candidates: HashMap<u64, ShortCandidate>,
    url_hashes: Vec<u64>,
    repos: HashSet<String>,
    canaries: HashSet<String>,
    holdout_patterns: HashSet<String>,
    eval_item_count: u64,
}

impl TextIndexBuilder<DefaultNormalizer> {
    /// Create a builder using [`DefaultNormalizer`].
    pub fn new(config: BuilderConfig) -> Result<Self> {
        Self::with_normalizer(config, DefaultNormalizer)
    }
}

impl<N: TextNormalizer> TextIndexBuilder<N> {
    /// Create a builder with a custom [`TextNormalizer`] implementation.
    pub fn with_normalizer(config: BuilderConfig, normalizer: N) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            normalizer,
            ngram_hashes: Vec::new(),
            wrapped_doc_freq: HashMap::new(),
            short_candidates: HashMap::new(),
            url_hashes: Vec::new(),
            repos: HashSet::new(),
            canaries: HashSet::new(),
            holdout_patterns: HashSet::new(),
            eval_item_count: 0,
        })
    }

    pub fn add_holdout_pattern(&mut self, pattern: impl AsRef<str>) {
        let p = pattern.as_ref().trim().to_ascii_lowercase();
        if !p.is_empty() {
            self.holdout_patterns.insert(p);
        }
    }

    pub fn add_canary(&mut self, canary: impl AsRef<str>) {
        let c = canary.as_ref().trim();
        if !c.is_empty() {
            self.canaries.insert(c.to_owned());
        }
    }

    pub fn add_url(&mut self, url: impl AsRef<str>) {
        let norm = normalize_url(url.as_ref());
        if !norm.is_empty() {
            self.url_hashes.push(hash_str_u64(&norm));
        }
    }

    pub fn add_repo(&mut self, repo: impl AsRef<str>) {
        let norm = normalize_repo(repo.as_ref());
        if !norm.is_empty() {
            self.repos.insert(norm);
        }
    }

    /// Ingest one benchmark / holdout item into all enabled defense sections.
    pub fn add_eval_item(&mut self, item: &EvalItem) {
        self.eval_item_count += 1;

        if let Some(url) = &item.url {
            self.add_url(url);
        }
        if let Some(repo) = &item.repo {
            self.add_repo(repo);
        }
        if let Some(canary) = &item.canary {
            self.add_canary(canary);
        }

        let tokens = self.normalizer.tokenize(&item.text);
        self.add_wrapped_windows(&item.text);

        if tokens.len() >= self.config.ngram.order {
            // Case A (long item): slide word-level n-gram windows directly.
            self.add_ngrams(&tokens);
        } else if !tokens.is_empty() {
            // Case B (short item): try question + choices and register short-item fallback.
            self.index_short_item(&tokens, item);
        }
    }

    fn index_short_item(&mut self, tokens: &TokenizedText, item: &EvalItem) {
        if !item.choices.is_empty() {
            let mut combined = item.text.clone();
            for choice in &item.choices {
                let trimmed = choice.trim();
                if !trimmed.is_empty() {
                    combined.push(' ');
                    combined.push_str(trimmed);
                }
            }
            let combined_tokens = self.normalizer.tokenize(&combined);
            self.add_ngrams(&combined_tokens);
            self.add_wrapped_windows(&combined);
        }

        let Some(short_cfg) = &self.config.short_item else {
            return;
        };

        if tokens.len() >= 3
            && tokens.len() < 64
            && tokens.as_str().chars().count() >= short_cfg.min_chars
        {
            if let (Some(prefix3_hash), Some(full_hash)) = (
                tokens.window_hash(0, 3),
                tokens.window_hash(0, tokens.len()),
            ) {
                let entry = self
                    .short_candidates
                    .entry(full_hash)
                    .or_insert(ShortCandidate {
                        prefix3_hash,
                        token_len: tokens.len(),
                        doc_freq: 0,
                    });
                entry.doc_freq += 1;
            }
        }
    }

    fn add_ngrams(&mut self, tokens: &TokenizedText) -> usize {
        let before = self.ngram_hashes.len();
        self.ngram_hashes
            .extend(tokens.ngram_hashes(self.config.ngram.order));
        self.ngram_hashes.len() - before
    }

    fn add_wrapped_windows(&mut self, text: &str) {
        let Some(wp_cfg) = &self.config.wrapped_paragraph else {
            return;
        };
        let win = wp_cfg.window_chars;
        let stride = wp_cfg.stride_chars;
        let compact = self.normalizer.compact_alnum(text);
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

    /// Sort, deduplicate, filter high-frequency boilerplate, and atomically write the `.decn` file.
    pub fn write_to_path(mut self, path: impl AsRef<Path>) -> Result<BuildSummary> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|source| DecontamError::Io {
                    path: parent.to_path_buf(),
                    source,
                })?;
            }
        }

        self.ngram_hashes.sort_unstable();
        self.ngram_hashes.dedup();

        let (wrapped_window_chars, mut wrapped_hashes) = match &self.config.wrapped_paragraph {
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

        let mut short_prefix3 = Vec::new();
        let mut short_full = Vec::new();
        let mut short_lengths_mask = 0u64;
        if let Some(short_cfg) = &self.config.short_item {
            for (full_hash, cand) in self.short_candidates {
                if cand.doc_freq <= short_cfg.max_doc_freq && (1..64).contains(&cand.token_len) {
                    short_prefix3.push(cand.prefix3_hash);
                    short_full.push(full_hash);
                    short_lengths_mask |= 1u64 << cand.token_len;
                }
            }
        }
        short_prefix3.sort_unstable();
        short_prefix3.dedup();
        short_full.sort_unstable();
        short_full.dedup();

        self.url_hashes.sort_unstable();
        self.url_hashes.dedup();

        let mut repos: Vec<String> = self.repos.into_iter().collect();
        repos.sort();
        let mut canaries: Vec<String> = self.canaries.into_iter().collect();
        canaries.sort();
        let mut holdout_patterns: Vec<String> = self.holdout_patterns.into_iter().collect();
        holdout_patterns.sort();

        let normalizer_version = self.normalizer.version().to_owned();
        let metadata = IndexMetadata {
            normalizer_version: normalizer_version.clone(),
            repos,
            canaries,
            holdout_patterns,
            eval_item_count: self.eval_item_count,
        };
        let meta_json = serde_json::to_vec(&metadata)?;
        let meta_len = u32::try_from(meta_json.len()).map_err(|_| {
            DecontamError::InvalidConfig("metadata trailer exceeds u32::MAX bytes".to_owned())
        })?;

        let header = IndexHeader {
            ngram_order: self.config.ngram.order as u32,
            wrapped_window_chars,
            short_lengths_mask,
            ngram_count: self.ngram_hashes.len() as u64,
            wrapped_count: wrapped_hashes.len() as u64,
            short_prefix3_count: short_prefix3.len() as u64,
            short_full_count: short_full.len() as u64,
            url_count: self.url_hashes.len() as u64,
        };

        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = path.with_extension(format!("decn.tmp.{}.{seq}", std::process::id()));
        {
            let file = File::create(&tmp_path).map_err(|source| DecontamError::Io {
                path: tmp_path.clone(),
                source,
            })?;
            let mut w = BufWriter::new(file);
            let write_err = |source| DecontamError::Io {
                path: tmp_path.clone(),
                source,
            };

            w.write_all(&header.encode()).map_err(write_err)?;
            for slice in [
                &self.ngram_hashes[..],
                &wrapped_hashes[..],
                &short_prefix3[..],
                &short_full[..],
                &self.url_hashes[..],
            ] {
                for &h in slice {
                    w.write_all(&h.to_le_bytes()).map_err(write_err)?;
                }
            }
            w.write_all(&meta_len.to_le_bytes()).map_err(write_err)?;
            w.write_all(&meta_json).map_err(write_err)?;
            w.flush().map_err(write_err)?;
            w.get_ref().sync_all().map_err(write_err)?;
        }

        std::fs::rename(&tmp_path, path).map_err(|source| DecontamError::Io {
            path: path.to_path_buf(),
            source,
        })?;

        Ok(BuildSummary {
            eval_item_count: self.eval_item_count,
            normalizer_version,
            ngram_order: self.config.ngram.order,
            ngram_count: self.ngram_hashes.len(),
            wrapped_count: wrapped_hashes.len(),
            short_item_count: short_full.len(),
            url_count: self.url_hashes.len(),
            repo_count: metadata.repos.len(),
            canary_count: metadata.canaries.len(),
            holdout_pattern_count: metadata.holdout_patterns.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;
    use crate::norm::{tokenize, DEFAULT_NORMALIZER_VERSION};
    use crate::text::format::{binary_search_le_u64, HEADER_SIZE};

    #[test]
    fn config_validation_rejects_invalid_subconfigs() {
        let bad_order = BuilderConfig {
            ngram: NgramConfig { order: 2 },
            ..Default::default()
        };
        assert!(matches!(
            TextIndexBuilder::new(bad_order),
            Err(DecontamError::InvalidConfig(_))
        ));

        let bad_wrapped = BuilderConfig {
            wrapped_paragraph: Some(WrappedParagraphConfig {
                window_chars: 40,
                stride_chars: 0,
                max_doc_freq: 5,
            }),
            ..Default::default()
        };
        assert!(matches!(
            TextIndexBuilder::new(bad_wrapped),
            Err(DecontamError::InvalidConfig(_))
        ));

        let bad_short = BuilderConfig {
            short_item: Some(ShortItemConfig {
                min_chars: 10,
                max_doc_freq: 0,
            }),
            ..Default::default()
        };
        assert!(matches!(
            TextIndexBuilder::new(bad_short),
            Err(DecontamError::InvalidConfig(_))
        ));
    }

    #[test]
    fn builds_valid_binary_layout_with_deduped_ngrams_and_metadata() {
        let dir = tempdir().unwrap();
        let out = dir.path().join("bench.decn");

        let cfg = BuilderConfig {
            ngram: NgramConfig { order: 5 },
            wrapped_paragraph: None,
            short_item: Some(ShortItemConfig::default()),
        };
        let mut builder = TextIndexBuilder::new(cfg).unwrap();
        builder.add_holdout_pattern("  MMLU_TEST  ");
        builder.add_eval_item(&EvalItem {
            text: "The quick brown fox jumps over the lazy dog".to_owned(),
            url: Some("https://www.Example.com/bench/q1/?ref=1".to_owned()),
            repo: Some("https://github.com/OpenAI/HumanEval.git".to_owned()),
            canary: Some("BENCH-CANARY-999".to_owned()),
            ..Default::default()
        });
        // Duplicate item should be deduplicated in sorted hash sections.
        builder.add_eval_item(&EvalItem {
            text: "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG!!".to_owned(),
            url: Some("http://example.com/bench/q1".to_owned()),
            repo: Some("openai/humaneval".to_owned()),
            canary: Some("BENCH-CANARY-999".to_owned()),
            ..Default::default()
        });

        let summary = builder.write_to_path(&out).unwrap();
        assert_eq!(summary.eval_item_count, 2);
        assert_eq!(summary.normalizer_version, DEFAULT_NORMALIZER_VERSION);
        assert_eq!(summary.ngram_count, 5); // 9 tokens - 5 + 1 = 5 unique 5-grams
        assert_eq!(summary.wrapped_count, 0);
        assert_eq!(summary.url_count, 1);
        assert_eq!(summary.repo_count, 1);
        assert_eq!(summary.canary_count, 1);
        assert_eq!(summary.holdout_pattern_count, 1);

        let bytes = std::fs::read(&out).unwrap();
        let header = IndexHeader::decode(&bytes, &out).unwrap();
        assert_eq!(header.ngram_order, 5);
        assert_eq!(header.wrapped_window_chars, 0);
        assert_eq!(header.ngram_count, 5);
        assert_eq!(header.url_count, 1);

        let ngram_end = HEADER_SIZE + (header.ngram_count as usize) * 8;
        let ngram_section = &bytes[HEADER_SIZE..ngram_end];
        let expected_hash = tokenize("brown fox jumps over the")
            .window_hash(0, 5)
            .unwrap();
        assert!(binary_search_le_u64(ngram_section, expected_hash));

        let url_end = ngram_end + (header.url_count as usize) * 8;
        let url_section = &bytes[ngram_end..url_end];
        assert!(binary_search_le_u64(
            url_section,
            hash_str_u64("example.com/bench/q1")
        ));

        let meta_len = u32::from_le_bytes(bytes[url_end..url_end + 4].try_into().unwrap()) as usize;
        let meta: IndexMetadata =
            serde_json::from_slice(&bytes[url_end + 4..url_end + 4 + meta_len]).unwrap();
        assert_eq!(meta.normalizer_version, DEFAULT_NORMALIZER_VERSION);
        assert_eq!(meta.repos, vec!["openai/humaneval"]);
        assert_eq!(meta.canaries, vec!["BENCH-CANARY-999"]);
        assert_eq!(meta.holdout_patterns, vec!["mmlu_test"]);
        assert_eq!(meta.eval_item_count, 2);
    }

    #[test]
    fn short_item_fallback_indexes_choices_and_filters_high_doc_freq() {
        let dir = tempdir().unwrap();
        let out = dir.path().join("short.decn");

        let cfg = BuilderConfig {
            ngram: NgramConfig { order: 8 },
            wrapped_paragraph: None,
            short_item: Some(ShortItemConfig {
                min_chars: 12,
                max_doc_freq: 2,
            }),
        };
        let mut builder = TextIndexBuilder::new(cfg).unwrap();

        // Unique short question (6 tokens < 8) + choices that together reach >= 8 tokens.
        builder.add_eval_item(&EvalItem {
            text: "What is the capital of France?".to_owned(),
            choices: vec![
                "A. Berlin".to_owned(),
                "B. Paris".to_owned(),
                "C. Rome".to_owned(),
            ],
            ..Default::default()
        });

        // Boilerplate short phrase repeated 3 times (> max_doc_freq = 2) -> filtered out.
        for _ in 0..3 {
            builder.add_eval_item(&EvalItem {
                text: "Choose the correct answer below".to_owned(),
                ..Default::default()
            });
        }

        let summary = builder.write_to_path(&out).unwrap();
        assert_eq!(summary.short_item_count, 1);
        assert!(summary.ngram_count > 0); // combined question + choices yielded 8-grams

        let bytes = std::fs::read(&out).unwrap();
        let header = IndexHeader::decode(&bytes, &out).unwrap();
        // "what is the capital of france" has 6 tokens -> bit 6 set.
        assert_eq!(header.short_lengths_mask, 1u64 << 6);
    }

    #[test]
    fn wrapped_windows_filter_high_doc_freq_boilerplate() {
        let dir = tempdir().unwrap();
        let out = dir.path().join("wrapped.decn");

        let cfg = BuilderConfig {
            ngram: NgramConfig { order: 13 },
            wrapped_paragraph: Some(WrappedParagraphConfig {
                window_chars: 20,
                stride_chars: 10,
                max_doc_freq: 1,
            }),
            short_item: None,
        };
        let mut builder = TextIndexBuilder::new(cfg).unwrap();

        // Repeated boilerplate across 2 docs -> doc_freq = 2 > 1 -> dropped.
        for _ in 0..2 {
            builder.add_eval_item(&EvalItem {
                text: "Read the following passage carefully and select the best option".to_owned(),
                ..Default::default()
            });
        }
        // Unique benchmark text -> retained.
        builder.add_eval_item(&EvalItem {
            text: "A spacecraft orbits Mars at altitude 420 kilometers".to_owned(),
            ..Default::default()
        });

        let summary = builder.write_to_path(&out).unwrap();
        assert!(summary.wrapped_count > 0);

        let bytes = std::fs::read(&out).unwrap();
        let header = IndexHeader::decode(&bytes, &out).unwrap();
        let wrapped_start = HEADER_SIZE + (header.ngram_count as usize) * 8;
        let wrapped_end = wrapped_start + (header.wrapped_count as usize) * 8;
        let wrapped_section = &bytes[wrapped_start..wrapped_end];

        let kept_win: String =
            crate::norm::compact_alnum("A spacecraft orbits Mars at altitude 420 kilometers")
                .chars()
                .take(20)
                .collect();
        let dropped_win: String = crate::norm::compact_alnum(
            "Read the following passage carefully and select the best option",
        )
        .chars()
        .take(20)
        .collect();

        assert!(binary_search_le_u64(
            wrapped_section,
            hash_str_u64(&kept_win)
        ));
        assert!(!binary_search_le_u64(
            wrapped_section,
            hash_str_u64(&dropped_win)
        ));
    }
}
