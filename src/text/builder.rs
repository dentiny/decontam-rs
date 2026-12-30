use std::path::Path;

use crate::error::Result;
use crate::norm::{DefaultNormalizer, TextNormalizer};
use crate::text::config::{BuildSummary, BuilderConfig, EvalItem};
use crate::text::format::{IndexHeader, IndexMetadata};
use crate::text::long_text::LongTextCollector;
use crate::text::misc::SourceMetaCollector;
use crate::text::short_text::ShortTextCollector;
use crate::text::writer::write_decn_file;

/// Compiles benchmark / holdout corpora into a sorted, deduplicated, mmap-ready `.decn` file.
#[derive(Debug)]
pub struct TextIndexBuilder<N: TextNormalizer = DefaultNormalizer> {
    config: BuilderConfig,
    normalizer: N,
    long_text: LongTextCollector,
    short_text: ShortTextCollector,
    source_meta: SourceMetaCollector,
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
        let long_text =
            LongTextCollector::new(config.ngram.clone(), config.wrapped_paragraph.clone());
        let short_text = ShortTextCollector::new(config.short_item.clone());
        Ok(Self {
            config,
            normalizer,
            long_text,
            short_text,
            source_meta: SourceMetaCollector::default(),
            eval_item_count: 0,
        })
    }

    pub fn add_holdout_pattern(&mut self, pattern: impl AsRef<str>) {
        self.source_meta.add_holdout_pattern(pattern);
    }

    pub fn add_canary(&mut self, canary: impl AsRef<str>) {
        self.source_meta.add_canary(canary);
    }

    pub fn add_url(&mut self, url: impl AsRef<str>) {
        self.source_meta.add_url(url);
    }

    pub fn add_repo(&mut self, repo: impl AsRef<str>) {
        self.source_meta.add_repo(repo);
    }

    /// Ingest one benchmark / holdout item into all enabled defense sections.
    pub fn add_eval_item(&mut self, item: &EvalItem) {
        self.eval_item_count += 1;

        if let Some(url) = &item.url {
            self.source_meta.add_url(url);
        }
        if let Some(repo) = &item.repo {
            self.source_meta.add_repo(repo);
        }
        if let Some(canary) = &item.canary {
            self.source_meta.add_canary(canary);
        }

        let tokens = self.normalizer.tokenize(&item.text);
        self.long_text
            .add_wrapped_windows(&item.text, &self.normalizer);

        if tokens.len() >= self.config.ngram.order {
            // Long item: slide word-level n-gram windows directly.
            self.long_text.add_ngrams(&tokens);
        } else if !tokens.is_empty() {
            // Short item: try question + choices and register short-item fallback.
            self.short_text
                .add_short_item(&tokens, item, &self.normalizer, &mut self.long_text);
        }
    }

    /// Finalize all sections and atomically write the `.decn` file.
    pub fn write_to_path(self, path: impl AsRef<Path>) -> Result<BuildSummary> {
        let long = self.long_text.finalize();
        let short = self.short_text.finalize();
        let meta_sections = self.source_meta.finalize();

        let normalizer_version = self.normalizer.version().to_owned();
        let metadata = IndexMetadata {
            normalizer_version: normalizer_version.clone(),
            repos: meta_sections.repos,
            canaries: meta_sections.canaries,
            holdout_patterns: meta_sections.holdout_patterns,
            eval_item_count: self.eval_item_count,
        };

        let header = IndexHeader {
            ngram_order: self.config.ngram.order as u32,
            wrapped_window_chars: long.wrapped_window_chars,
            short_lengths_mask: short.lengths_mask,
            ngram_count: long.ngram_hashes.len() as u64,
            wrapped_count: long.wrapped_hashes.len() as u64,
            short_prefix3_count: short.prefix3_hashes.len() as u64,
            short_full_count: short.full_hashes.len() as u64,
            url_count: meta_sections.url_hashes.len() as u64,
        };

        write_decn_file(
            path.as_ref(),
            &header,
            [
                &long.ngram_hashes,
                &long.wrapped_hashes,
                &short.prefix3_hashes,
                &short.full_hashes,
                &meta_sections.url_hashes,
            ],
            &metadata,
        )?;

        Ok(BuildSummary {
            eval_item_count: self.eval_item_count,
            normalizer_version,
            ngram_order: self.config.ngram.order,
            ngram_count: long.ngram_hashes.len(),
            wrapped_count: long.wrapped_hashes.len(),
            short_item_count: short.full_hashes.len(),
            url_count: meta_sections.url_hashes.len(),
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
    use crate::norm::{hash_str_u64, tokenize, DEFAULT_NORMALIZER_VERSION};
    use crate::text::config::{NgramConfig, ShortItemConfig};
    use crate::text::format::{binary_search_le_u64, HEADER_SIZE};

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
        assert_eq!(summary.ngram_count, 5);
        assert_eq!(summary.wrapped_count, 0);
        assert_eq!(summary.url_count, 1);
        assert_eq!(summary.repo_count, 1);
        assert_eq!(summary.canary_count, 1);
        assert_eq!(summary.holdout_pattern_count, 1);

        let bytes = std::fs::read(&out).unwrap();
        let header = IndexHeader::decode(&bytes, &out).unwrap();
        assert_eq!(header.ngram_order, 5);
        assert_eq!(header.ngram_count, 5);
        assert_eq!(header.url_count, 1);

        let ngram_end = HEADER_SIZE + (header.ngram_count as usize) * 8;
        let expected_hash = tokenize("brown fox jumps over the")
            .window_hash(0, 5)
            .unwrap();
        assert!(binary_search_le_u64(
            &bytes[HEADER_SIZE..ngram_end],
            expected_hash
        ));

        let url_end = ngram_end + (header.url_count as usize) * 8;
        assert!(binary_search_le_u64(
            &bytes[ngram_end..url_end],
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
}
