use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::reader::DecnReader;
use decontam_core::{DecontamError, Result};
use decontam_norm::{
    hash_str_u64, normalize_repo, normalize_url, DefaultNormalizer, TextNormalizer, TokenizedText,
};

/// Input sample screened by [`TextDecontamIndex`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Document {
    pub text: String,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub dataset: Option<String>,
}

/// Zero-copy borrowed document view used by columnar integrations (such as `decontam-arrow`)
/// to screen Arrow string columns directly without allocating a `String` per row.
#[derive(Debug, Clone, Copy, Default)]
pub struct DocumentRef<'a> {
    pub text: &'a str,
    pub url: Option<&'a str>,
    pub repo: Option<&'a str>,
    pub dataset: Option<&'a str>,
}

/// Reason why a [`Document`] was flagged as contaminated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "detail", rename_all = "snake_case")]
pub enum MatchReason {
    HoldoutPattern(String),
    ExactUrl,
    EvalRepo,
    NgramMatch(usize),
    ShortItem,
    WrappedParagraph,
    Canary,
}

/// Per-call toggle switches controlling which defenses run during screening.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScreenOptions {
    pub check_holdout_patterns: bool,
    pub check_short_items: bool,
    pub check_wrapped_paragraphs: bool,
}

impl Default for ScreenOptions {
    fn default() -> Self {
        Self {
            check_holdout_patterns: true,
            check_short_items: true,
            check_wrapped_paragraphs: true,
        }
    }
}

/// Output of screening one [`Document`] against a [`TextDecontamIndex`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenResult {
    pub contaminated: bool,
    pub reasons: Vec<MatchReason>,
    pub index_sha256: String,
}

/// Non-destructive, row-level annotation state supporting monotonic updates.
///
/// Monotonic invariants:
/// - `excluded == Some(true)` can never be cleared back to `Some(false)` or `None`.
/// - `passed == Some(false)` can never be promoted back to `Some(true)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RowAnnotation {
    pub excluded: Option<bool>,
    pub passed: Option<bool>,
}

/// Merge a screening result into an existing [`RowAnnotation`] monotonically.
///
/// When `certify_clean` is `true`, rows that are neither previously excluded nor
/// newly hit are marked `excluded = Some(false)` and `passed = Some(true)` unless
/// `prev.passed` was already `Some(false)`.
pub fn annotate_monotonic(
    prev: RowAnnotation,
    result: &ScreenResult,
    certify_clean: bool,
) -> RowAnnotation {
    let excluded_true = prev.excluded == Some(true) || result.contaminated;
    if excluded_true {
        return RowAnnotation {
            excluded: Some(true),
            passed: Some(false),
        };
    }

    let excluded = if certify_clean {
        Some(false)
    } else {
        prev.excluded
    };
    let passed = match prev.passed {
        Some(false) => Some(false),
        _ if certify_clean => Some(true),
        other => other,
    };
    RowAnnotation { excluded, passed }
}

/// Online read-only `mmap` text decontamination engine.
///
/// Safe to share across threads (`Send + Sync`) and across processes on the same
/// machine (sharing physical RAM via Linux/macOS Page Cache).
#[derive(Debug)]
pub struct TextDecontamIndex<N: TextNormalizer = DefaultNormalizer> {
    reader: DecnReader,
    normalizer: N,
}

impl TextDecontamIndex<DefaultNormalizer> {
    /// Open a compiled `.decn` file using [`DefaultNormalizer`].
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_normalizer(path, DefaultNormalizer)
    }
}

impl<N: TextNormalizer> TextDecontamIndex<N> {
    /// Open a compiled `.decn` file and verify its `normalizer_version` matches `normalizer` (fail-closed).
    pub fn open_with_normalizer(path: impl AsRef<Path>, normalizer: N) -> Result<Self> {
        let path_ref = path.as_ref();
        let reader = DecnReader::open(path_ref)?;
        let expected_ver = normalizer.version();
        let file_ver = reader.metadata().normalizer_version.as_str();
        if file_ver != expected_ver {
            return Err(DecontamError::InvalidIndex {
                path: path_ref.to_path_buf(),
                reason: format!(
                    "normalizer_version mismatch: index was built with {file_ver:?}, reader expects {expected_ver:?}"
                ),
            });
        }
        Ok(Self { reader, normalizer })
    }

    /// SHA-256 hex digest of the mapped `.decn` index file.
    #[inline]
    pub fn index_sha256(&self) -> &str {
        self.reader.sha256_hex()
    }

    /// Underlying read-only reader for inspecting header/metadata statistics.
    #[inline]
    pub fn reader(&self) -> &DecnReader {
        &self.reader
    }

    /// Screen a single [`Document`] across all enabled defenses in a single tokenization pass.
    pub fn screen(&self, doc: &Document, opts: &ScreenOptions) -> ScreenResult {
        self.screen_ref(
            DocumentRef {
                text: doc.text.as_str(),
                url: doc.url.as_deref(),
                repo: doc.repo.as_deref(),
                dataset: doc.dataset.as_deref(),
            },
            opts,
        )
    }

    /// Zero-copy variant of [`Self::screen`] accepting borrowed `&str` fields.
    pub fn screen_ref(&self, doc: DocumentRef<'_>, opts: &ScreenOptions) -> ScreenResult {
        let mut reasons = Vec::new();

        // 1. Source metadata checks: holdout patterns, exact URL, eval repo
        if opts.check_holdout_patterns {
            self.check_holdout_patterns(doc, &mut reasons);
        }
        if let Some(url) = doc.url {
            let norm = normalize_url(url);
            if !norm.is_empty() && self.reader.contains_url(hash_str_u64(&norm)) {
                reasons.push(MatchReason::ExactUrl);
            }
        }
        if let Some(repo) = doc.repo {
            let norm = normalize_repo(repo);
            if !norm.is_empty() && self.reader.metadata().repos.binary_search(&norm).is_ok() {
                reasons.push(MatchReason::EvalRepo);
            }
        }

        // 2. Text checks (single tokenization pass)
        if !doc.text.is_empty() {
            let tokens = self.normalizer.tokenize(doc.text);
            let n = self.reader.header().ngram_order as usize;

            if self.reader.has_ngrams() && self.match_ngrams(&tokens, n) {
                reasons.push(MatchReason::NgramMatch(n));
            }
            if opts.check_short_items && self.reader.has_short_items() && self.match_short(&tokens)
            {
                reasons.push(MatchReason::ShortItem);
            }
            if opts.check_wrapped_paragraphs
                && self.reader.has_wrapped()
                && self.match_wrapped(doc.text)
            {
                reasons.push(MatchReason::WrappedParagraph);
            }
            if self.match_canary(doc.text) {
                reasons.push(MatchReason::Canary);
            }
        }

        ScreenResult {
            contaminated: !reasons.is_empty(),
            reasons,
            index_sha256: self.reader.sha256_hex().to_owned(),
        }
    }

    /// Screen a batch of documents in parallel using Rayon.
    pub fn screen_batch(&self, docs: &[Document], opts: &ScreenOptions) -> Vec<ScreenResult> {
        docs.par_iter().map(|doc| self.screen(doc, opts)).collect()
    }

    fn check_holdout_patterns(&self, doc: DocumentRef<'_>, reasons: &mut Vec<MatchReason>) {
        let patterns = &self.reader.metadata().holdout_patterns;
        if patterns.is_empty() {
            return;
        }
        let haystacks = [doc.dataset, doc.url, doc.repo];
        for pat in patterns {
            let matched = haystacks
                .iter()
                .flatten()
                .any(|h| h.to_ascii_lowercase().contains(pat.as_str()));
            if matched {
                reasons.push(MatchReason::HoldoutPattern(pat.clone()));
            }
        }
    }

    fn match_ngrams(&self, tokens: &TokenizedText, n: usize) -> bool {
        tokens
            .ngram_hashes(n)
            .any(|h| self.reader.contains_ngram(h))
    }

    /// Two-stage short-item lookup:
    /// 1) Check 3-token prefix hash at position `i` (`O(log N)` — rejects ~99.9% of positions)
    /// 2) Only on prefix hit, probe exact lengths set in `short_lengths_mask`
    fn match_short(&self, tokens: &TokenizedText) -> bool {
        if tokens.len() < 3 {
            return false;
        }
        let mask = self.reader.header().short_lengths_mask;
        for start in 0..=tokens.len() - 3 {
            let Some(p3) = tokens.window_hash(start, 3) else {
                continue;
            };
            if !self.reader.contains_short_prefix3(p3) {
                continue;
            }
            // Iterate only the set bits of `mask` using trailing_zeros.
            let mut rem = mask;
            while rem != 0 {
                let len = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                if let Some(full) = tokens.window_hash(start, len) {
                    if self.reader.contains_short_full(full) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Stride-1 character sliding window over `compact_alnum` to match offline-sampled windows.
    fn match_wrapped(&self, text: &str) -> bool {
        let win = self.reader.header().wrapped_window_chars as usize;
        if win == 0 {
            return false;
        }
        let compact = self.normalizer.compact_alnum(text);
        let char_offsets: Vec<usize> = compact.char_indices().map(|(idx, _)| idx).collect();
        if char_offsets.len() < win {
            return false;
        }
        let total_chars = char_offsets.len();
        for start_char in 0..=total_chars - win {
            let byte_start = char_offsets[start_char];
            let byte_end = if start_char + win < total_chars {
                char_offsets[start_char + win]
            } else {
                compact.len()
            };
            let h = hash_str_u64(&compact[byte_start..byte_end]);
            if self.reader.contains_wrapped(h) {
                return true;
            }
        }
        false
    }

    fn match_canary(&self, text: &str) -> bool {
        self.reader
            .metadata()
            .canaries
            .iter()
            .any(|c| text.contains(c.as_str()))
    }
}
