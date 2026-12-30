//! Text, URL, and repository normalization plus deterministic 64-bit hashing.
//!
//! Designed as a standalone module (future `decontam-norm` crate) with no
//! dependency on any specific index format or modality.

use xxhash_rust::xxh3::xxh3_64;

/// Version identifier for [`DefaultNormalizer`].
/// Any change to tokenization or normalization rules must bump this version
/// because prebuilt index hashes depend on it.
pub const DEFAULT_NORMALIZER_VERSION: &str = "norm-v1";

/// Half-open UTF-8 byte range `[start, end)` of one token inside a normalized buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenSpan {
    pub start: usize,
    pub end: usize,
}

/// Owns a single normalized `String` buffer alongside [`TokenSpan`] byte ranges
/// for each token.
///
/// Because `buf` separates adjacent tokens with a single ASCII space, both
/// individual tokens (`&str`) and contiguous n-gram windows (`&str`) can be
/// sliced and hashed in `O(1)` with **zero per-token or per-ngram heap allocations**.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizedText {
    buf: String,
    spans: Vec<TokenSpan>,
}

impl TokenizedText {
    /// Build a [`TokenizedText`] from an already-normalized string whose tokens
    /// are separated by single ASCII spaces with no leading or trailing whitespace.
    pub fn from_normalized(buf: String) -> Self {
        let mut spans = Vec::new();
        let mut start: Option<usize> = None;

        for (idx, b) in buf.bytes().enumerate() {
            if b == b' ' {
                if let Some(s) = start.take() {
                    spans.push(TokenSpan { start: s, end: idx });
                }
            } else if start.is_none() {
                start = Some(idx);
            }
        }
        if let Some(s) = start {
            spans.push(TokenSpan {
                start: s,
                end: buf.len(),
            });
        }

        Self { buf, spans }
    }

    /// Full normalized text buffer.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.buf
    }

    /// Token byte spans within [`Self::as_str`].
    #[inline]
    pub fn spans(&self) -> &[TokenSpan] {
        &self.spans
    }

    /// Number of tokens.
    #[inline]
    pub fn len(&self) -> usize {
        self.spans.len()
    }

    /// Returns `true` if there are zero tokens.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// Zero-copy slice of the `index`-th token.
    #[inline]
    pub fn get(&self, index: usize) -> Option<&str> {
        let span = self.spans.get(index)?;
        Some(&self.buf[span.start..span.end])
    }

    /// Zero-copy iterator over all tokens as `&str`.
    pub fn iter(&self) -> impl Iterator<Item = &str> + '_ {
        self.spans
            .iter()
            .map(|span| &self.buf[span.start..span.end])
    }

    /// Collect zero-copy `&str` token slices borrowing from `self`.
    pub fn tokens(&self) -> Vec<&str> {
        self.iter().collect()
    }

    /// Zero-copy slice covering `len` contiguous tokens starting at `start`.
    ///
    /// Because `buf` uses single ASCII spaces between tokens, this is a direct
    /// `O(1)` subslice with no string joining or allocation.
    #[inline]
    pub fn window(&self, start: usize, len: usize) -> Option<&str> {
        if len == 0 {
            return None;
        }
        let end_idx = start.checked_add(len)?.checked_sub(1)?;
        let first = self.spans.get(start)?;
        let last = self.spans.get(end_idx)?;
        Some(&self.buf[first.start..last.end])
    }

    /// Deterministic `XXH3-64` hash of `len` contiguous tokens starting at `start` (zero allocations).
    #[inline]
    pub fn window_hash(&self, start: usize, len: usize) -> Option<u64> {
        self.window(start, len).map(hash_str_u64)
    }

    /// Zero-allocation iterator yielding `XXH3-64` hashes for every sliding `n`-gram window.
    pub fn ngram_hashes(&self, n: usize) -> impl Iterator<Item = u64> + '_ {
        let count = if n == 0 || self.spans.len() < n {
            0
        } else {
            self.spans.len() - n + 1
        };
        (0..count).map(move |i| {
            let start = self.spans[i].start;
            let end = self.spans[i + n - 1].end;
            hash_str_u64(&self.buf[start..end])
        })
    }
}

/// Pluggable text normalization strategy used identically at index-build and query time.
pub trait TextNormalizer: Send + Sync {
    /// Stable version tag stored alongside built indexes to prevent norm-version drift.
    fn version(&self) -> &'static str;

    /// Normalize raw text into lowercase single-space-delimited terms.
    fn normalize_text(&self, input: &str) -> String;

    /// Normalize and tokenize into a zero-copy [`TokenizedText`] buffer.
    fn tokenize(&self, input: &str) -> TokenizedText {
        TokenizedText::from_normalized(self.normalize_text(input))
    }

    /// Compact alphanumeric-only lowercase stream resilient to line-break reflows.
    fn compact_alnum(&self, input: &str) -> String;
}

/// Default Unicode-aware normalizer:
/// - lowercases Unicode characters
/// - replaces punctuation / symbols with single ASCII spaces
/// - collapses consecutive whitespace
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultNormalizer;

impl TextNormalizer for DefaultNormalizer {
    fn version(&self) -> &'static str {
        DEFAULT_NORMALIZER_VERSION
    }

    fn normalize_text(&self, input: &str) -> String {
        normalize_text(input)
    }

    fn compact_alnum(&self, input: &str) -> String {
        compact_alnum(input)
    }
}

/// Normalize text with the default Unicode-aware rules:
/// - lowercases Unicode characters
/// - replaces punctuation / symbols with ASCII spaces while preserving Unicode alphanumerics
/// - collapses consecutive whitespace into single ASCII spaces
pub fn normalize_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = true;

    for ch in input.chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                out.push(lower);
            }
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }

    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Normalize and tokenize using [`DefaultNormalizer`] with zero per-token heap allocations.
pub fn tokenize(input: &str) -> TokenizedText {
    DefaultNormalizer.tokenize(input)
}

/// Compact alphanumeric-only lowercase stream used for wrapped-paragraph matching,
/// making it resilient to PDF/web soft line breaks and whitespace reflows.
pub fn compact_alnum(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                out.push(lower);
            }
        }
    }
    out
}

/// Normalize a URL for exact-URL matching (strip scheme, `www.`, query/fragment, trailing `/`, lowercase).
pub fn normalize_url(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lower = trimmed.to_ascii_lowercase();
    let without_scheme = lower
        .strip_prefix("https://")
        .or_else(|| lower.strip_prefix("http://"))
        .unwrap_or(&lower);
    let without_www = without_scheme
        .strip_prefix("www.")
        .unwrap_or(without_scheme);
    let without_frag = without_www.split('#').next().unwrap_or(without_www);
    let without_query = without_frag.split('?').next().unwrap_or(without_frag);
    without_query.trim_end_matches('/').to_owned()
}

/// Normalize a repository slug (`owner/repo`), stripping common host prefixes and `.git`.
pub fn normalize_repo(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        return String::new();
    }
    let stripped = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .unwrap_or(&trimmed);
    let stripped = stripped
        .strip_prefix("github.com/")
        .or_else(|| stripped.strip_prefix("gitlab.com/"))
        .or_else(|| stripped.strip_prefix("huggingface.co/datasets/"))
        .or_else(|| stripped.strip_prefix("huggingface.co/"))
        .unwrap_or(stripped);
    let stripped = stripped.trim_matches('/');
    stripped.strip_suffix(".git").unwrap_or(stripped).to_owned()
}

/// Deterministic 64-bit hash (`XXH3-64`) for a string slice.
#[inline]
pub fn hash_str_u64(s: &str) -> u64 {
    xxh3_64(s.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_punctuation_case_and_spaces() {
        assert_eq!(
            normalize_text("  Hello,   WORLD!!  What's 2+2? "),
            "hello world what s 2 2"
        );
    }

    #[test]
    fn normalizes_unicode_text() {
        assert_eq!(normalize_text("  Café — naïve, 2026! "), "café naïve 2026");
        assert_eq!(normalize_text("测试：第一题。"), "测试 第一题");
    }

    #[test]
    fn default_normalizer_trait_matches_free_functions() {
        let norm = DefaultNormalizer;
        assert_eq!(norm.version(), DEFAULT_NORMALIZER_VERSION);
        assert_eq!(norm.normalize_text("A, B!"), normalize_text("A, B!"));
        assert_eq!(norm.tokenize("A, B!"), tokenize("A, B!"));
        assert_eq!(norm.compact_alnum("A\nB!"), compact_alnum("A\nB!"));
    }

    #[test]
    fn tokenized_text_slices_tokens_and_windows_zero_copy() {
        let empty = tokenize("   !!! --- ");
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.get(0), None);
        assert_eq!(empty.window(0, 1), None);
        assert_eq!(empty.ngram_hashes(3).count(), 0);

        let tt = tokenize("The quick, brown fox jumps!");
        assert_eq!(tt.len(), 5);
        assert_eq!(tt.as_str(), "the quick brown fox jumps");
        assert_eq!(tt.tokens(), vec!["the", "quick", "brown", "fox", "jumps"]);
        assert_eq!(tt.get(1), Some("quick"));
        assert_eq!(tt.get(5), None);
        assert_eq!(tt.window(0, 3), Some("the quick brown"));
        assert_eq!(tt.window(2, 3), Some("brown fox jumps"));
        assert_eq!(tt.window(3, 3), None);
        assert_eq!(tt.window(0, 0), None);
        assert_eq!(
            tt.window_hash(0, 5),
            Some(hash_str_u64("the quick brown fox jumps"))
        );

        let ngram3: Vec<u64> = tt.ngram_hashes(3).collect();
        assert_eq!(
            ngram3,
            vec![
                hash_str_u64("the quick brown"),
                hash_str_u64("quick brown fox"),
                hash_str_u64("brown fox jumps"),
            ]
        );
        assert_eq!(tt.ngram_hashes(6).count(), 0);
        assert_eq!(tt.ngram_hashes(0).count(), 0);
    }

    #[test]
    fn tokenized_text_handles_multibyte_unicode_spans() {
        let tt = tokenize("Café, 测试：第一题!");
        assert_eq!(tt.tokens(), vec!["café", "测试", "第一题"]);
        assert_eq!(tt.window(0, 2), Some("café 测试"));
        assert_eq!(tt.window(1, 2), Some("测试 第一题"));
    }

    #[test]
    fn compact_alnum_ignores_linebreaks_and_punctuation() {
        let a = "If x + 2 = 5,\nwhat is x?";
        let b = "If  x+2=5, what is   x?";
        assert_eq!(compact_alnum(a), compact_alnum(b));
        assert_eq!(compact_alnum(a), "ifx25whatisx");
    }

    #[test]
    fn normalizes_urls() {
        assert_eq!(
            normalize_url("HTTPS://www.Example.COM/path/to/page/?a=1#top"),
            "example.com/path/to/page"
        );
        assert_eq!(normalize_url("http://example.com///"), "example.com");
        assert_eq!(normalize_url("   "), "");
    }

    #[test]
    fn normalizes_repos() {
        assert_eq!(
            normalize_repo("https://github.com/OpenAI/HumanEval.git/"),
            "openai/humaneval"
        );
        assert_eq!(
            normalize_repo("https://huggingface.co/datasets/openai/gsm8k"),
            "openai/gsm8k"
        );
        assert_eq!(normalize_repo("  owner/repo  "), "owner/repo");
    }
}
