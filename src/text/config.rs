use serde::{Deserialize, Serialize};

use crate::error::{DecontamError, Result};
use crate::text::format::{MAX_NGRAM_ORDER, MIN_NGRAM_ORDER};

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

/// One benchmark / holdout record fed into [`crate::text::TextIndexBuilder`].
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_validation_rejects_invalid_subconfigs() {
        let bad_order = BuilderConfig {
            ngram: NgramConfig { order: 2 },
            ..Default::default()
        };
        assert!(matches!(
            bad_order.validate(),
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
            bad_wrapped.validate(),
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
            bad_short.validate(),
            Err(DecontamError::InvalidConfig(_))
        ));
    }
}
