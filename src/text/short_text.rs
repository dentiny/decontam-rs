use std::collections::HashMap;

use crate::norm::{TextNormalizer, TokenizedText};
use crate::text::config::{EvalItem, ShortItemConfig};
use crate::text::long_text::LongTextCollector;

#[derive(Debug, Clone, Copy)]
struct ShortCandidate {
    prefix3_hash: u64,
    token_len: usize,
    doc_freq: usize,
}

/// Finalized, sorted, deduplicated hash sections produced from short-text processing.
#[derive(Debug, Default)]
pub(crate) struct ShortTextSections {
    pub prefix3_hashes: Vec<u64>,
    pub full_hashes: Vec<u64>,
    pub lengths_mask: u64,
}

/// Handles benchmark items shorter than `ngram.order` tokens:
/// 1. If `choices` are present, combines question + choices and feeds them into [`LongTextCollector`]
/// 2. Registers qualifying short questions (`>= 3` tokens, `>= min_chars`) with a 3-token prefix hash,
///    full hash, and document-frequency counter to drop generic boilerplate before writing.
#[derive(Debug)]
pub(crate) struct ShortTextCollector {
    config: Option<ShortItemConfig>,
    candidates: HashMap<u64, ShortCandidate>,
}

impl ShortTextCollector {
    pub(crate) fn new(config: Option<ShortItemConfig>) -> Self {
        Self {
            config,
            candidates: HashMap::new(),
        }
    }

    /// Process a short eval item (`0 < tokens.len() < ngram.order`).
    pub(crate) fn add_short_item<N: TextNormalizer>(
        &mut self,
        tokens: &TokenizedText,
        item: &EvalItem,
        normalizer: &N,
        long_text: &mut LongTextCollector,
    ) {
        if !item.choices.is_empty() {
            let mut combined = item.text.clone();
            for choice in &item.choices {
                let trimmed = choice.trim();
                if !trimmed.is_empty() {
                    combined.push(' ');
                    combined.push_str(trimmed);
                }
            }
            let combined_tokens = normalizer.tokenize(&combined);
            long_text.add_ngrams(&combined_tokens);
            long_text.add_wrapped_windows(&combined, normalizer);
        }

        let Some(short_cfg) = &self.config else {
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
                let entry = self.candidates.entry(full_hash).or_insert(ShortCandidate {
                    prefix3_hash,
                    token_len: tokens.len(),
                    doc_freq: 0,
                });
                entry.doc_freq += 1;
            }
        }
    }

    /// Filter out high-frequency generic short phrases and produce sorted prefix3/full arrays + bitmask.
    pub(crate) fn finalize(self) -> ShortTextSections {
        let Some(short_cfg) = &self.config else {
            return ShortTextSections::default();
        };

        let mut prefix3_hashes = Vec::new();
        let mut full_hashes = Vec::new();
        let mut lengths_mask = 0u64;

        for (full_hash, cand) in self.candidates {
            if cand.doc_freq <= short_cfg.max_doc_freq && (1..64).contains(&cand.token_len) {
                prefix3_hashes.push(cand.prefix3_hash);
                full_hashes.push(full_hash);
                lengths_mask |= 1u64 << cand.token_len;
            }
        }

        prefix3_hashes.sort_unstable();
        prefix3_hashes.dedup();
        full_hashes.sort_unstable();
        full_hashes.dedup();

        ShortTextSections {
            prefix3_hashes,
            full_hashes,
            lengths_mask,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::norm::DefaultNormalizer;
    use crate::text::config::NgramConfig;

    #[test]
    fn indexes_choices_and_filters_high_doc_freq_short_phrases() {
        let norm = DefaultNormalizer;
        let mut long_text = LongTextCollector::new(NgramConfig { order: 8 }, None);
        let mut short_text = ShortTextCollector::new(Some(ShortItemConfig {
            min_chars: 12,
            max_doc_freq: 2,
        }));

        let unique = EvalItem {
            text: "What is the capital of France?".to_owned(),
            choices: vec![
                "A. Berlin".to_owned(),
                "B. Paris".to_owned(),
                "C. Rome".to_owned(),
            ],
            ..Default::default()
        };
        let unique_toks = norm.tokenize(&unique.text);
        short_text.add_short_item(&unique_toks, &unique, &norm, &mut long_text);

        let repeated = EvalItem {
            text: "Choose the correct answer below".to_owned(),
            ..Default::default()
        };
        let repeated_toks = norm.tokenize(&repeated.text);
        for _ in 0..3 {
            short_text.add_short_item(&repeated_toks, &repeated, &norm, &mut long_text);
        }

        let long_out = long_text.finalize();
        let short_out = short_text.finalize();

        assert!(!long_out.ngram_hashes.is_empty());
        assert_eq!(short_out.full_hashes.len(), 1);
        assert_eq!(short_out.prefix3_hashes.len(), 1);
        // "what is the capital of france" has 6 tokens -> bit 6 set.
        assert_eq!(short_out.lengths_mask, 1u64 << 6);
    }
}
