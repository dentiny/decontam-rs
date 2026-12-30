use std::collections::HashSet;

use decontam_norm::{hash_str_u64, normalize_repo, normalize_url};

/// Finalized non-text metadata sections (URL hashes + repos, canaries, holdout patterns).
#[derive(Debug, Default)]
pub(crate) struct SourceMetaSections {
    pub url_hashes: Vec<u64>,
    pub repos: Vec<String>,
    pub canaries: Vec<String>,
    pub holdout_patterns: Vec<String>,
}

/// Collects and normalizes source-level identifiers: URLs, repository slugs, canaries, and holdout patterns.
#[derive(Debug, Default)]
pub(crate) struct SourceMetaCollector {
    url_hashes: Vec<u64>,
    repos: HashSet<String>,
    canaries: HashSet<String>,
    holdout_patterns: HashSet<String>,
}

impl SourceMetaCollector {
    pub(crate) fn add_holdout_pattern(&mut self, pattern: impl AsRef<str>) {
        let p = pattern.as_ref().trim().to_ascii_lowercase();
        if !p.is_empty() {
            self.holdout_patterns.insert(p);
        }
    }

    pub(crate) fn add_canary(&mut self, canary: impl AsRef<str>) {
        let c = canary.as_ref().trim();
        if !c.is_empty() {
            self.canaries.insert(c.to_owned());
        }
    }

    pub(crate) fn add_url(&mut self, url: impl AsRef<str>) {
        let norm = normalize_url(url.as_ref());
        if !norm.is_empty() {
            self.url_hashes.push(hash_str_u64(&norm));
        }
    }

    pub(crate) fn add_repo(&mut self, repo: impl AsRef<str>) {
        let norm = normalize_repo(repo.as_ref());
        if !norm.is_empty() {
            self.repos.insert(norm);
        }
    }

    pub(crate) fn finalize(mut self) -> SourceMetaSections {
        self.url_hashes.sort_unstable();
        self.url_hashes.dedup();

        let mut repos: Vec<String> = self.repos.into_iter().collect();
        repos.sort();
        let mut canaries: Vec<String> = self.canaries.into_iter().collect();
        canaries.sort();
        let mut holdout_patterns: Vec<String> = self.holdout_patterns.into_iter().collect();
        holdout_patterns.sort();

        SourceMetaSections {
            url_hashes: self.url_hashes,
            repos,
            canaries,
            holdout_patterns,
        }
    }
}
