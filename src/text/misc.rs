use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{DecontamError, Result};
use crate::norm::{hash_str_u64, normalize_repo, normalize_url};
use crate::text::format::{IndexHeader, IndexMetadata};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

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

/// Atomically serialize a `.decn` binary index file via temp-file + `sync_all` + `rename`.
pub(crate) fn write_decn_file(
    path: &Path,
    header: &IndexHeader,
    u64_sections: [&[u64]; 5],
    metadata: &IndexMetadata,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|source| DecontamError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
    }

    let meta_json = serde_json::to_vec(metadata)?;
    let meta_len = u32::try_from(meta_json.len()).map_err(|_| {
        DecontamError::InvalidConfig("metadata trailer exceeds u32::MAX bytes".to_owned())
    })?;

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
        for slice in u64_sections {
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

    Ok(())
}
