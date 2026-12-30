use std::collections::HashMap;

use crate::error::{DecontamError, Result};

/// One sorted exact 32-byte SHA-256 digest paired with its interned `u32` label ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExactSha256Entry {
    pub digest: [u8; 32],
    pub label_id: u32,
}

/// String-interning helper mapping benchmark labels to compact 4-byte `u32` IDs.
#[derive(Debug, Default)]
pub struct LabelInterner {
    /// Maps each unique benchmark label (`String` key) to its compact interned label ID (`u32` value, index into `labels`).
    map: HashMap<String, u32>,
    /// Ordered table of unique labels indexed by the `u32` IDs stored in `map`.
    labels: Vec<String>,
}

impl LabelInterner {
    pub fn intern(&mut self, label: &str) -> Result<u32> {
        if let Some(&id) = self.map.get(label) {
            return Ok(id);
        }
        let id = u32::try_from(self.labels.len()).map_err(|_| {
            DecontamError::InvalidConfig("label table exceeds u32::MAX entries".to_owned())
        })?;
        let owned = label.to_owned();
        self.labels.push(owned.clone());
        self.map.insert(owned, id);
        Ok(id)
    }

    pub fn into_labels(self) -> Vec<String> {
        self.labels
    }
}

/// Intern labels from an exact SHA-256 map and return entries sorted ascending by digest
/// for zero-copy binary search inside `.vdecn` / `.adecn` / `.vddecn` containers.
pub fn intern_and_sort_sha256(
    exact_map: &HashMap<[u8; 32], String>,
    interner: &mut LabelInterner,
) -> Result<Vec<ExactSha256Entry>> {
    let mut entries = Vec::with_capacity(exact_map.len());
    for (&digest, label) in exact_map {
        entries.push(ExactSha256Entry {
            digest,
            label_id: interner.intern(label)?,
        });
    }
    entries.sort_unstable_by_key(|entry| entry.digest);
    Ok(entries)
}
