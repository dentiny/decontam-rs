use std::collections::HashMap;

use crate::error::{DecontamError, Result};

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
