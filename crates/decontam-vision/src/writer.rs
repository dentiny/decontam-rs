use std::io::Write;
use std::path::Path;

use decontam_core::{write_atomic_container, Result};

use crate::format::{VisionFormat, VisionIndexHeader, VisionIndexMetadata};

/// Prepared payload slices ready for atomic `.vdecn` serialization.
pub(crate) struct VisionWritePayload<'a> {
    pub embedding_dim: u32,
    pub eval_image_count: u64,
    pub exact_sorted: &'a [([u8; 32], u32)],
    pub phash_entries: &'a [(u64, u32)],
    pub vector_data: &'a [f32],
    pub vector_label_ids: &'a [u32],
    pub labels: Vec<String>,
}

/// Atomically serialize a `.vdecn` vision index via [`write_atomic_container`].
pub(crate) fn write_vdecn_file(path: &Path, payload: VisionWritePayload<'_>) -> Result<()> {
    let metadata = VisionIndexMetadata {
        labels: payload.labels,
        eval_image_count: payload.eval_image_count,
    };
    let header = VisionIndexHeader {
        embedding_dim: payload.embedding_dim,
        exact_count: payload.exact_sorted.len() as u64,
        phash_count: payload.phash_entries.len() as u64,
        vector_count: payload.vector_label_ids.len() as u64,
    };

    write_atomic_container::<VisionFormat>(path, &header, &metadata, |w| {
        for (digest, _) in payload.exact_sorted {
            w.write_all(digest)?;
        }
        for &(_, label_id) in payload.exact_sorted {
            w.write_all(&label_id.to_le_bytes())?;
        }
        for &(hash, _) in payload.phash_entries {
            w.write_all(&hash.to_le_bytes())?;
        }
        for &(_, label_id) in payload.phash_entries {
            w.write_all(&label_id.to_le_bytes())?;
        }
        for &val in payload.vector_data {
            w.write_all(&val.to_le_bytes())?;
        }
        for &label_id in payload.vector_label_ids {
            w.write_all(&label_id.to_le_bytes())?;
        }
        Ok(())
    })
}
