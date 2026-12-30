use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::format::{VisionIndexHeader, VisionIndexMetadata};
use decontam_core::{DecontamError, Result};

static VISION_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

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

/// Atomically serialize a `.vdecn` vision index via temp-file + `sync_all` + `rename`.
///
/// Layout:
/// 1. 64-byte [`VisionIndexHeader`]
/// 2. Sorted 32-byte SHA-256 digests (`exact_count * 32`) + `u32` label IDs (`exact_count * 4`)
/// 3. `u64` pHashes (`phash_count * 8`) + `u32` label IDs (`phash_count * 4`)
/// 4. Row-major L2-normalized `f32` vectors (`vector_count * dim * 4`) + `u32` label IDs (`vector_count * 4`)
/// 5. 4-byte `meta_len` + UTF-8 JSON [`VisionIndexMetadata`]
pub(crate) fn write_vdecn_file(path: &Path, payload: VisionWritePayload<'_>) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|source| DecontamError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
    }

    let metadata = VisionIndexMetadata {
        labels: payload.labels,
        eval_image_count: payload.eval_image_count,
    };
    let meta_json = serde_json::to_vec(&metadata)?;
    let meta_len = u32::try_from(meta_json.len()).map_err(|_| {
        DecontamError::InvalidConfig("vision metadata trailer exceeds u32::MAX bytes".to_owned())
    })?;

    let header = VisionIndexHeader {
        embedding_dim: payload.embedding_dim,
        exact_count: payload.exact_sorted.len() as u64,
        phash_count: payload.phash_entries.len() as u64,
        vector_count: payload.vector_label_ids.len() as u64,
    };

    let seq = VISION_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = path.with_extension(format!("vdecn.tmp.{}.{seq}", std::process::id()));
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

        // 1. Exact SHA-256 digests + label IDs
        for (digest, _) in payload.exact_sorted {
            w.write_all(digest).map_err(write_err)?;
        }
        for &(_, label_id) in payload.exact_sorted {
            w.write_all(&label_id.to_le_bytes()).map_err(write_err)?;
        }

        // 2. pHash-64 + label IDs
        for &(hash, _) in payload.phash_entries {
            w.write_all(&hash.to_le_bytes()).map_err(write_err)?;
        }
        for &(_, label_id) in payload.phash_entries {
            w.write_all(&label_id.to_le_bytes()).map_err(write_err)?;
        }

        // 3. L2-normalized f32 vectors + label IDs
        for &val in payload.vector_data {
            w.write_all(&val.to_le_bytes()).map_err(write_err)?;
        }
        for &label_id in payload.vector_label_ids {
            w.write_all(&label_id.to_le_bytes()).map_err(write_err)?;
        }

        // 4. Metadata trailer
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
