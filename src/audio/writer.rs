use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::audio::format::{AudioIndexHeader, AudioIndexMetadata};
use crate::error::{DecontamError, Result};

static AUDIO_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// One sorted exact SHA-256 entry paired with its interned label ID.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ExactWriteEntry {
    pub digest: [u8; 32],
    pub label_id: u32,
}

/// One acoustic clip's frame slice paired with its interned label ID.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ClipWriteEntry<'a> {
    pub fingerprints: &'a [u32],
    pub label_id: u32,
}

/// Prepared audio payload slices ready for atomic `.adecn` serialization.
pub(crate) struct AudioWritePayload<'a> {
    pub embedding_dim: u32,
    pub eval_audio_count: u64,
    pub exact_sorted: &'a [ExactWriteEntry],
    pub clips: &'a [ClipWriteEntry<'a>],
    pub vector_data: &'a [f32],
    pub vector_label_ids: &'a [u32],
    pub labels: Vec<String>,
}

/// Atomically serialize an `.adecn` audio index via temp-file + `sync_all` + `rename`.
///
/// Layout:
/// 1. 64-byte [`AudioIndexHeader`]
/// 2. Sorted 32-byte SHA-256 digests (`exact_count * 32`) + `u32` label IDs (`exact_count * 4`)
/// 3. Acoustic clip descriptors (`clip_count * 16`: `fp_offset: u64`, `fp_len: u32`, `label_id: u32`)
///    + flat `u32` sub-fingerprint frames (`total_fp_frames * 4`)
/// 4. Row-major L2-normalized `f32` vectors (`vector_count * dim * 4`) + `u32` label IDs (`vector_count * 4`)
/// 5. 4-byte `meta_len` + UTF-8 JSON [`AudioIndexMetadata`]
pub(crate) fn write_adecn_file(path: &Path, payload: AudioWritePayload<'_>) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|source| DecontamError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
    }

    let mut total_fp_frames = 0u64;
    for clip in payload.clips {
        let len_u32 = u32::try_from(clip.fingerprints.len()).map_err(|_| {
            DecontamError::InvalidConfig("single audio clip exceeds u32::MAX frames".to_owned())
        })?;
        total_fp_frames = total_fp_frames.checked_add(len_u32 as u64).ok_or_else(|| {
            DecontamError::InvalidConfig("total audio fingerprint frames overflow u64".to_owned())
        })?;
    }

    let metadata = AudioIndexMetadata {
        labels: payload.labels,
        eval_audio_count: payload.eval_audio_count,
    };
    let meta_json = serde_json::to_vec(&metadata)?;
    let meta_len = u32::try_from(meta_json.len()).map_err(|_| {
        DecontamError::InvalidConfig("audio metadata trailer exceeds u32::MAX bytes".to_owned())
    })?;

    let header = AudioIndexHeader {
        embedding_dim: payload.embedding_dim,
        exact_count: payload.exact_sorted.len() as u64,
        clip_count: payload.clips.len() as u64,
        total_fp_frames,
        vector_count: payload.vector_label_ids.len() as u64,
    };

    let seq = AUDIO_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = path.with_extension(format!("adecn.tmp.{}.{seq}", std::process::id()));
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
        for entry in payload.exact_sorted {
            w.write_all(&entry.digest).map_err(write_err)?;
        }
        for entry in payload.exact_sorted {
            w.write_all(&entry.label_id.to_le_bytes())
                .map_err(write_err)?;
        }

        // 2. Acoustic clip descriptors + flat u32 frames
        let mut cur_offset = 0u64;
        for clip in payload.clips {
            let len = clip.fingerprints.len() as u32;
            w.write_all(&cur_offset.to_le_bytes()).map_err(write_err)?;
            w.write_all(&len.to_le_bytes()).map_err(write_err)?;
            w.write_all(&clip.label_id.to_le_bytes())
                .map_err(write_err)?;
            cur_offset += len as u64;
        }
        for clip in payload.clips {
            for &fp in clip.fingerprints {
                w.write_all(&fp.to_le_bytes()).map_err(write_err)?;
            }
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
