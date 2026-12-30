use std::io::Write;
use std::path::Path;

use decontam_core::{write_atomic_container, DecontamError, Result};

use crate::format::{AudioFormat, AudioIndexHeader, AudioIndexMetadata};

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

/// Atomically serialize an `.adecn` audio index via [`write_atomic_container`].
pub(crate) fn write_adecn_file(path: &Path, payload: AudioWritePayload<'_>) -> Result<()> {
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
    let header = AudioIndexHeader {
        embedding_dim: payload.embedding_dim,
        exact_count: payload.exact_sorted.len() as u64,
        clip_count: payload.clips.len() as u64,
        total_fp_frames,
        vector_count: payload.vector_label_ids.len() as u64,
    };

    write_atomic_container::<AudioFormat>(path, &header, &metadata, |w| {
        for entry in payload.exact_sorted {
            w.write_all(&entry.digest)?;
        }
        for entry in payload.exact_sorted {
            w.write_all(&entry.label_id.to_le_bytes())?;
        }
        let mut cur_offset = 0u64;
        for clip in payload.clips {
            let len = clip.fingerprints.len() as u32;
            w.write_all(&cur_offset.to_le_bytes())?;
            w.write_all(&len.to_le_bytes())?;
            w.write_all(&clip.label_id.to_le_bytes())?;
            cur_offset += len as u64;
        }
        for clip in payload.clips {
            for &fp in clip.fingerprints {
                w.write_all(&fp.to_le_bytes())?;
            }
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
