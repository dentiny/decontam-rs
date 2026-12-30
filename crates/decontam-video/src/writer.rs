use std::io::Write;
use std::path::Path;

use decontam_core::{write_atomic_container, Result};

use crate::format::{VideoFormat, VideoIndexHeader, VideoIndexMetadata};

/// One sorted exact video SHA-256 digest paired with its interned label ID.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VideoExactWriteEntry {
    pub digest: [u8; 32],
    pub label_id: u32,
}

/// Atomically serialize a `video.vddecn` container via [`write_atomic_container`].
pub(crate) fn write_vddecn_file(
    path: &Path,
    exact_sorted: &[VideoExactWriteEntry],
    metadata: &VideoIndexMetadata,
) -> Result<()> {
    let header = VideoIndexHeader {
        exact_count: exact_sorted.len() as u64,
    };

    write_atomic_container::<VideoFormat>(path, &header, metadata, |w| {
        for entry in exact_sorted {
            w.write_all(&entry.digest)?;
        }
        for entry in exact_sorted {
            w.write_all(&entry.label_id.to_le_bytes())?;
        }
        Ok(())
    })
}
