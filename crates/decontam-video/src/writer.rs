use std::path::Path;

use decontam_core::{write_atomic_container, write_exact_sha256_section, ExactSha256Entry, Result};

use crate::format::{VideoFormat, VideoIndexHeader, VideoIndexMetadata};

/// Atomically serialize a `video.vddecn` container via [`write_atomic_container`].
pub(crate) fn write_vddecn_file(
    path: &Path,
    exact_sorted: &[ExactSha256Entry],
    metadata: &VideoIndexMetadata,
) -> Result<()> {
    let header = VideoIndexHeader {
        exact_count: exact_sorted.len() as u64,
    };

    write_atomic_container::<VideoFormat>(path, &header, metadata, |w| {
        write_exact_sha256_section(w, exact_sorted)
    })
}
