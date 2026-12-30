use std::io::Write;
use std::path::Path;

use decontam_core::{write_atomic_container, Result};

use crate::format::{IndexHeader, IndexMetadata, TextFormat};

/// Atomically serialize a `.decn` binary index file via [`write_atomic_container`].
pub(crate) fn write_decn_file(
    path: &Path,
    header: &IndexHeader,
    u64_sections: [&[u64]; 5],
    metadata: &IndexMetadata,
) -> Result<()> {
    write_atomic_container::<TextFormat>(path, header, metadata, |w| {
        for slice in u64_sections {
            for &h in slice {
                w.write_all(&h.to_le_bytes())?;
            }
        }
        Ok(())
    })
}
