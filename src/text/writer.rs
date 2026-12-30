use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{DecontamError, Result};
use crate::text::format::{IndexHeader, IndexMetadata};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Atomically serialize a `.decn` binary index file via temp-file + `sync_all` + `rename`.
///
/// Layout (defined by [`crate::text::format`]):
/// 1. 64-byte [`IndexHeader`]
/// 2. Five sorted little-endian `u64` sections (`ngram`, `wrapped`, `short_prefix3`, `short_full`, `url`)
/// 3. 4-byte little-endian `meta_len` + UTF-8 JSON [`IndexMetadata`]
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
