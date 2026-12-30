use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use memmap2::{Mmap, MmapOptions};
use serde::de::DeserializeOwned;
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::binary::hex_encode;
use crate::error::{DecontamError, Result};

/// Fixed 64-byte header size shared by all `.decn` / `.vdecn` / `.adecn` containers (8-byte aligned).
pub const CONTAINER_HEADER_SIZE: usize = 64;

static CONTAINER_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Format specification trait implemented by each modality's binary container
/// (`.decn` for text, `.vdecn` for vision, `.adecn` for audio).
///
/// Implementing this trait lets a modality reuse [`write_atomic_container`] for
/// atomic serialization and [`MappedContainer`] for fail-closed, read-only `mmap`
/// loading without duplicating header/trailer framing or `unsafe` `mmap` code.
pub trait IndexFormat {
    /// Fixed-size parsed header struct encoded in the first 64 bytes of the container.
    type Header;

    /// JSON-serialized metadata trailer stored after the binary payload at the end of the file.
    type Metadata: Serialize + DeserializeOwned;

    /// Temporary extension prefix used during atomic temp-file + rename writes (e.g. `"decn"`).
    const TMP_EXTENSION: &'static str;

    /// Serialize `header` into its fixed 64-byte little-endian binary representation.
    fn encode_header(header: &Self::Header) -> [u8; CONTAINER_HEADER_SIZE];

    /// Parse and validate the 64-byte header from `bytes`, failing closed on bad magic or invalid fields.
    fn decode_header(bytes: &[u8], path: &Path) -> Result<Self::Header>;

    /// Compute the exact byte length of the binary payload between the 64-byte header
    /// and the 4-byte `meta_len` trailer, returning `None` on arithmetic overflow.
    fn payload_byte_len(header: &Self::Header) -> Option<u64>;
}

/// Common read-only `mmap` index reader interface implemented by modality readers
/// (`DecnReader`, `VdecnReader`, and `AdecnReader`).
///
/// All implementations open files fail-closed (validating magic, exact byte length,
/// and metadata integrity) and share read-only memory across processes via OS Page Cache.
pub trait MmapIndexReader: Sized {
    /// Parsed fixed-size container header type.
    type Header;

    /// Parsed JSON metadata trailer type.
    type Metadata;

    /// Open and strictly validate an index file via read-only `mmap`.
    fn open(path: impl AsRef<Path>) -> Result<Self>;

    /// Return the parsed container header.
    fn header(&self) -> &Self::Header;

    /// Return the parsed container metadata trailer.
    fn metadata(&self) -> &Self::Metadata;

    /// Return the cached lowercase hex `SHA-256` digest of the mapped container file for audit receipts.
    fn sha256_hex(&self) -> &str;
}

/// Atomically serialize any [`IndexFormat`] container via temp-file + `sync_all` + `rename`.
///
/// Layout:
/// 1. 64-byte header (`F::encode_header`)
/// 2. Modality-specific binary payload emitted by `write_payload`
/// 3. 4-byte little-endian `meta_len` + UTF-8 JSON `metadata`
pub fn write_atomic_container<F: IndexFormat>(
    path: &Path,
    header: &F::Header,
    metadata: &F::Metadata,
    write_payload: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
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

    let seq = CONTAINER_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = path.with_extension(format!(
        "{}.tmp.{}.{seq}",
        F::TMP_EXTENSION,
        std::process::id()
    ));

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

        w.write_all(&F::encode_header(header)).map_err(write_err)?;
        write_payload(&mut w).map_err(write_err)?;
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

/// Fail-closed, read-only `mmap` container shared across all modalities.
///
/// This is the **single `unsafe` `mmap` call site** in the entire workspace.
#[derive(Debug)]
pub struct MappedContainer<F: IndexFormat> {
    mmap: Mmap,
    header: F::Header,
    metadata: F::Metadata,
    payload_len: usize,
    sha256_hex: String,
}

impl<F: IndexFormat> MappedContainer<F> {
    /// Open and strictly validate a container file via read-only `mmap` (fail-closed).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|source| DecontamError::Io {
            path: path.to_path_buf(),
            source,
        })?;

        // SAFETY: All container files are opened read-only and published atomically via
        // `write_atomic_container` (temp-file + rename), so readers never see partial writes.
        let mmap = unsafe {
            MmapOptions::new()
                .map(&file)
                .map_err(|source| DecontamError::Io {
                    path: path.to_path_buf(),
                    source,
                })?
        };

        let bytes = &mmap[..];
        let header = F::decode_header(bytes, path)?;

        let payload_u64 =
            F::payload_byte_len(&header).ok_or_else(|| DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: "header payload byte length overflows u64".to_owned(),
            })?;
        let payload_len =
            usize::try_from(payload_u64).map_err(|_| DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: "payload byte length exceeds platform usize".to_owned(),
            })?;
        let meta_len_off = CONTAINER_HEADER_SIZE
            .checked_add(payload_len)
            .ok_or_else(|| DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: "metadata offset overflows usize".to_owned(),
            })?;
        let meta_json_start =
            meta_len_off
                .checked_add(4)
                .ok_or_else(|| DecontamError::InvalidIndex {
                    path: path.to_path_buf(),
                    reason: "metadata start overflows usize".to_owned(),
                })?;

        if bytes.len() < meta_json_start {
            return Err(DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: format!(
                    "truncated file: got {} bytes, need at least {meta_json_start}",
                    bytes.len()
                ),
            });
        }

        let meta_len = u32::from_le_bytes(
            bytes[meta_len_off..meta_json_start]
                .try_into()
                .expect("4-byte slice"),
        ) as usize;
        let expected_size =
            meta_json_start
                .checked_add(meta_len)
                .ok_or_else(|| DecontamError::InvalidIndex {
                    path: path.to_path_buf(),
                    reason: "metadata length overflows usize".to_owned(),
                })?;
        if bytes.len() != expected_size {
            return Err(DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: format!(
                    "file size mismatch: got {} bytes, expected {expected_size}",
                    bytes.len()
                ),
            });
        }

        let metadata: F::Metadata = serde_json::from_slice(&bytes[meta_json_start..expected_size])
            .map_err(|err| DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: format!("invalid metadata JSON trailer: {err}"),
            })?;

        let digest = Sha256::digest(bytes);
        let sha256_hex = hex_encode(&digest);

        Ok(Self {
            mmap,
            header,
            metadata,
            payload_len,
            sha256_hex,
        })
    }

    /// Entire mapped container bytes (starting at offset 0).
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.mmap[..]
    }

    /// Mapped binary payload bytes (`[CONTAINER_HEADER_SIZE .. CONTAINER_HEADER_SIZE + payload_len]`).
    #[inline]
    pub fn payload(&self) -> &[u8] {
        &self.mmap[CONTAINER_HEADER_SIZE..CONTAINER_HEADER_SIZE + self.payload_len]
    }

    #[inline]
    pub fn header(&self) -> &F::Header {
        &self.header
    }

    #[inline]
    pub fn metadata(&self) -> &F::Metadata {
        &self.metadata
    }

    #[inline]
    pub fn sha256_hex(&self) -> &str {
        &self.sha256_hex
    }
}

#[cfg(test)]
mod tests {
    use serde::{Deserialize, Serialize};
    use tempfile::tempdir;

    use super::*;

    struct DummyFormat;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct DummyHeader {
        payload_len: u64,
    }

    #[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
    struct DummyMeta {
        tag: String,
    }

    impl IndexFormat for DummyFormat {
        type Header = DummyHeader;
        type Metadata = DummyMeta;
        const TMP_EXTENSION: &'static str = "dummy";

        fn encode_header(h: &Self::Header) -> [u8; CONTAINER_HEADER_SIZE] {
            let mut buf = [0u8; CONTAINER_HEADER_SIZE];
            buf[0..8].copy_from_slice(b"DUMMY001");
            buf[8..16].copy_from_slice(&h.payload_len.to_le_bytes());
            buf
        }

        fn decode_header(bytes: &[u8], path: &Path) -> Result<Self::Header> {
            if bytes.len() < CONTAINER_HEADER_SIZE || &bytes[0..8] != b"DUMMY001" {
                return Err(DecontamError::InvalidIndex {
                    path: path.to_path_buf(),
                    reason: "invalid dummy header".to_owned(),
                });
            }
            let payload_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
            Ok(DummyHeader { payload_len })
        }

        fn payload_byte_len(h: &Self::Header) -> Option<u64> {
            Some(h.payload_len)
        }
    }

    #[test]
    fn atomic_container_write_and_fail_closed_mmap_roundtrip() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("test.dummy");
        let hdr = DummyHeader { payload_len: 4 };
        let meta = DummyMeta {
            tag: "ok".to_owned(),
        };

        write_atomic_container::<DummyFormat>(&path, &hdr, &meta, |w| w.write_all(b"ABCD"))
            .unwrap();

        let mapped = MappedContainer::<DummyFormat>::open(&path).unwrap();
        assert_eq!(mapped.header(), &hdr);
        assert_eq!(mapped.metadata(), &meta);
        assert_eq!(mapped.payload(), b"ABCD");
        assert_eq!(mapped.sha256_hex().len(), 64);

        // Trailing garbage rejected fail-closed
        let mut raw = std::fs::read(&path).unwrap();
        raw.push(0xff);
        let bad_path = dir.path().join("bad.dummy");
        std::fs::write(&bad_path, &raw).unwrap();
        assert!(matches!(
            MappedContainer::<DummyFormat>::open(&bad_path),
            Err(DecontamError::InvalidIndex { .. })
        ));
    }
}
