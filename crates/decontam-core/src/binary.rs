use std::io::{self, Write};
use std::ops::Range;
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::error::{DecontamError, Result};
use crate::intern::ExactSha256Entry;

/// Compute the 32-byte SHA-256 digest of a raw byte slice.
pub fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Encode bytes as a lowercase hexadecimal string.
pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Zero-copy binary search over a sorted slice of contiguous 32-byte SHA-256 digests,
/// returning the matched entry index.
#[inline]
pub fn binary_search_sha256(section: &[u8], target: &[u8; 32]) -> Option<usize> {
    let count = section.len() / 32;
    if count == 0 {
        return None;
    }
    let mut lo = 0usize;
    let mut hi = count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let off = mid * 32;
        let entry = &section[off..off + 32];
        match entry.cmp(&target[..]) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => return Some(mid),
        }
    }
    None
}

/// Alignment-safe, zero-copy dot product between a query unit vector `&[f32]`
/// and a little-endian `f32` row mapped directly inside an `mmap` slice.
///
/// Uses 8 independent accumulators (`chunks_exact(8)` / `32` bytes per step) to break
/// the floating-point FMA latency chain and enable LLVM NEON / AVX2 auto-vectorization
/// in 100% safe Rust.
#[inline]
pub fn dot_product_le_f32(query: &[f32], row_le_bytes: &[u8]) -> f32 {
    let mut acc = [0.0f32; 8];
    let q_chunks = query.chunks_exact(8);
    let b_chunks = row_le_bytes.chunks_exact(32);
    let q_rem = q_chunks.remainder();
    let b_rem = b_chunks.remainder();

    for (qc, bc) in q_chunks.zip(b_chunks) {
        acc[0] += qc[0] * f32::from_le_bytes([bc[0], bc[1], bc[2], bc[3]]);
        acc[1] += qc[1] * f32::from_le_bytes([bc[4], bc[5], bc[6], bc[7]]);
        acc[2] += qc[2] * f32::from_le_bytes([bc[8], bc[9], bc[10], bc[11]]);
        acc[3] += qc[3] * f32::from_le_bytes([bc[12], bc[13], bc[14], bc[15]]);
        acc[4] += qc[4] * f32::from_le_bytes([bc[16], bc[17], bc[18], bc[19]]);
        acc[5] += qc[5] * f32::from_le_bytes([bc[20], bc[21], bc[22], bc[23]]);
        acc[6] += qc[6] * f32::from_le_bytes([bc[24], bc[25], bc[26], bc[27]]);
        acc[7] += qc[7] * f32::from_le_bytes([bc[28], bc[29], bc[30], bc[31]]);
    }

    let mut tail = 0.0f32;
    for (&q, b) in q_rem.iter().zip(b_rem.chunks_exact(4)) {
        tail += q * f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    }

    (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]) + tail
}

/// Alignment-safe read of the `idx`-th little-endian `u32` from a byte slice.
#[inline]
pub fn read_le_u32(section: &[u8], idx: usize) -> u32 {
    let off = idx * 4;
    u32::from_le_bytes([
        section[off],
        section[off + 1],
        section[off + 2],
        section[off + 3],
    ])
}

/// Alignment-safe read of the `idx`-th little-endian `u64` from a byte slice.
#[inline]
pub fn read_le_u64(section: &[u8], idx: usize) -> u64 {
    let off = idx * 8;
    u64::from_le_bytes([
        section[off],
        section[off + 1],
        section[off + 2],
        section[off + 3],
        section[off + 4],
        section[off + 5],
        section[off + 6],
        section[off + 7],
    ])
}

/// Write a sorted exact SHA-256 section (all 32-byte digests followed by all 4-byte `u32` label IDs).
pub fn write_exact_sha256_section(
    w: &mut impl Write,
    entries: &[ExactSha256Entry],
) -> io::Result<()> {
    for entry in entries {
        w.write_all(&entry.digest)?;
    }
    for entry in entries {
        w.write_all(&entry.label_id.to_le_bytes())?;
    }
    Ok(())
}

/// Fail-closed validation verifying that every `u32` label ID stored in `bytes[range]`
/// is strictly less than `num_labels`.
pub fn validate_label_id_section(
    bytes: &[u8],
    range: &Range<usize>,
    sec_name: &str,
    num_labels: usize,
    path: &Path,
) -> Result<()> {
    let sec = &bytes[range.clone()];
    for i in 0..(sec.len() / 4) {
        let lid = read_le_u32(sec, i) as usize;
        if lid >= num_labels {
            return Err(DecontamError::InvalidIndex {
                path: path.to_path_buf(),
                reason: format!(
                    "{sec_name}[{i}] label_id {lid} out of bounds (labels.len() = {num_labels})"
                ),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_search_sha256_and_le_f32_dot_product() {
        let mut a = [0u8; 32];
        a[0] = 0x10;
        let mut b = [0u8; 32];
        b[0] = 0x50;
        let mut c = [0u8; 32];
        c[0] = 0xf0;
        let mut buf = Vec::new();
        buf.extend_from_slice(&a);
        buf.extend_from_slice(&b);
        buf.extend_from_slice(&c);

        assert_eq!(binary_search_sha256(&buf, &a), Some(0));
        assert_eq!(binary_search_sha256(&buf, &b), Some(1));
        assert_eq!(binary_search_sha256(&buf, &c), Some(2));
        assert_eq!(binary_search_sha256(&buf, &[0x20u8; 32]), None);

        let mut row_bytes = Vec::new();
        for v in [0.6f32, 0.8f32] {
            row_bytes.extend_from_slice(&v.to_le_bytes());
        }
        assert!((dot_product_le_f32(&[0.6, 0.8], &row_bytes) - 1.0).abs() < 1e-6);

        // Verify 8-wide unrolled path + tail across multiple dimensions
        for dim in [1usize, 7, 8, 13, 64, 515] {
            let q: Vec<f32> = (0..dim).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
            let v: Vec<f32> = (0..dim).map(|i| ((i % 13) as f32 - 6.0) * 0.07).collect();
            let mut vb = Vec::with_capacity(dim * 4);
            for &x in &v {
                vb.extend_from_slice(&x.to_le_bytes());
            }
            let expected: f32 = q.iter().zip(&v).map(|(&a, &b)| a * b).sum();
            let got = dot_product_le_f32(&q, &vb);
            assert!(
                (got - expected).abs() < 1e-4,
                "dim={dim}: {got} vs {expected}"
            );
        }
    }
}
