use sha2::{Digest, Sha256};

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
#[inline]
pub fn dot_product_le_f32(query: &[f32], row_le_bytes: &[u8]) -> f32 {
    query
        .iter()
        .zip(row_le_bytes.chunks_exact(4))
        .map(|(&q, b)| q * f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .sum()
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
    }
}
