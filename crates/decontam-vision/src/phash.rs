use std::collections::HashMap;
use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use decontam_core::{read_le_u64, DecontamError, Result};

const DCT_SIZE: usize = 32;
const LOW_FREQ_SIZE: usize = 8;

/// Hamming distance between two 64-bit perceptual hashes (compiles to a single `POPCNT` instruction).
#[inline]
pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Compute a 64-bit DCT perceptual hash (`pHash-64`) from an 8-bit grayscale image.
///
/// Pipeline:
/// 1. Bilinear resize of `(width x height)` grayscale pixels to `32 x 32`
/// 2. Separable 2D DCT-II (rows then columns)
/// 3. Take the top-left `8 x 8` low-frequency coefficients (excluding DC `[0][0]`)
/// 4. Compare each coefficient against the median to pack 64 bits into a `u64`
pub fn compute_dct_phash64(gray: &[u8], width: usize, height: usize) -> Result<u64> {
    if width == 0 || height == 0 {
        return Err(DecontamError::InvalidConfig(
            "image width and height must be >= 1".to_owned(),
        ));
    }
    let expected = width.checked_mul(height).ok_or_else(|| {
        DecontamError::InvalidConfig("image dimensions overflow usize".to_owned())
    })?;
    if gray.len() != expected {
        return Err(DecontamError::InvalidConfig(format!(
            "grayscale pixel buffer length mismatch: got {}, expected {} ({width}x{height})",
            gray.len(),
            expected
        )));
    }

    let small = resize_gray_bilinear_32x32(gray, width, height);
    let dct = dct2_32x32(&small);

    // Collect the 63 AC low-frequency coefficients (excluding DC at [0][0]) to compute median.
    let mut ac = [0.0f64; LOW_FREQ_SIZE * LOW_FREQ_SIZE - 1];
    let mut k = 0usize;
    for (row, dct_row) in dct.iter().enumerate() {
        for (col, &val) in dct_row.iter().enumerate() {
            if row == 0 && col == 0 {
                continue;
            }
            ac[k] = val;
            k += 1;
        }
    }
    ac.sort_by(|a, b| a.total_cmp(b));
    let median = ac[ac.len() / 2];

    let mut hash = 0u64;
    for (row, dct_row) in dct.iter().enumerate() {
        for (col, &val) in dct_row.iter().enumerate() {
            let bit_idx = row * LOW_FREQ_SIZE + col;
            // Bit 0 corresponds to DC; keep it 0 so brightness offsets don't flip bit 0.
            if bit_idx > 0 && val > median {
                hash |= 1u64 << bit_idx;
            }
        }
    }
    Ok(hash)
}

fn resize_gray_bilinear_32x32(
    gray: &[u8],
    width: usize,
    height: usize,
) -> [[f64; DCT_SIZE]; DCT_SIZE] {
    let mut out = [[0.0f64; DCT_SIZE]; DCT_SIZE];
    let scale_x = width as f64 / DCT_SIZE as f64;
    let scale_y = height as f64 / DCT_SIZE as f64;

    for (dst_y, row) in out.iter_mut().enumerate() {
        let src_y = ((dst_y as f64 + 0.5) * scale_y - 0.5).clamp(0.0, (height - 1) as f64);
        let y0 = src_y.floor() as usize;
        let y1 = (y0 + 1).min(height - 1);
        let wy = src_y - y0 as f64;

        for (dst_x, cell) in row.iter_mut().enumerate() {
            let src_x = ((dst_x as f64 + 0.5) * scale_x - 0.5).clamp(0.0, (width - 1) as f64);
            let x0 = src_x.floor() as usize;
            let x1 = (x0 + 1).min(width - 1);
            let wx = src_x - x0 as f64;

            let p00 = gray[y0 * width + x0] as f64;
            let p10 = gray[y0 * width + x1] as f64;
            let p01 = gray[y1 * width + x0] as f64;
            let p11 = gray[y1 * width + x1] as f64;

            let top = p00 + (p10 - p00) * wx;
            let bot = p01 + (p11 - p01) * wx;
            *cell = top + (bot - top) * wy;
        }
    }
    out
}

/// Separable 2D DCT-II on a `32 x 32` matrix, returning the top-left `8 x 8` low-frequency block.
fn dct2_32x32(input: &[[f64; DCT_SIZE]; DCT_SIZE]) -> [[f64; LOW_FREQ_SIZE]; LOW_FREQ_SIZE] {
    let mut cos_table = [[0.0f64; DCT_SIZE]; LOW_FREQ_SIZE];
    for (u, row) in cos_table.iter_mut().enumerate() {
        for (x, cell) in row.iter_mut().enumerate() {
            *cell = (PI * (2 * x + 1) as f64 * u as f64 / (2 * DCT_SIZE) as f64).cos();
        }
    }

    // 1D DCT along rows (only first 8 horizontal frequencies needed)
    let mut temp = [[0.0f64; LOW_FREQ_SIZE]; DCT_SIZE];
    for (y, in_row) in input.iter().enumerate() {
        for (u, cos_row) in cos_table.iter().enumerate() {
            let mut sum = 0.0;
            for (x, &px) in in_row.iter().enumerate() {
                sum += px * cos_row[x];
            }
            temp[y][u] = sum;
        }
    }

    // 1D DCT along columns for the top-left 8x8 low-frequency block
    let mut out = [[0.0f64; LOW_FREQ_SIZE]; LOW_FREQ_SIZE];
    for (v, cos_row) in cos_table.iter().enumerate() {
        for (u, cell) in out[v].iter_mut().enumerate() {
            let mut sum = 0.0;
            for (y, temp_row) in temp.iter().enumerate() {
                sum += temp_row[u] * cos_row[y];
            }
            *cell = sum;
        }
    }
    out
}

/// Result returned when a query pHash matches an indexed benchmark image.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhashMatch {
    pub label: String,
    pub matched_hash: u64,
    pub hamming_distance: u32,
}

/// Fast 64-bit perceptual hash index supporting exact and near-duplicate Hamming search.
///
/// Uses **4-band 16-bit Multi-Index Hashing (MIH)** for `max_hamming_distance <= 3`:
/// by the pigeonhole principle, two 64-bit hashes differing in at most 3 bits must share
/// at least one identical 16-bit band, turning search into 4 hash-table probes.
/// For `max_hamming_distance >= 4`, scans the contiguous `hashes: Vec<u64>` directly with `POPCNT`.
#[derive(Debug, Default, Clone)]
pub struct PhashIndex {
    hashes: Vec<u64>,
    labels: Vec<String>,
    bands: [HashMap<u16, Vec<usize>>; 4],
}

impl PhashIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of indexed benchmark pHashes.
    #[inline]
    pub fn len(&self) -> usize {
        self.hashes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.hashes.is_empty()
    }

    pub(crate) fn entries(&self) -> impl Iterator<Item = (u64, &str)> {
        self.hashes
            .iter()
            .zip(self.labels.iter())
            .map(|(&h, l)| (h, l.as_str()))
    }

    /// Insert one benchmark image pHash and its benchmark/source label.
    pub fn insert(&mut self, hash: u64, label: impl Into<String>) {
        let idx = self.hashes.len();
        self.hashes.push(hash);
        self.labels.push(label.into());
        for (band_i, band_map) in self.bands.iter_mut().enumerate() {
            let key = ((hash >> (band_i * 16)) & 0xffff) as u16;
            band_map.entry(key).or_default().push(idx);
        }
    }

    /// Find the closest indexed benchmark pHash within `max_hamming_distance`.
    pub fn query(&self, query_hash: u64, max_hamming_distance: u32) -> Option<PhashMatch> {
        if self.hashes.is_empty() {
            return None;
        }
        if max_hamming_distance <= 3 {
            self.query_mih(query_hash, max_hamming_distance)
        } else {
            self.query_linear(query_hash, max_hamming_distance)
        }
    }

    fn query_mih(&self, query_hash: u64, max_hamming_distance: u32) -> Option<PhashMatch> {
        let mut best: Option<(usize, u32)> = None;
        for (band_i, band_map) in self.bands.iter().enumerate() {
            let key = ((query_hash >> (band_i * 16)) & 0xffff) as u16;
            let Some(candidates) = band_map.get(&key) else {
                continue;
            };
            for &idx in candidates {
                let d = hamming_distance(query_hash, self.hashes[idx]);
                if d <= max_hamming_distance && best.is_none_or(|(_, bd)| d < bd) {
                    best = Some((idx, d));
                    if d == 0 {
                        return Some(PhashMatch {
                            label: self.labels[idx].clone(),
                            matched_hash: self.hashes[idx],
                            hamming_distance: 0,
                        });
                    }
                }
            }
        }
        best.map(|(idx, d)| PhashMatch {
            label: self.labels[idx].clone(),
            matched_hash: self.hashes[idx],
            hamming_distance: d,
        })
    }

    fn query_linear(&self, query_hash: u64, max_hamming_distance: u32) -> Option<PhashMatch> {
        let mut best: Option<(usize, u32)> = None;
        for (idx, &h) in self.hashes.iter().enumerate() {
            let d = hamming_distance(query_hash, h);
            if d <= max_hamming_distance && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((idx, d));
                if d == 0 {
                    break;
                }
            }
        }
        best.map(|(idx, d)| PhashMatch {
            label: self.labels[idx].clone(),
            matched_hash: self.hashes[idx],
            hamming_distance: d,
        })
    }
}

const MIH_BUCKETS: usize = 1 << 16; // 65,536 16-bit buckets per band
const MIN_MIH_ENTRIES: usize = 256;

/// Compact Compressed-Sparse-Row (CSR) 4-band 16-bit Multi-Index Hashing directory
/// built directly over a mapped little-endian `u64` pHash slice.
///
/// Unlike `HashMap<u16, Vec<usize>>`, each band uses just two contiguous `Vec<u32>` arrays
/// (`offsets` of length 65,537 and `indices` of length `N`), eliminating tens of thousands of
/// small heap allocations and providing `O(1)` bucket lookup for `max_hamming_distance <= 3`.
#[derive(Debug, Clone)]
pub struct PhashMihBands {
    bands: [(Vec<u32>, Vec<u32>); 4],
}

impl PhashMihBands {
    /// Build 4 CSR 16-bit MIH bands over a mapped little-endian `u64` pHash section.
    ///
    /// Returns `None` for small sections (`< 256` entries) where a linear `POPCNT` scan
    /// already fits inside L1 cache, or if `count > u32::MAX`.
    pub fn build(hashes_le_bytes: &[u8]) -> Option<Self> {
        let count = hashes_le_bytes.len() / 8;
        if count < MIN_MIH_ENTRIES || count > u32::MAX as usize {
            return None;
        }
        Self::build_unconditional(hashes_le_bytes)
    }

    /// Build 4 CSR 16-bit MIH bands unconditionally (useful for tests & benchmarks).
    pub fn build_unconditional(hashes_le_bytes: &[u8]) -> Option<Self> {
        let count = hashes_le_bytes.len() / 8;
        if count > u32::MAX as usize {
            return None;
        }

        let mut offsets = [
            vec![0u32; MIH_BUCKETS + 1],
            vec![0u32; MIH_BUCKETS + 1],
            vec![0u32; MIH_BUCKETS + 1],
            vec![0u32; MIH_BUCKETS + 1],
        ];

        // Pass 1: count entries per 16-bit bucket in each of the 4 bands
        for i in 0..count {
            let h = read_le_u64(hashes_le_bytes, i);
            for (b, off) in offsets.iter_mut().enumerate() {
                let key = ((h >> (b * 16)) & 0xffff) as usize;
                off[key + 1] += 1;
            }
        }

        // Prefix sums -> bucket start offsets
        for off in &mut offsets {
            let mut acc = 0u32;
            for slot in off.iter_mut() {
                acc += *slot;
                *slot = acc;
            }
        }

        // Pass 2: scatter entry indices into flat CSR arrays
        let mut cursor = [
            offsets[0].clone(),
            offsets[1].clone(),
            offsets[2].clone(),
            offsets[3].clone(),
        ];
        let mut indices = [
            vec![0u32; count],
            vec![0u32; count],
            vec![0u32; count],
            vec![0u32; count],
        ];
        for i in 0..count {
            let h = read_le_u64(hashes_le_bytes, i);
            for b in 0..4 {
                let key = ((h >> (b * 16)) & 0xffff) as usize;
                let dst = cursor[b][key] as usize;
                indices[b][dst] = i as u32;
                cursor[b][key] += 1;
            }
        }

        let [o0, o1, o2, o3] = offsets;
        let [i0, i1, i2, i3] = indices;
        Some(Self {
            bands: [(o0, i0), (o1, i1), (o2, i2), (o3, i3)],
        })
    }

    /// Exact closest-match search for `max_hamming_distance <= 3` directly over `hashes_le_bytes`,
    /// returning `(entry_idx, matched_hash, hamming_distance)`.
    pub fn query(
        &self,
        hashes_le_bytes: &[u8],
        query_hash: u64,
        max_hamming_distance: u32,
    ) -> Option<(usize, u64, u32)> {
        debug_assert!(max_hamming_distance <= 3);
        let mut best: Option<(usize, u64, u32)> = None;
        for (band_i, (offsets, indices)) in self.bands.iter().enumerate() {
            let key = ((query_hash >> (band_i * 16)) & 0xffff) as usize;
            let lo = offsets[key] as usize;
            let hi = offsets[key + 1] as usize;
            for &raw_idx in &indices[lo..hi] {
                let idx = raw_idx as usize;
                let h = read_le_u64(hashes_le_bytes, idx);
                let d = hamming_distance(query_hash, h);
                if d <= max_hamming_distance && best.is_none_or(|(_, _, bd)| d < bd) {
                    best = Some((idx, h, d));
                    if d == 0 {
                        return best;
                    }
                }
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_rich_image(w: usize, h: usize, brightness_shift: i16) -> Vec<u8> {
        let mut img = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let fx = x as f64 / w as f64;
                let fy = y as f64 / h as f64;
                // Rich multi-frequency non-symmetric pattern kept inside [40, 210] so +20 shift doesn't clip.
                let dx = fx - 0.35;
                let dy = fy - 0.42;
                let blob = (-18.0 * (dx * dx + dy * dy)).exp() * 60.0;
                let waves = 28.0 * (fx * 2.3 * PI).sin()
                    + 22.0 * (fy * 3.1 * PI + 0.7).cos()
                    + 18.0 * ((fx + fy) * 4.5 * PI).sin();
                let v = (115.0 + blob + waves).round() as i16;
                img.push((v + brightness_shift).clamp(0, 255) as u8);
            }
        }
        img
    }

    fn synthetic_checker_image(w: usize, h: usize) -> Vec<u8> {
        let mut img = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let cell = ((x / 8) + (y / 8)) % 2;
                img.push(if cell == 0 { 20 } else { 235 });
            }
        }
        img
    }

    #[test]
    fn phash_is_invariant_to_resize_and_brightness_shift() {
        let orig = synthetic_rich_image(64, 64, 0);
        let resized = synthetic_rich_image(96, 96, 0);
        let brighter = synthetic_rich_image(64, 64, 20);
        let unrelated = synthetic_checker_image(64, 64);

        let h_orig = compute_dct_phash64(&orig, 64, 64).unwrap();
        let h_resized = compute_dct_phash64(&resized, 96, 96).unwrap();
        let h_brighter = compute_dct_phash64(&brighter, 64, 64).unwrap();
        let h_unrelated = compute_dct_phash64(&unrelated, 64, 64).unwrap();

        assert_eq!(hamming_distance(h_orig, h_orig), 0);
        assert!(
            hamming_distance(h_orig, h_resized) <= 2,
            "resized distance too large: {}",
            hamming_distance(h_orig, h_resized)
        );
        assert!(
            hamming_distance(h_orig, h_brighter) <= 2,
            "brightness-shifted distance too large: {}",
            hamming_distance(h_orig, h_brighter)
        );
        assert!(
            hamming_distance(h_orig, h_unrelated) >= 16,
            "unrelated image unexpectedly collided: {}",
            hamming_distance(h_orig, h_unrelated)
        );
    }

    #[test]
    fn phash_rejects_invalid_dimensions() {
        assert!(compute_dct_phash64(&[], 0, 10).is_err());
        assert!(compute_dct_phash64(&[0u8; 5], 2, 3).is_err());
    }

    #[test]
    fn mih_and_linear_queries_agree_exactly() {
        let mut idx = PhashIndex::new();
        let target: u64 = 0x1234_5678_9abc_def0;
        idx.insert(0xffff_0000_ffff_0000, "bench_other");
        idx.insert(target, "bench_target");

        // Flip 3 bits spread across 3 different 16-bit bands -> 1 band still matches identically!
        let perturbed_3 = target ^ (1u64 << 1) ^ (1u64 << 20) ^ (1u64 << 40);
        let hit_mih = idx.query(perturbed_3, 3).unwrap();
        assert_eq!(hit_mih.label, "bench_target");
        assert_eq!(hit_mih.hamming_distance, 3);

        // Flip 4 bits (one in every band) -> threshold 3 misses, threshold 4 hits via linear POPCNT.
        let perturbed_4 = perturbed_3 ^ (1u64 << 60);
        assert!(idx.query(perturbed_4, 3).is_none());
        let hit_lin = idx.query(perturbed_4, 4).unwrap();
        assert_eq!(hit_lin.label, "bench_target");
        assert_eq!(hit_lin.hamming_distance, 4);
    }

    #[test]
    fn csr_mih_bands_match_brute_force_on_mapped_bytes() {
        let mut hashes: Vec<u64> = (0..512u64)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect();
        let target: u64 = 0x1234_5678_9abc_def0;
        hashes[300] = target;

        let mut bytes = Vec::with_capacity(hashes.len() * 8);
        for &h in &hashes {
            bytes.extend_from_slice(&h.to_le_bytes());
        }

        let mih = PhashMihBands::build(&bytes).expect("count >= 256");
        let q3 = target ^ (1u64 << 2) ^ (1u64 << 19) ^ (1u64 << 37);
        let hit = mih.query(&bytes, q3, 3).unwrap();
        assert_eq!(hit, (300, target, 3));

        let q4 = q3 ^ (1u64 << 55);
        assert!(mih.query(&bytes, q4, 3).is_none());
    }
}
