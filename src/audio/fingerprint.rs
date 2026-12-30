use std::collections::HashMap;
use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::audio::config::AcousticConfig;
use crate::error::{DecontamError, Result};

/// Canonical mono sample rate (16 kHz) used for acoustic fingerprinting.
pub const TARGET_SAMPLE_RATE: u32 = 16_000;
const FFT_SIZE: usize = 512;
const HOP_SIZE: usize = 256;
const NUM_BANDS: usize = 33; // 33 log-spaced bands -> 32 adjacent energy differences -> 1 u32/frame

/// Compute Haitsma-Kalker energy-difference acoustic sub-fingerprints (`Vec<u32>`) from mono PCM samples.
///
/// Pipeline:
/// 1. Linearly resample input mono PCM to `16 kHz` (if `sample_rate != 16_000`)
/// 2. Slice into Hann-windowed overlapping frames (`512` samples = 32 ms, hop `256` = 16 ms)
/// 3. In-place radix-2 Cooley-Tukey FFT -> power spectrum aggregated into `33` log-spaced bands (`300..7500 Hz`)
/// 4. For each consecutive frame pair `(t-1, t)` and band `b in 0..32`, set bit `b` iff
///    `(E[t][b] - E[t][b+1]) - (E[t-1][b] - E[t-1][b+1]) > 0`
///
/// Because every bit compares signed energy differences, the fingerprint is mathematically
/// invariant to uniform volume scaling and resilient to lossy re-encoding and mild noise.
pub fn compute_acoustic_fingerprints(pcm: &[f32], sample_rate: u32) -> Result<Vec<u32>> {
    if sample_rate == 0 {
        return Err(DecontamError::InvalidConfig(
            "audio sample_rate must be >= 1".to_owned(),
        ));
    }
    if pcm.is_empty() {
        return Ok(Vec::new());
    }
    if pcm.iter().any(|v| !v.is_finite()) {
        return Err(DecontamError::InvalidConfig(
            "audio PCM buffer contains non-finite (NaN/Inf) samples".to_owned(),
        ));
    }

    let resampled;
    let signal: &[f32] = if sample_rate == TARGET_SAMPLE_RATE {
        pcm
    } else {
        resampled = resample_linear_mono(pcm, sample_rate, TARGET_SAMPLE_RATE);
        &resampled
    };

    if signal.len() < FFT_SIZE + HOP_SIZE {
        return Ok(Vec::new());
    }

    let hann = hann_window();
    let band_edges = log_band_edges();

    let num_frames = (signal.len() - FFT_SIZE) / HOP_SIZE + 1;
    let mut prev_energies = [0.0f64; NUM_BANDS];
    let mut curr_energies = [0.0f64; NUM_BANDS];
    let mut fingerprints = Vec::with_capacity(num_frames.saturating_sub(1));

    let mut re = [0.0f64; FFT_SIZE];
    let mut im = [0.0f64; FFT_SIZE];

    for frame_idx in 0..num_frames {
        let start = frame_idx * HOP_SIZE;
        for i in 0..FFT_SIZE {
            re[i] = (signal[start + i] as f64) * hann[i];
            im[i] = 0.0;
        }
        fft_radix2(&mut re, &mut im);

        for b in 0..NUM_BANDS {
            let lo = band_edges[b];
            let hi = band_edges[b + 1];
            let mut energy = 0.0;
            for bin in lo..hi {
                energy += re[bin] * re[bin] + im[bin] * im[bin];
            }
            curr_energies[b] = energy;
        }

        if frame_idx > 0 {
            let mut fp = 0u32;
            for b in 0..(NUM_BANDS - 1) {
                let diff = (curr_energies[b] - curr_energies[b + 1])
                    - (prev_energies[b] - prev_energies[b + 1]);
                if diff > 0.0 {
                    fp |= 1u32 << b;
                }
            }
            fingerprints.push(fp);
        }
        prev_energies = curr_energies;
    }

    Ok(fingerprints)
}

/// Linearly resample a mono `f32` waveform from `src_rate` to `dst_rate`.
pub fn resample_linear_mono(pcm: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if pcm.is_empty() || src_rate == dst_rate {
        return pcm.to_vec();
    }
    let out_len = ((pcm.len() as f64) * (dst_rate as f64) / (src_rate as f64)).round() as usize;
    if out_len == 0 {
        return Vec::new();
    }
    let ratio = (src_rate as f64) / (dst_rate as f64);
    let max_idx = pcm.len() - 1;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = (i as f64) * ratio;
        let idx = (src_pos.floor() as usize).min(max_idx);
        let next = (idx + 1).min(max_idx);
        let frac = (src_pos - idx as f64) as f32;
        out.push(pcm[idx] + (pcm[next] - pcm[idx]) * frac);
    }
    out
}

fn hann_window() -> [f64; FFT_SIZE] {
    let mut w = [0.0f64; FFT_SIZE];
    let denom = (FFT_SIZE - 1) as f64;
    for (i, slot) in w.iter_mut().enumerate() {
        *slot = 0.5 * (1.0 - (2.0 * PI * i as f64 / denom).cos());
    }
    w
}

/// Build `NUM_BANDS + 1` strictly increasing FFT bin boundaries spanning `300 Hz .. 7500 Hz`.
fn log_band_edges() -> [usize; NUM_BANDS + 1] {
    let f_min = 300.0f64;
    let f_max = 7500.0f64;
    let bin_hz = (TARGET_SAMPLE_RATE as f64) / (FFT_SIZE as f64);
    let max_bin = FFT_SIZE / 2;

    let mut edges = [0usize; NUM_BANDS + 1];
    let mut prev = 0usize;
    for (i, slot) in edges.iter_mut().enumerate() {
        let freq = f_min * (f_max / f_min).powf(i as f64 / NUM_BANDS as f64);
        let mut bin = (freq / bin_hz).round() as usize;
        if i > 0 && bin <= prev {
            bin = prev + 1;
        }
        prev = bin.min(max_bin);
        *slot = prev;
    }
    edges
}

/// In-place iterative radix-2 Cooley-Tukey FFT (`len` must be a power of 2).
fn fft_radix2(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Butterfly stages
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let angle = -2.0 * PI / (len as f64);
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();

        let mut i = 0usize;
        while i < n {
            let mut w_re = 1.0;
            let mut w_im = 0.0;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;

                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Match returned when an audio clip aligns with an indexed benchmark clip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcousticMatch {
    pub label: String,
    /// Average Hamming bit-error rate in `[0.0, 1.0]` over the best aligned window.
    pub bit_error_rate: f32,
    /// Number of contiguous aligned frames verified.
    pub matched_frames: usize,
    /// Frame offset (`query_frame - eval_frame`) where the best alignment starts.
    pub frame_offset: isize,
}

#[derive(Debug, Clone)]
struct IndexedClip {
    label: String,
    fingerprints: Vec<u32>,
}

/// Borrowed view of one indexed acoustic clip (used when serializing `.adecn` files).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ClipRef<'a> {
    pub fingerprints: &'a [u32],
    pub label: &'a str,
}

/// Shazam-style inverted acoustic fingerprint index with time-offset voting and
/// sliding Hamming Bit-Error Rate (BER) verification.
///
/// Indexes each frame's `u32` fingerprint by its two 16-bit halves so even noisy frames
/// with bit flips still generate candidate `(clip_id, time_offset)` alignments, which are
/// then verified exactly over `min_match_frames` contiguous frames using hardware `POPCNT`.
#[derive(Debug, Default, Clone)]
pub struct AcousticFingerprintIndex {
    clips: Vec<IndexedClip>,
    lo16_index: HashMap<u16, Vec<(usize, usize)>>,
    hi16_index: HashMap<u16, Vec<(usize, usize)>>,
}

impl AcousticFingerprintIndex {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.clips.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.clips.is_empty()
    }

    pub(crate) fn clips(&self) -> impl Iterator<Item = ClipRef<'_>> {
        self.clips.iter().map(|c| ClipRef {
            fingerprints: c.fingerprints.as_slice(),
            label: c.label.as_str(),
        })
    }

    /// Insert a benchmark clip's precomputed acoustic sub-fingerprints.
    pub fn insert(&mut self, fingerprints: Vec<u32>, label: impl Into<String>) {
        if fingerprints.is_empty() {
            return;
        }
        let clip_id = self.clips.len();
        for (frame_idx, &fp) in fingerprints.iter().enumerate() {
            let lo = (fp & 0xffff) as u16;
            let hi = (fp >> 16) as u16;
            self.lo16_index
                .entry(lo)
                .or_default()
                .push((clip_id, frame_idx));
            self.hi16_index
                .entry(hi)
                .or_default()
                .push((clip_id, frame_idx));
        }
        self.clips.push(IndexedClip {
            label: label.into(),
            fingerprints,
        });
    }

    /// Query a training clip's acoustic sub-fingerprints for any aligned benchmark segment.
    pub fn query(&self, query_fps: &[u32], cfg: &AcousticConfig) -> Option<AcousticMatch> {
        let win = cfg.min_match_frames;
        if self.clips.is_empty() || query_fps.len() < win {
            return None;
        }

        // 1. Vote on candidate (clip_id, frame_offset = query_frame - eval_frame)
        let mut votes: HashMap<(usize, isize), usize> = HashMap::new();
        for (q_idx, &q_fp) in query_fps.iter().enumerate() {
            let lo = (q_fp & 0xffff) as u16;
            let hi = (q_fp >> 16) as u16;
            if let Some(hits) = self.lo16_index.get(&lo) {
                for &(clip_id, e_idx) in hits {
                    let offset = q_idx as isize - e_idx as isize;
                    *votes.entry((clip_id, offset)).or_insert(0) += 1;
                }
            }
            if let Some(hits) = self.hi16_index.get(&hi) {
                for &(clip_id, e_idx) in hits {
                    let offset = q_idx as isize - e_idx as isize;
                    *votes.entry((clip_id, offset)).or_insert(0) += 1;
                }
            }
        }

        // Check candidate alignments in descending vote order (top 64 candidates).
        let mut candidates: Vec<((usize, isize), usize)> = votes.into_iter().collect();
        candidates.sort_unstable_by_key(|b| std::cmp::Reverse(b.1));
        candidates.truncate(64);

        let mut best: Option<AcousticMatch> = None;
        for ((clip_id, offset), _) in candidates {
            let clip = &self.clips[clip_id];
            if let Some(ber) = best_aligned_window_ber(query_fps, &clip.fingerprints, offset, win) {
                if ber <= cfg.max_bit_error_rate
                    && best.as_ref().is_none_or(|b| ber < b.bit_error_rate)
                {
                    best = Some(AcousticMatch {
                        label: clip.label.clone(),
                        bit_error_rate: ber,
                        matched_frames: win,
                        frame_offset: offset,
                    });
                    if ber == 0.0 {
                        break;
                    }
                }
            }
        }
        best
    }
}

/// Compute the minimum Hamming bit-error rate over any contiguous `win`-frame overlap
/// between `query` and `eval` at `offset = q_idx - e_idx`.
fn best_aligned_window_ber(query: &[u32], eval: &[u32], offset: isize, win: usize) -> Option<f32> {
    let q_start = offset.max(0) as usize;
    let e_start = (-offset).max(0) as usize;
    if q_start >= query.len() || e_start >= eval.len() {
        return None;
    }
    let overlap = (query.len() - q_start).min(eval.len() - e_start);
    if overlap < win {
        return None;
    }

    let mut window_bits: u32 = 0;
    for i in 0..win {
        window_bits += (query[q_start + i] ^ eval[e_start + i]).count_ones();
    }
    let mut min_bits = window_bits;

    for i in win..overlap {
        window_bits += (query[q_start + i] ^ eval[e_start + i]).count_ones();
        window_bits -= (query[q_start + i - win] ^ eval[e_start + i - win]).count_ones();
        if window_bits < min_bits {
            min_bits = window_bits;
        }
    }

    let total_bits = (win * 32) as f32;
    Some((min_bits as f32) / total_bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthesize a rich time-varying speech-like multi-chirp waveform (~1 second @ sample_rate).
    fn synthetic_chirp_clip(sample_rate: u32, duration_sec: f32, seed_offset: f32) -> Vec<f32> {
        let n = (sample_rate as f32 * duration_sec) as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / sample_rate as f32;
            let f1 = 420.0 + 380.0 * (2.0 * std::f32::consts::PI * (1.7 * t + seed_offset)).sin();
            let f2 = 1250.0 + 620.0 * (2.0 * std::f32::consts::PI * (2.9 * t + seed_offset)).cos();
            let f3 = 2800.0 + 900.0 * (2.0 * std::f32::consts::PI * (0.9 * t + seed_offset)).sin();
            let env = 0.6 + 0.4 * (2.0 * std::f32::consts::PI * (4.1 * t)).sin();
            let sample = env
                * (0.45 * (2.0 * std::f32::consts::PI * f1 * t).sin()
                    + 0.35 * (2.0 * std::f32::consts::PI * f2 * t).sin()
                    + 0.20 * (2.0 * std::f32::consts::PI * f3 * t).sin());
            out.push(sample);
        }
        out
    }

    #[test]
    fn fingerprints_are_volume_invariant_and_detect_embedded_noisy_subclip() {
        let eval_pcm = synthetic_chirp_clip(16_000, 1.0, 0.0);
        let eval_fps = compute_acoustic_fingerprints(&eval_pcm, 16_000).unwrap();
        assert!(eval_fps.len() > 40);

        let mut idx = AcousticFingerprintIndex::new();
        idx.insert(eval_fps, "librispeech_test_001");
        let cfg = AcousticConfig {
            min_match_frames: 16,
            max_bit_error_rate: 0.20,
        };

        // 1. Uniform volume scaling (x0.35) -> exact 0.0 BER
        let quiet_pcm: Vec<f32> = eval_pcm.iter().map(|&s| s * 0.35).collect();
        let quiet_fps = compute_acoustic_fingerprints(&quiet_pcm, 16_000).unwrap();
        let m_quiet = idx.query(&quiet_fps, &cfg).unwrap();
        assert_eq!(m_quiet.label, "librispeech_test_001");
        assert!(
            m_quiet.bit_error_rate < 0.02,
            "volume scaling BER too high: {}",
            m_quiet.bit_error_rate
        );

        // 2. Embedded sub-clip (0.4s leading different audio + eval clip with mild deterministic noise)
        let mut podcast = synthetic_chirp_clip(16_000, 0.4, 2.5);
        for (i, &s) in eval_pcm.iter().enumerate() {
            let noise = (((i * 1103515245 + 12345) & 0x7fff) as f32 / 32768.0 - 0.5) * 0.02;
            podcast.push(s * 1.4 + noise);
        }
        let podcast_fps = compute_acoustic_fingerprints(&podcast, 16_000).unwrap();
        let m_sub = idx.query(&podcast_fps, &cfg).unwrap();
        assert_eq!(m_sub.label, "librispeech_test_001");
        assert!(m_sub.frame_offset > 15);
        assert!(m_sub.bit_error_rate <= 0.20);

        // 3. Unrelated audio clip -> no match
        let other = synthetic_chirp_clip(16_000, 1.0, 1.37);
        let other_fps = compute_acoustic_fingerprints(&other, 16_000).unwrap();
        assert!(idx.query(&other_fps, &cfg).is_none());
    }

    #[test]
    fn resamples_non_16k_audio_and_rejects_invalid_inputs() {
        let clip_48k = synthetic_chirp_clip(48_000, 0.8, 0.0);
        let clip_16k = synthetic_chirp_clip(16_000, 0.8, 0.0);

        let fps_16k = compute_acoustic_fingerprints(&clip_16k, 16_000).unwrap();
        let fps_48k = compute_acoustic_fingerprints(&clip_48k, 48_000).unwrap();

        let mut idx = AcousticFingerprintIndex::new();
        idx.insert(fps_16k, "fleurs_01");
        let hit = idx.query(&fps_48k, &AcousticConfig::default()).unwrap();
        assert_eq!(hit.label, "fleurs_01");

        assert!(compute_acoustic_fingerprints(&[0.0; 100], 0).is_err());
        assert!(compute_acoustic_fingerprints(&[0.0, f32::NAN], 16_000).is_err());
    }
}
