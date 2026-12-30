use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{DecontamError, Result};

/// Result returned when a query embedding meets or exceeds the cosine-similarity threshold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorMatch {
    pub label: String,
    pub cosine_similarity: f32,
}

/// Flat, L2-normalized `f32` embedding index shared across vision and audio modalities
/// (e.g., CLIP / SigLIP / DINOv2 / CLAP / WavLM embeddings).
#[derive(Debug, Clone)]
pub struct VectorIndex {
    dim: usize,
    data: Vec<f32>,
    labels: Vec<String>,
}

impl VectorIndex {
    /// Create an empty index for embeddings of fixed dimension `dim >= 1`.
    pub fn new(dim: usize) -> Result<Self> {
        if dim == 0 {
            return Err(DecontamError::InvalidConfig(
                "vector embedding dimension must be >= 1".to_owned(),
            ));
        }
        Ok(Self {
            dim,
            data: Vec::new(),
            labels: Vec::new(),
        })
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.labels.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    /// Flat row-major L2-normalized `f32` buffer (`[len, dim]`).
    #[inline]
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Labels corresponding to each row in [`Self::data`].
    #[inline]
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// L2-normalize and append one benchmark embedding with its label (fail-closed on bad input).
    pub fn insert(&mut self, embedding: &[f32], label: impl Into<String>) -> Result<()> {
        let unit = l2_normalize(embedding, self.dim)?;
        self.data.extend_from_slice(&unit);
        self.labels.push(label.into());
        Ok(())
    }

    /// Find the highest-similarity indexed benchmark vector with cosine similarity `>= threshold`.
    pub fn query(&self, embedding: &[f32], threshold: f32) -> Result<Option<VectorMatch>> {
        if !threshold.is_finite() || threshold <= 0.0 || threshold > 1.0 {
            return Err(DecontamError::InvalidConfig(format!(
                "cosine threshold must be in (0.0, 1.0], got {threshold}"
            )));
        }
        let query_unit = l2_normalize(embedding, self.dim)?;
        if self.labels.is_empty() {
            return Ok(None);
        }

        let mut best_idx: Option<usize> = None;
        let mut best_sim = f32::NEG_INFINITY;

        for (idx, row) in self.data.chunks_exact(self.dim).enumerate() {
            let sim = dot_product(&query_unit, row);
            if sim > best_sim {
                best_sim = sim;
                best_idx = Some(idx);
            }
        }

        match best_idx {
            Some(idx) if best_sim >= threshold => Ok(Some(VectorMatch {
                label: self.labels[idx].clone(),
                cosine_similarity: best_sim.clamp(-1.0, 1.0),
            })),
            _ => Ok(None),
        }
    }

    /// Screen a batch of query embeddings in parallel using Rayon.
    pub fn query_batch(
        &self,
        embeddings: &[Vec<f32>],
        threshold: f32,
    ) -> Result<Vec<Option<VectorMatch>>> {
        embeddings
            .par_iter()
            .map(|emb| self.query(emb, threshold))
            .collect()
    }
}

/// Validate dimension, finiteness, and non-zero L2 norm, returning a unit-length copy.
pub fn l2_normalize(vec: &[f32], expected_dim: usize) -> Result<Vec<f32>> {
    if vec.len() != expected_dim {
        return Err(DecontamError::InvalidConfig(format!(
            "embedding dimension mismatch: got {}, expected {expected_dim}",
            vec.len()
        )));
    }
    let mut norm_sq = 0.0f64;
    for &v in vec {
        if !v.is_finite() {
            return Err(DecontamError::InvalidConfig(
                "embedding contains non-finite (NaN/Inf) value".to_owned(),
            ));
        }
        let vf = v as f64;
        norm_sq += vf * vf;
    }
    if norm_sq == 0.0 {
        return Err(DecontamError::InvalidConfig(
            "embedding has zero L2 norm".to_owned(),
        ));
    }
    let inv_norm = (1.0 / norm_sq.sqrt()) as f32;
    Ok(vec.iter().map(|&v| v * inv_norm).collect())
}

#[inline]
fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let ac = a.chunks_exact(8);
    let bc = b.chunks_exact(8);
    let a_rem = ac.remainder();
    let b_rem = bc.remainder();

    for (x, y) in ac.zip(bc) {
        acc[0] += x[0] * y[0];
        acc[1] += x[1] * y[1];
        acc[2] += x[2] * y[2];
        acc[3] += x[3] * y[3];
        acc[4] += x[4] * y[4];
        acc[5] += x[5] * y[5];
        acc[6] += x[6] * y[6];
        acc[7] += x[7] * y[7];
    }

    let mut tail = 0.0f32;
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        tail += x * y;
    }

    (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]) + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_closest_match_above_threshold_and_rejects_unrelated() {
        let mut idx = VectorIndex::new(4).unwrap();
        idx.insert(&[1.0, 0.0, 0.0, 0.0], "bench_a").unwrap();
        idx.insert(&[0.0, 1.0, 0.0, 0.0], "bench_b").unwrap();

        let exact = idx.query(&[5.0, 0.0, 0.0, 0.0], 0.92).unwrap().unwrap();
        assert_eq!(exact.label, "bench_a");
        assert!((exact.cosine_similarity - 1.0).abs() < 1e-5);

        let near = idx.query(&[0.2, 1.0, 0.0, 0.0], 0.92).unwrap().unwrap();
        assert_eq!(near.label, "bench_b");
        assert!(near.cosine_similarity > 0.97);

        assert!(idx.query(&[0.0, 0.0, 1.0, 0.0], 0.92).unwrap().is_none());
    }

    #[test]
    fn rejects_invalid_dimensions_zero_norm_and_nan() {
        assert!(VectorIndex::new(0).is_err());

        let mut idx = VectorIndex::new(3).unwrap();
        assert!(idx.insert(&[1.0, 2.0], "short").is_err());
        assert!(idx.insert(&[0.0, 0.0, 0.0], "zero").is_err());
        assert!(idx.insert(&[1.0, f32::NAN, 0.0], "nan").is_err());
        assert!(idx.insert(&[1.0, f32::INFINITY, 0.0], "inf").is_err());
    }
}
