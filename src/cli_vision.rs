use std::path::PathBuf;

use clap::Subcommand;
use serde::{Deserialize, Serialize};

use crate::cli_common::{parse_sha256_hex, read_jsonl_records, run_jsonl_check_batches};
use decontam_rs::vision::{
    EvalImage, ImageSample, MmapVisionIndex, PhashConfig, VdecnReader, VectorConfig, VisionConfig,
    VisionDecontamIndex,
};
use decontam_rs::Result;

#[derive(Subcommand)]
pub enum VisionCommands {
    /// Compile a JSONL benchmark image manifest into an mmap-ready `.vdecn` index file.
    Build {
        /// Input JSONL file (`{"label": "...", "sha256": "<hex>", "phash64": 123, "embedding": [...]}`).
        #[arg(short, long)]
        input: PathBuf,

        /// Output `.vdecn` index file path.
        #[arg(short, long)]
        output: PathBuf,

        /// Skip exact SHA-256 layer.
        #[arg(long)]
        no_exact: bool,

        /// Skip pHash-64 layer.
        #[arg(long)]
        no_phash: bool,

        /// Skip semantic vector layer.
        #[arg(long)]
        no_vector: bool,
    },

    /// Screen a JSONL image sample manifest against a `.vdecn` index via read-only mmap + Rayon.
    Check {
        /// Path to the compiled `.vdecn` index file.
        #[arg(short = 'x', long)]
        index: PathBuf,

        /// Input JSONL image samples (`{"sha256": ..., "phash64": ..., "embedding": [...]}`).
        #[arg(short, long)]
        input: PathBuf,

        /// Optional output JSONL path (defaults to stdout).
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Number of samples screened per parallel Rayon batch.
        #[arg(long, default_value_t = 4096)]
        batch_size: usize,

        /// Max pHash-64 Hamming distance flagged as a match (default: 4).
        #[arg(long, default_value_t = 4)]
        max_hamming: u32,

        /// Minimum L2 cosine similarity flagged as a semantic match (default: 0.92).
        #[arg(long, default_value_t = 0.92)]
        cosine_threshold: f32,

        /// Skip exact SHA-256 checks.
        #[arg(long)]
        no_exact: bool,

        /// Skip pHash-64 checks.
        #[arg(long)]
        no_phash: bool,

        /// Skip semantic vector checks.
        #[arg(long)]
        no_vector: bool,
    },

    /// Print header counts, interned label count, and SHA-256 digest of a `.vdecn` index file.
    Inspect {
        /// Path to the `.vdecn` index file.
        index: PathBuf,
    },
}

#[derive(Deserialize)]
struct JsonlEvalImage {
    label: String,
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    phash64: Option<u64>,
    #[serde(default)]
    embedding: Option<Vec<f32>>,
}

#[derive(Deserialize)]
struct JsonlImageSample {
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    phash64: Option<u64>,
    #[serde(default)]
    embedding: Option<Vec<f32>>,
}

#[derive(Serialize)]
struct VisionBuildSummary {
    output: String,
    exact_count: usize,
    phash_count: usize,
    vector_count: usize,
}

#[derive(Serialize)]
struct VisionInspectOutput {
    path: String,
    sha256: String,
    embedding_dim: u32,
    exact_count: u64,
    phash_count: u64,
    vector_count: u64,
    unique_labels: usize,
    eval_image_count: u64,
}

pub fn run_vision(cmd: VisionCommands) -> Result<()> {
    match cmd {
        VisionCommands::Build {
            input,
            output,
            no_exact,
            no_phash,
            no_vector,
        } => {
            let cfg = VisionConfig {
                check_exact_sha256: !no_exact,
                phash: (!no_phash).then(PhashConfig::default),
                vector: (!no_vector).then(VectorConfig::default),
            };
            let mut idx = VisionDecontamIndex::new(cfg, None)?;

            read_jsonl_records(&input, |rec: JsonlEvalImage| {
                let sha256 = rec.sha256.as_deref().map(parse_sha256_hex).transpose()?;
                idx.add_eval_image(&EvalImage {
                    label: rec.label,
                    sha256,
                    phash64: rec.phash64,
                    embedding: rec.embedding,
                    ..Default::default()
                })
            })?;

            idx.save_to_path(&output)?;
            let summary = VisionBuildSummary {
                output: output.display().to_string(),
                exact_count: idx.exact_count(),
                phash_count: idx.phash_count(),
                vector_count: idx.vector_count(),
            };
            println!("{}", serde_json::to_string_pretty(&summary)?);
            Ok(())
        }

        VisionCommands::Check {
            index,
            input,
            output,
            batch_size,
            max_hamming,
            cosine_threshold,
            no_exact,
            no_phash,
            no_vector,
        } => {
            let cfg = VisionConfig {
                check_exact_sha256: !no_exact,
                phash: (!no_phash).then_some(PhashConfig {
                    max_hamming_distance: max_hamming,
                }),
                vector: (!no_vector).then_some(VectorConfig { cosine_threshold }),
            };
            let idx = MmapVisionIndex::open(&index, cfg)?;

            run_jsonl_check_batches(
                &input,
                output.as_deref(),
                batch_size,
                idx.index_sha256(),
                |rec: JsonlImageSample| {
                    let sha256 = rec.sha256.as_deref().map(parse_sha256_hex).transpose()?;
                    Ok(ImageSample {
                        sha256,
                        phash64: rec.phash64,
                        embedding: rec.embedding,
                        ..Default::default()
                    })
                },
                |samples| idx.screen_batch(samples),
                |res| res.reasons,
            )
        }

        VisionCommands::Inspect { index } => {
            let reader = VdecnReader::open(&index)?;
            let h = reader.header();
            let m = reader.metadata();
            let info = VisionInspectOutput {
                path: index.display().to_string(),
                sha256: reader.sha256_hex().to_owned(),
                embedding_dim: h.embedding_dim,
                exact_count: h.exact_count,
                phash_count: h.phash_count,
                vector_count: h.vector_count,
                unique_labels: m.labels.len(),
                eval_image_count: m.eval_image_count,
            };
            println!("{}", serde_json::to_string_pretty(&info)?);
            Ok(())
        }
    }
}
