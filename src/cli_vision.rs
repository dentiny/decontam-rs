use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;

use clap::Subcommand;
use serde::{Deserialize, Serialize};

use decontam_rs::vision::{
    EvalImage, ImageSample, MmapVisionIndex, PhashConfig, VdecnReader, VectorConfig, VisionConfig,
    VisionDecontamIndex, VisionMatchReason,
};
use decontam_rs::{DecontamError, Result};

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
struct VisionCheckRow {
    line: usize,
    contaminated: bool,
    reasons: Vec<VisionMatchReason>,
    index_sha256: String,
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

pub(crate) fn parse_sha256_hex(hex: &str) -> Result<[u8; 32]> {
    let trimmed = hex.trim();
    if trimmed.len() != 64 {
        return Err(DecontamError::InvalidConfig(format!(
            "sha256 hex string must be 64 characters, got {}",
            trimmed.len()
        )));
    }
    let bytes = trimmed.as_bytes();
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = decode_hex_nibble(bytes[i * 2])?;
        let lo = decode_hex_nibble(bytes[i * 2 + 1])?;
        *slot = (hi << 4) | lo;
    }
    Ok(out)
}

fn decode_hex_nibble(b: u8) -> Result<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(DecontamError::InvalidConfig(format!(
            "invalid hex character 0x{b:02x} in sha256"
        ))),
    }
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
                phash: if no_phash {
                    None
                } else {
                    Some(PhashConfig::default())
                },
                vector: if no_vector {
                    None
                } else {
                    Some(VectorConfig::default())
                },
            };
            let mut idx = VisionDecontamIndex::new(cfg, None)?;

            let file = File::open(&input).map_err(|source| DecontamError::Io {
                path: input.clone(),
                source,
            })?;
            let reader = BufReader::new(file);
            for line_res in reader.lines() {
                let line = line_res.map_err(|source| DecontamError::Io {
                    path: input.clone(),
                    source,
                })?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let rec: JsonlEvalImage = serde_json::from_str(trimmed)?;
                let sha256 = rec.sha256.as_deref().map(parse_sha256_hex).transpose()?;
                idx.add_eval_image(&EvalImage {
                    label: rec.label,
                    sha256,
                    phash64: rec.phash64,
                    embedding: rec.embedding,
                    ..Default::default()
                })?;
            }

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
            if batch_size == 0 {
                return Err(DecontamError::InvalidConfig(
                    "batch_size must be >= 1".to_owned(),
                ));
            }
            let cfg = VisionConfig {
                check_exact_sha256: !no_exact,
                phash: if no_phash {
                    None
                } else {
                    Some(PhashConfig {
                        max_hamming_distance: max_hamming,
                    })
                },
                vector: if no_vector {
                    None
                } else {
                    Some(VectorConfig { cosine_threshold })
                },
            };
            let idx = MmapVisionIndex::open(&index, cfg)?;

            let in_file = File::open(&input).map_err(|source| DecontamError::Io {
                path: input.clone(),
                source,
            })?;
            let reader = BufReader::new(in_file);

            let out_path_for_err = output.clone().unwrap_or_else(|| PathBuf::from("<stdout>"));
            let mut writer: Box<dyn Write> = match &output {
                Some(path) => {
                    let f = File::create(path).map_err(|source| DecontamError::Io {
                        path: path.clone(),
                        source,
                    })?;
                    Box::new(BufWriter::new(f))
                }
                None => Box::new(BufWriter::new(io::stdout().lock())),
            };

            let mut total = 0usize;
            let mut contaminated = 0usize;
            let mut batch_samples: Vec<ImageSample> = Vec::with_capacity(batch_size);
            let mut batch_lines: Vec<usize> = Vec::with_capacity(batch_size);

            let flush_batch = |samples: &mut Vec<ImageSample>,
                               lines: &mut Vec<usize>,
                               writer: &mut Box<dyn Write>,
                               contaminated: &mut usize|
             -> Result<()> {
                if samples.is_empty() {
                    return Ok(());
                }
                let results = idx.screen_batch(samples)?;
                for (line_no, res) in lines.iter().zip(results) {
                    if res.contaminated {
                        *contaminated += 1;
                    }
                    let row = VisionCheckRow {
                        line: *line_no,
                        contaminated: res.contaminated,
                        reasons: res.reasons,
                        index_sha256: idx.index_sha256().to_owned(),
                    };
                    serde_json::to_writer(&mut *writer, &row)?;
                    writer
                        .write_all(b"\n")
                        .map_err(|source| DecontamError::Io {
                            path: out_path_for_err.clone(),
                            source,
                        })?;
                }
                samples.clear();
                lines.clear();
                Ok(())
            };

            for (i, line_res) in reader.lines().enumerate() {
                let line = line_res.map_err(|source| DecontamError::Io {
                    path: input.clone(),
                    source,
                })?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let rec: JsonlImageSample = serde_json::from_str(trimmed)?;
                let sha256 = rec.sha256.as_deref().map(parse_sha256_hex).transpose()?;
                batch_samples.push(ImageSample {
                    sha256,
                    phash64: rec.phash64,
                    embedding: rec.embedding,
                    ..Default::default()
                });
                batch_lines.push(i + 1);
                total += 1;

                if batch_samples.len() >= batch_size {
                    flush_batch(
                        &mut batch_samples,
                        &mut batch_lines,
                        &mut writer,
                        &mut contaminated,
                    )?;
                }
            }
            flush_batch(
                &mut batch_samples,
                &mut batch_lines,
                &mut writer,
                &mut contaminated,
            )?;
            writer.flush().map_err(|source| DecontamError::Io {
                path: out_path_for_err,
                source,
            })?;

            eprintln!(
                "screened={total} contaminated={contaminated} clean={} index_sha256={}",
                total - contaminated,
                idx.index_sha256()
            );
            Ok(())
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
