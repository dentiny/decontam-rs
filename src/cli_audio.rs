use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::sync::Arc;

use clap::Subcommand;
use serde::{Deserialize, Serialize};

use crate::cli_vision::parse_sha256_hex;
use decontam_rs::audio::{
    AcousticConfig, AdecnReader, AudioConfig, AudioDecontamIndex, AudioMatchReason, AudioSample,
    AudioVectorConfig, EvalAudio, MmapAudioIndex,
};
use decontam_rs::text::TextDecontamIndex;
use decontam_rs::{DecontamError, Result};

#[derive(Subcommand)]
pub enum AudioCommands {
    /// Compile a JSONL benchmark audio manifest into an mmap-ready `.adecn` index file.
    Build {
        /// Input JSONL file (`{"label": "...", "sha256": "<hex>", "fingerprints": [u32...], "embedding": [f32...]}`).
        #[arg(short, long)]
        input: PathBuf,

        /// Output `.adecn` index file path.
        #[arg(short, long)]
        output: PathBuf,

        /// Skip exact SHA-256 layer.
        #[arg(long)]
        no_exact: bool,

        /// Skip acoustic fingerprint layer.
        #[arg(long)]
        no_acoustic: bool,

        /// Skip semantic vector layer.
        #[arg(long)]
        no_vector: bool,
    },

    /// Screen a JSONL audio sample manifest against an `.adecn` index (plus optional `.decn` ASR text bridge).
    Check {
        /// Path to the compiled `.adecn` audio index file.
        #[arg(short = 'x', long)]
        index: PathBuf,

        /// Input JSONL audio samples (`{"sha256": ..., "fingerprints": [...], "embedding": [...], "transcript": "..."}`).
        #[arg(short, long)]
        input: PathBuf,

        /// Optional output JSONL path (defaults to stdout).
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Optional `.decn` text index for Layer 4 ASR transcript screening.
        #[arg(long)]
        text_index: Option<PathBuf>,

        /// Number of samples screened per parallel Rayon batch.
        #[arg(long, default_value_t = 2048)]
        batch_size: usize,

        /// Minimum aligned acoustic frames required to match (default: 16).
        #[arg(long, default_value_t = 16)]
        min_match_frames: usize,

        /// Max average Hamming bit-error rate in `[0.0, 0.5]` (default: 0.20).
        #[arg(long, default_value_t = 0.20)]
        max_ber: f32,

        /// Minimum L2 cosine similarity flagged as a semantic match (default: 0.92).
        #[arg(long, default_value_t = 0.92)]
        cosine_threshold: f32,

        /// Skip exact SHA-256 checks.
        #[arg(long)]
        no_exact: bool,

        /// Skip acoustic fingerprint checks.
        #[arg(long)]
        no_acoustic: bool,

        /// Skip semantic vector checks.
        #[arg(long)]
        no_vector: bool,

        /// Skip ASR transcript bridge checks.
        #[arg(long)]
        no_transcript: bool,
    },

    /// Print header counts, interned label count, and SHA-256 digest of an `.adecn` index file.
    Inspect {
        /// Path to the `.adecn` index file.
        index: PathBuf,
    },
}

#[derive(Deserialize)]
struct JsonlEvalAudio {
    label: String,
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    fingerprints: Option<Vec<u32>>,
    #[serde(default)]
    embedding: Option<Vec<f32>>,
}

#[derive(Deserialize)]
struct JsonlAudioSample {
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    fingerprints: Option<Vec<u32>>,
    #[serde(default)]
    embedding: Option<Vec<f32>>,
    #[serde(default)]
    transcript: Option<String>,
}

#[derive(Serialize)]
struct AudioBuildSummary {
    output: String,
    exact_count: usize,
    acoustic_count: usize,
    vector_count: usize,
}

#[derive(Serialize)]
struct AudioCheckRow {
    line: usize,
    contaminated: bool,
    reasons: Vec<AudioMatchReason>,
    index_sha256: String,
}

#[derive(Serialize)]
struct AudioInspectOutput {
    path: String,
    sha256: String,
    embedding_dim: u32,
    exact_count: u64,
    clip_count: u64,
    total_fp_frames: u64,
    vector_count: u64,
    unique_labels: usize,
    eval_audio_count: u64,
}

pub fn run_audio(cmd: AudioCommands) -> Result<()> {
    match cmd {
        AudioCommands::Build {
            input,
            output,
            no_exact,
            no_acoustic,
            no_vector,
        } => {
            let cfg = AudioConfig {
                check_exact_sha256: !no_exact,
                acoustic: if no_acoustic {
                    None
                } else {
                    Some(AcousticConfig::default())
                },
                vector: if no_vector {
                    None
                } else {
                    Some(AudioVectorConfig::default())
                },
                check_transcript: false,
            };
            let mut idx = AudioDecontamIndex::new(cfg, None, None)?;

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
                let rec: JsonlEvalAudio = serde_json::from_str(trimmed)?;
                let sha256 = rec.sha256.as_deref().map(parse_sha256_hex).transpose()?;
                idx.add_eval_audio(&EvalAudio {
                    label: rec.label,
                    sha256,
                    fingerprints: rec.fingerprints,
                    embedding: rec.embedding,
                    ..Default::default()
                })?;
            }

            idx.save_to_path(&output)?;
            let summary = AudioBuildSummary {
                output: output.display().to_string(),
                exact_count: idx.exact_count(),
                acoustic_count: idx.acoustic_count(),
                vector_count: idx.vector_count(),
            };
            println!("{}", serde_json::to_string_pretty(&summary)?);
            Ok(())
        }

        AudioCommands::Check {
            index,
            input,
            output,
            text_index,
            batch_size,
            min_match_frames,
            max_ber,
            cosine_threshold,
            no_exact,
            no_acoustic,
            no_vector,
            no_transcript,
        } => {
            if batch_size == 0 {
                return Err(DecontamError::InvalidConfig(
                    "batch_size must be >= 1".to_owned(),
                ));
            }
            let cfg = AudioConfig {
                check_exact_sha256: !no_exact,
                acoustic: if no_acoustic {
                    None
                } else {
                    Some(AcousticConfig {
                        min_match_frames,
                        max_bit_error_rate: max_ber,
                    })
                },
                vector: if no_vector {
                    None
                } else {
                    Some(AudioVectorConfig { cosine_threshold })
                },
                check_transcript: !no_transcript,
            };

            let attached_text = match text_index {
                Some(p) => Some(Arc::new(TextDecontamIndex::open(p)?)),
                None => None,
            };
            let idx = MmapAudioIndex::open(&index, cfg, attached_text)?;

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
            let mut batch_samples: Vec<AudioSample> = Vec::with_capacity(batch_size);
            let mut batch_lines: Vec<usize> = Vec::with_capacity(batch_size);

            let flush_batch = |samples: &mut Vec<AudioSample>,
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
                    let row = AudioCheckRow {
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
                let rec: JsonlAudioSample = serde_json::from_str(trimmed)?;
                let sha256 = rec.sha256.as_deref().map(parse_sha256_hex).transpose()?;
                batch_samples.push(AudioSample {
                    sha256,
                    fingerprints: rec.fingerprints,
                    embedding: rec.embedding,
                    transcript: rec.transcript,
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

        AudioCommands::Inspect { index } => {
            let reader = AdecnReader::open(&index)?;
            let h = reader.header();
            let m = reader.metadata();
            let info = AudioInspectOutput {
                path: index.display().to_string(),
                sha256: reader.sha256_hex().to_owned(),
                embedding_dim: h.embedding_dim,
                exact_count: h.exact_count,
                clip_count: h.clip_count,
                total_fp_frames: h.total_fp_frames,
                vector_count: h.vector_count,
                unique_labels: m.labels.len(),
                eval_audio_count: m.eval_audio_count,
            };
            println!("{}", serde_json::to_string_pretty(&info)?);
            Ok(())
        }
    }
}
