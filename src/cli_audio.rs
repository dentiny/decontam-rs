use std::path::PathBuf;
use std::sync::Arc;

use clap::Subcommand;
use serde::{Deserialize, Serialize};

use crate::cli_common::{parse_sha256_hex, read_jsonl_records, run_jsonl_check_batches};
use decontam_rs::audio::{
    AcousticConfig, AdecnReader, AudioConfig, AudioDecontamIndex, AudioSample, AudioVectorConfig,
    EvalAudio, MmapAudioIndex,
};
use decontam_rs::text::TextDecontamIndex;
use decontam_rs::Result;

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
                acoustic: (!no_acoustic).then(AcousticConfig::default),
                vector: (!no_vector).then(AudioVectorConfig::default),
                check_transcript: false,
            };
            let mut idx = AudioDecontamIndex::new(cfg, None, None)?;

            read_jsonl_records(&input, |rec: JsonlEvalAudio| {
                let sha256 = rec.sha256.as_deref().map(parse_sha256_hex).transpose()?;
                idx.add_eval_audio(&EvalAudio {
                    label: rec.label,
                    sha256,
                    fingerprints: rec.fingerprints,
                    embedding: rec.embedding,
                    ..Default::default()
                })
            })?;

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
            let cfg = AudioConfig {
                check_exact_sha256: !no_exact,
                acoustic: (!no_acoustic).then_some(AcousticConfig {
                    min_match_frames,
                    max_bit_error_rate: max_ber,
                }),
                vector: (!no_vector).then_some(AudioVectorConfig { cosine_threshold }),
                check_transcript: !no_transcript,
            };
            let attached_text = text_index
                .map(|p| TextDecontamIndex::open(p).map(Arc::new))
                .transpose()?;
            let idx = MmapAudioIndex::open(&index, cfg, attached_text)?;

            run_jsonl_check_batches(
                &input,
                output.as_deref(),
                batch_size,
                idx.index_sha256(),
                |rec: JsonlAudioSample| {
                    let sha256 = rec.sha256.as_deref().map(parse_sha256_hex).transpose()?;
                    Ok(AudioSample {
                        sha256,
                        fingerprints: rec.fingerprints,
                        embedding: rec.embedding,
                        transcript: rec.transcript,
                        ..Default::default()
                    })
                },
                |samples| idx.screen_batch(samples),
                |res| res.reasons,
            )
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
