mod cli_audio;
mod cli_common;
mod cli_video;
mod cli_vision;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use serde::Serialize;

use cli_audio::{run_audio, AudioCommands};
use cli_common::{read_jsonl_records, run_jsonl_check_batches};
use cli_video::{run_video, VideoCommands};
use cli_vision::{run_vision, VisionCommands};
use decontam_rs::text::{
    BuilderConfig, DecnReader, Document, EvalItem, NgramConfig, ScreenOptions, ShortItemConfig,
    TextDecontamIndex, TextIndexBuilder, WrappedParagraphConfig,
};
use decontam_rs::Result;

#[derive(Parser)]
#[command(
    name = "decontam",
    version,
    about = "Fast, mmap-backed multimodal benchmark decontamination CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Compile a JSONL benchmark corpus into a sorted, mmap-ready `.decn` index file.
    Build {
        /// Input JSONL file where each line is an EvalItem (`{"text": "...", ...}`).
        #[arg(short, long)]
        input: PathBuf,

        /// Output `.decn` index file path.
        #[arg(short, long)]
        output: PathBuf,

        /// Word-level n-gram order (default: 13).
        #[arg(long, default_value_t = 13)]
        ngram_order: usize,

        /// Disable character-level wrapped-paragraph defense.
        #[arg(long)]
        no_wrapped: bool,

        /// Character window length for wrapped-paragraph defense.
        #[arg(long, default_value_t = 80)]
        wrapped_window: usize,

        /// Character stride for sampling wrapped-paragraph windows.
        #[arg(long, default_value_t = 20)]
        wrapped_stride: usize,

        /// Max document frequency for wrapped-paragraph windows.
        #[arg(long, default_value_t = 5)]
        wrapped_max_doc_freq: usize,

        /// Disable short-item fallback defense.
        #[arg(long)]
        no_short: bool,

        /// Minimum normalized character length for short items.
        #[arg(long, default_value_t = 15)]
        short_min_chars: usize,

        /// Max document frequency for short items.
        #[arg(long, default_value_t = 3)]
        short_max_doc_freq: usize,

        /// Optional holdout substring patterns to block in dataset/url/repo fields (repeatable).
        #[arg(long = "holdout-pattern")]
        holdout_patterns: Vec<String>,
    },

    /// Screen a JSONL corpus against a `.decn` index using read-only mmap and Rayon parallelism.
    Check {
        /// Path to the compiled `.decn` index file.
        #[arg(short = 'x', long)]
        index: PathBuf,

        /// Input JSONL corpus (`{"text": "...", "url": ..., "repo": ..., "dataset": ...}`).
        #[arg(short, long)]
        input: PathBuf,

        /// Optional output JSONL path (defaults to stdout).
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Number of documents screened per parallel Rayon batch.
        #[arg(long, default_value_t = 4096)]
        batch_size: usize,

        /// Skip holdout pattern checks.
        #[arg(long)]
        no_holdout: bool,

        /// Skip short-item fallback checks.
        #[arg(long)]
        no_short: bool,

        /// Skip wrapped-paragraph checks.
        #[arg(long)]
        no_wrapped: bool,
    },

    /// Print header counts, metadata summary, and SHA-256 digest of a `.decn` index file.
    Inspect {
        /// Path to the `.decn` index file.
        index: PathBuf,
    },

    /// Vision decontamination commands (`build`, `inspect`, `check`) over `.vdecn` mmap indexes.
    Vision {
        #[command(subcommand)]
        command: VisionCommands,
    },

    /// Audio decontamination commands (`build`, `inspect`, `check`) over `.adecn` mmap indexes.
    Audio {
        #[command(subcommand)]
        command: AudioCommands,
    },

    /// Video decontamination commands (`build`, `inspect`, `check`) over mmap bundle directories.
    Video {
        #[command(subcommand)]
        command: VideoCommands,
    },
}

#[derive(Serialize)]
struct InspectOutput {
    path: String,
    sha256: String,
    normalizer_version: String,
    eval_item_count: u64,
    ngram_order: u32,
    wrapped_window_chars: u32,
    short_lengths_mask: String,
    ngram_count: u64,
    wrapped_count: u64,
    short_prefix3_count: u64,
    short_full_count: u64,
    url_count: u64,
    repo_count: usize,
    canary_count: usize,
    holdout_pattern_count: usize,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Commands::Build {
            input,
            output,
            ngram_order,
            no_wrapped,
            wrapped_window,
            wrapped_stride,
            wrapped_max_doc_freq,
            no_short,
            short_min_chars,
            short_max_doc_freq,
            holdout_patterns,
        } => {
            let cfg = BuilderConfig {
                ngram: NgramConfig { order: ngram_order },
                wrapped_paragraph: (!no_wrapped).then_some(WrappedParagraphConfig {
                    window_chars: wrapped_window,
                    stride_chars: wrapped_stride,
                    max_doc_freq: wrapped_max_doc_freq,
                }),
                short_item: (!no_short).then_some(ShortItemConfig {
                    min_chars: short_min_chars,
                    max_doc_freq: short_max_doc_freq,
                }),
            };

            let mut builder = TextIndexBuilder::new(cfg)?;
            for pat in &holdout_patterns {
                builder.add_holdout_pattern(pat);
            }
            read_jsonl_records(&input, |item: EvalItem| {
                builder.add_eval_item(&item);
                Ok(())
            })?;

            let summary = builder.write_to_path(&output)?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
            Ok(())
        }

        Commands::Check {
            index,
            input,
            output,
            batch_size,
            no_holdout,
            no_short,
            no_wrapped,
        } => {
            let idx = TextDecontamIndex::open(&index)?;
            let opts = ScreenOptions {
                check_holdout_patterns: !no_holdout,
                check_short_items: !no_short,
                check_wrapped_paragraphs: !no_wrapped,
            };
            run_jsonl_check_batches(
                &input,
                output.as_deref(),
                batch_size,
                idx.index_sha256(),
                |doc: Document| Ok(doc),
                |docs| Ok(idx.screen_batch(docs, &opts)),
                |res| res.reasons,
            )
        }

        Commands::Inspect { index } => {
            let reader = DecnReader::open(&index)?;
            let h = reader.header();
            let m = reader.metadata();
            let info = InspectOutput {
                path: index.display().to_string(),
                sha256: reader.sha256_hex().to_owned(),
                normalizer_version: m.normalizer_version.clone(),
                eval_item_count: m.eval_item_count,
                ngram_order: h.ngram_order,
                wrapped_window_chars: h.wrapped_window_chars,
                short_lengths_mask: format!("0x{:016x}", h.short_lengths_mask),
                ngram_count: h.ngram_count,
                wrapped_count: h.wrapped_count,
                short_prefix3_count: h.short_prefix3_count,
                short_full_count: h.short_full_count,
                url_count: h.url_count,
                repo_count: m.repos.len(),
                canary_count: m.canaries.len(),
                holdout_pattern_count: m.holdout_patterns.len(),
            };
            println!("{}", serde_json::to_string_pretty(&info)?);
            Ok(())
        }

        Commands::Vision { command } => run_vision(command),
        Commands::Audio { command } => run_audio(command),
        Commands::Video { command } => run_video(command),
    }
}
