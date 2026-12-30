mod cli_audio;
mod cli_video;
mod cli_vision;

use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use serde::Serialize;

use cli_audio::{run_audio, AudioCommands};
use cli_video::{run_video, VideoCommands};
use cli_vision::{run_vision, VisionCommands};

use decontam_rs::text::{
    BuilderConfig, DecnReader, Document, EvalItem, MatchReason, NgramConfig, ScreenOptions,
    ShortItemConfig, TextDecontamIndex, TextIndexBuilder, WrappedParagraphConfig,
};
use decontam_rs::{DecontamError, Result};

#[derive(Parser)]
#[command(
    name = "decontam",
    version,
    about = "Fast, mmap-backed benchmark decontamination CLI"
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
struct CheckOutputRow {
    line: usize,
    contaminated: bool,
    reasons: Vec<MatchReason>,
    index_sha256: String,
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
                wrapped_paragraph: if no_wrapped {
                    None
                } else {
                    Some(WrappedParagraphConfig {
                        window_chars: wrapped_window,
                        stride_chars: wrapped_stride,
                        max_doc_freq: wrapped_max_doc_freq,
                    })
                },
                short_item: if no_short {
                    None
                } else {
                    Some(ShortItemConfig {
                        min_chars: short_min_chars,
                        max_doc_freq: short_max_doc_freq,
                    })
                },
            };

            let mut builder = TextIndexBuilder::new(cfg)?;
            for pat in &holdout_patterns {
                builder.add_holdout_pattern(pat);
            }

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
                let item: EvalItem = serde_json::from_str(trimmed)?;
                builder.add_eval_item(&item);
            }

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
            if batch_size == 0 {
                return Err(DecontamError::InvalidConfig(
                    "batch_size must be >= 1".to_owned(),
                ));
            }
            let idx = TextDecontamIndex::open(&index)?;
            let opts = ScreenOptions {
                check_holdout_patterns: !no_holdout,
                check_short_items: !no_short,
                check_wrapped_paragraphs: !no_wrapped,
            };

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
            let mut batch_docs: Vec<Document> = Vec::with_capacity(batch_size);
            let mut batch_lines: Vec<usize> = Vec::with_capacity(batch_size);

            let flush_batch = |docs: &mut Vec<Document>,
                               lines: &mut Vec<usize>,
                               writer: &mut Box<dyn Write>,
                               contaminated: &mut usize|
             -> Result<()> {
                if docs.is_empty() {
                    return Ok(());
                }
                let results = idx.screen_batch(docs, &opts);
                for (line_no, res) in lines.iter().zip(results) {
                    if res.contaminated {
                        *contaminated += 1;
                    }
                    let row = CheckOutputRow {
                        line: *line_no,
                        contaminated: res.contaminated,
                        reasons: res.reasons,
                        index_sha256: res.index_sha256,
                    };
                    serde_json::to_writer(&mut *writer, &row)?;
                    writer
                        .write_all(b"\n")
                        .map_err(|source| DecontamError::Io {
                            path: out_path_for_err.clone(),
                            source,
                        })?;
                }
                docs.clear();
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
                let doc: Document = serde_json::from_str(trimmed)?;
                batch_docs.push(doc);
                batch_lines.push(i + 1);
                total += 1;

                if batch_docs.len() >= batch_size {
                    flush_batch(
                        &mut batch_docs,
                        &mut batch_lines,
                        &mut writer,
                        &mut contaminated,
                    )?;
                }
            }
            flush_batch(
                &mut batch_docs,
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
