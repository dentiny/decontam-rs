use std::path::PathBuf;
use std::sync::Arc;

use clap::Subcommand;
use serde::{Deserialize, Serialize};

use crate::cli_common::{parse_sha256_hex, read_jsonl_records, run_jsonl_check_batches};
use decontam_rs::audio::{AudioConfig, AudioSample, EvalAudio};
use decontam_rs::text::TextDecontamIndex;
use decontam_rs::video::format::VIDEO_CONTAINER_FILE;
use decontam_rs::video::{
    EvalVideo, MmapVideoIndex, TemporalKeyframeConfig, VddecnReader, VideoConfig,
    VideoDecontamIndex, VideoFrame, VideoSample,
};
use decontam_rs::vision::{EvalImage, ImageSample, PhashConfig, VectorConfig, VisionConfig};
use decontam_rs::Result;

#[derive(Subcommand)]
pub enum VideoCommands {
    /// Compile a JSONL benchmark video manifest into an mmap-ready bundle directory (`video.vddecn` + `.vdecn`/`.adecn`).
    Build {
        /// Input JSONL file (`{"label": "...", "sha256": "<hex>", "keyframes": [...], "audio": {...}}`).
        #[arg(short, long)]
        input: PathBuf,

        /// Output video index bundle directory path.
        #[arg(short, long)]
        output: PathBuf,
    },

    /// Screen a JSONL video sample manifest against a persisted video bundle directory via read-only mmap + Rayon.
    Check {
        /// Path to the persisted video index bundle directory.
        #[arg(short = 'x', long)]
        index: PathBuf,

        /// Input JSONL video samples (`{"sha256": ..., "keyframes": [{"timestamp_ms": 0, ...}], "audio": {...}}`).
        #[arg(short, long)]
        input: PathBuf,

        /// Optional output JSONL path (defaults to stdout).
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Optional `.decn` text index for ASR transcript screening on video audio tracks.
        #[arg(long)]
        text_index: Option<PathBuf>,

        /// Number of video samples screened per parallel Rayon batch.
        #[arg(long, default_value_t = 512)]
        batch_size: usize,

        /// Minimum matched keyframes within `window_ms` to flag a temporal match (default: 3).
        #[arg(long, default_value_t = 3)]
        min_matching_frames: usize,

        /// Temporal sliding window width in milliseconds (default: 10000; 0 disables time bound).
        #[arg(long, default_value_t = 10_000)]
        window_ms: u64,

        /// Max keyframe pHash-64 Hamming distance (default: 4).
        #[arg(long, default_value_t = 4)]
        max_hamming: u32,

        /// Minimum keyframe/audio vector cosine similarity (default: 0.92).
        #[arg(long, default_value_t = 0.92)]
        cosine_threshold: f32,
    },

    /// Print manifest counts, sibling `.vdecn`/`.adecn` flags, and SHA-256 digest of a video index bundle.
    Inspect {
        /// Path to the persisted video index bundle directory.
        index: PathBuf,
    },
}

#[derive(Deserialize)]
struct JsonlKeyframeEval {
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    phash64: Option<u64>,
    #[serde(default)]
    embedding: Option<Vec<f32>>,
}

#[derive(Deserialize)]
struct JsonlAudioEval {
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    fingerprints: Option<Vec<u32>>,
    #[serde(default)]
    embedding: Option<Vec<f32>>,
}

#[derive(Deserialize)]
struct JsonlEvalVideo {
    label: String,
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    keyframes: Vec<JsonlKeyframeEval>,
    #[serde(default)]
    audio: Option<JsonlAudioEval>,
}

#[derive(Deserialize)]
struct JsonlVideoFrameSample {
    timestamp_ms: u64,
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    phash64: Option<u64>,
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

#[derive(Deserialize)]
struct JsonlVideoSample {
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    keyframes: Vec<JsonlVideoFrameSample>,
    #[serde(default)]
    audio: Option<JsonlAudioSample>,
}

#[derive(Serialize)]
struct VideoBuildSummary {
    output_dir: String,
    eval_video_count: u64,
    has_keyframes_vdecn: bool,
    has_audio_adecn: bool,
}

#[derive(Serialize)]
struct VideoInspectOutput {
    bundle_dir: String,
    sha256: String,
    exact_count: u64,
    eval_video_count: u64,
    unique_labels: usize,
    has_keyframes_vdecn: bool,
    has_audio_adecn: bool,
}

pub fn run_video(cmd: VideoCommands) -> Result<()> {
    match cmd {
        VideoCommands::Build { input, output } => {
            let mut idx = VideoDecontamIndex::new(VideoConfig::default(), None, None, None)?;

            read_jsonl_records(&input, |rec: JsonlEvalVideo| {
                let sha256 = rec.sha256.as_deref().map(parse_sha256_hex).transpose()?;

                let mut keyframes = Vec::with_capacity(rec.keyframes.len());
                for kf in rec.keyframes {
                    keyframes.push(EvalImage {
                        label: rec.label.clone(),
                        sha256: kf.sha256.as_deref().map(parse_sha256_hex).transpose()?,
                        phash64: kf.phash64,
                        embedding: kf.embedding,
                        ..Default::default()
                    });
                }

                let audio = match rec.audio {
                    Some(a) => Some(EvalAudio {
                        label: rec.label.clone(),
                        sha256: a.sha256.as_deref().map(parse_sha256_hex).transpose()?,
                        fingerprints: a.fingerprints,
                        embedding: a.embedding,
                        ..Default::default()
                    }),
                    None => None,
                };

                idx.add_eval_video(&EvalVideo {
                    label: rec.label,
                    sha256,
                    keyframes,
                    audio,
                    ..Default::default()
                })
            })?;

            idx.save_to_dir(&output)?;
            let manifest = VddecnReader::open(output.join(VIDEO_CONTAINER_FILE))?;
            let meta = manifest.metadata();
            let summary = VideoBuildSummary {
                output_dir: output.display().to_string(),
                eval_video_count: meta.eval_video_count,
                has_keyframes_vdecn: meta.has_keyframes_vdecn,
                has_audio_adecn: meta.has_audio_adecn,
            };
            println!("{}", serde_json::to_string_pretty(&summary)?);
            Ok(())
        }

        VideoCommands::Check {
            index,
            input,
            output,
            text_index,
            batch_size,
            min_matching_frames,
            window_ms,
            max_hamming,
            cosine_threshold,
        } => {
            let cfg = VideoConfig {
                check_exact_sha256: true,
                keyframes: Some(TemporalKeyframeConfig {
                    min_matching_frames,
                    window_ms: (window_ms > 0).then_some(window_ms),
                    vision: VisionConfig {
                        check_exact_sha256: true,
                        phash: Some(PhashConfig {
                            max_hamming_distance: max_hamming,
                        }),
                        vector: Some(VectorConfig { cosine_threshold }),
                    },
                }),
                audio: Some(AudioConfig::default()),
            };
            let attached_text = text_index
                .map(|p| TextDecontamIndex::open(p).map(Arc::new))
                .transpose()?;
            let idx = MmapVideoIndex::open(&index, cfg, attached_text)?;

            run_jsonl_check_batches(
                &input,
                output.as_deref(),
                batch_size,
                idx.index_sha256(),
                |rec: JsonlVideoSample| {
                    let sha256 = rec.sha256.as_deref().map(parse_sha256_hex).transpose()?;
                    let mut keyframes = Vec::with_capacity(rec.keyframes.len());
                    for kf in rec.keyframes {
                        keyframes.push(VideoFrame {
                            timestamp_ms: kf.timestamp_ms,
                            image: ImageSample {
                                sha256: kf.sha256.as_deref().map(parse_sha256_hex).transpose()?,
                                phash64: kf.phash64,
                                embedding: kf.embedding,
                                ..Default::default()
                            },
                        });
                    }
                    let audio = match rec.audio {
                        Some(a) => Some(AudioSample {
                            sha256: a.sha256.as_deref().map(parse_sha256_hex).transpose()?,
                            fingerprints: a.fingerprints,
                            embedding: a.embedding,
                            transcript: a.transcript,
                            ..Default::default()
                        }),
                        None => None,
                    };
                    Ok(VideoSample {
                        sha256,
                        keyframes,
                        audio,
                        ..Default::default()
                    })
                },
                |samples| idx.screen_batch(samples),
                |res| res.reasons,
            )
        }

        VideoCommands::Inspect { index } => {
            let reader = VddecnReader::open(index.join(VIDEO_CONTAINER_FILE))?;
            let h = reader.header();
            let m = reader.metadata();
            let info = VideoInspectOutput {
                bundle_dir: index.display().to_string(),
                sha256: reader.sha256_hex().to_owned(),
                exact_count: h.exact_count,
                eval_video_count: m.eval_video_count,
                unique_labels: m.labels.len(),
                has_keyframes_vdecn: m.has_keyframes_vdecn,
                has_audio_adecn: m.has_audio_adecn,
            };
            println!("{}", serde_json::to_string_pretty(&info)?);
            Ok(())
        }
    }
}
