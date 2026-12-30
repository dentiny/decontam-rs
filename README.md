# decontam-rs

Fast, fail-closed **text, vision, audio, and video** benchmark decontamination library and CLI in Rust.

- **Text (`decontam-text`)**: compiles evaluation / holdout corpora into a compact, sorted `.decn` binary index with 16-bit prefix buckets so multiple worker processes share one read-only copy through OS Page Cache.
- **Vision (`decontam-vision`)**: 3-layer image funnel — exact byte SHA-256, pure-Rust 2D-DCT `pHash-64` (`POPCNT` Hamming + 4-band MIH), and contiguous L2-normalized semantic vectors — backed by `.vdecn` `mmap`.
- **Audio (`decontam-audio`)**: 4-layer audio funnel — exact byte SHA-256, pure-Rust FFT Haitsma-Kalker acoustic sub-fingerprints with Shazam-style time-offset voting, L2 audio embeddings, and `.decn` ASR transcript bridging — backed by `.adecn` `mmap`.
- **Video (`decontam-video`)**: 3-layer video funnel — exact byte SHA-256, temporal sliding-window keyframe consensus over `decontam-vision` (suppressing single-frame false positives), and audio/ASR track screening over `decontam-audio`.
- **Arrow (`decontam-arrow`)**: standalone zero-copy Apache Arrow `RecordBatch` operators (`arrow-array` / `arrow-schema` v59, zero Parquet dependencies) supporting all four modalities via the object-safe `RecordBatchScreener` trait.

## Workspace Architecture & Core Traits

`decontam-rs` is organized as a Cargo workspace with an acyclic crate graph and a single `unsafe` `mmap` call site centralized in `decontam-core`:

```text
decontam-core      (DecontamError, IndexFormat, MappedContainer, MmapIndexReader,
                    ScreeningOutcome, DecontamScreener, RowAnnotation, VectorIndex)
      ▲
      ├── decontam-norm     (1 dep: xxhash-rust — TextNormalizer, TokenizedText, TokenSpan)
      │         ▲
      │         └── decontam-text    (.decn mmap + 16-bit PrefixBuckets)
      │                  ▲
      ├── decontam-vision (2D-DCT pHash-64 + CSR 4-band MIH, .vdecn mmap)
      │         ▲        │
      ├── decontam-audio  (FFT acoustic fingerprints, .adecn mmap, .decn ASR bridge)
      │         ▲        ▲
      ├── decontam-video  (temporal keyframe consensus + audio/ASR, .vddecn bundle)
      │                  ▲
      ├── decontam-arrow  (zero-copy RecordBatchScreener across all 4 modalities)
      └── decontam-rs     (root facade crate + `decontam` CLI + release benchmark)
```

Key traits:
- `IndexFormat` / `MmapIndexReader` (`decontam-core`): unified 64-byte header + atomic temp-file/rename writer + fail-closed read-only `mmap` reader shared by `.decn`, `.vdecn`, `.adecn`, and `.vddecn`.
- `ScreeningOutcome` / `DecontamScreener` (`decontam-core`): uniform screening and lock-free Rayon batching across all 7 indexes, paired with cross-modality monotonic `annotate_monotonic`.
- `RecordBatchScreener` (`decontam-arrow`): object-safe (`Box<dyn RecordBatchScreener>`) zero-copy Arrow operator across Text, Vision, Audio, and Video.

## Text Decontamination: How It Works

Text decontamination runs in two phases: **offline `.decn` index building** and **online read-only `mmap` screening**.

### 1. Normalization & Zero-Copy Tokenization

Both build and query paths share the same versioned `TextNormalizer` (`norm-v1`):

- **Word stream (`TokenizedText`)**: Unicode lowercase, replace punctuation/symbols with single ASCII spaces, collapse whitespace. Rather than allocating a `Vec<String>`, `TokenizedText` stores one contiguous `buf: String` plus `spans: Vec<TokenSpan>` (`{ start, end }`). Because adjacent tokens are separated by a single space, any sliding `n`-gram window is an `O(1)` slice `&buf[spans[i].start .. spans[i + n - 1].end]` hashed directly with `XXH3-64` — **zero per-token or per-ngram heap allocations**.
- **Compact character stream (`compact_alnum`)**: strips all whitespace, line breaks, hyphens, and punctuation, leaving only lowercase Unicode alphanumerics.
- **Source identifiers**: URLs strip scheme, `www.`, query/fragment, and trailing `/`; repository slugs strip host prefixes and `.git`.

### 2. Long Text Processing (`tokens.len() >= ngram.order`)

Long benchmark items produce **two independent sorted `u64` hash sections**:

1. **Word-Level Sliding N-Gram (`NgramConfig`, default `order = 13`)**
   - Slides a window of `N` consecutive tokens with stride `1` (`len - N + 1` hashes; e.g., a 14-word item produces 2 hashes).
   - At query time, every sliding `N`-gram of a training document is binary-searched in the `mmap` n-gram section. Any single hit flags `NgramMatch(N)`.
2. **Character-Level Wrapped Paragraph (`WrappedParagraphConfig`, default `window = 80`, `stride = 20`)**
   - Catches cases where word boundaries are broken and n-grams miss:
     - PDF hyphenated line breaks (`alti-\ntude` splits one word into two)
     - OCR dropped spaces (`fourhundred` merges two words into one)
     - Whitespace-free languages (e.g., CJK)
   - Offline: samples 80-character windows over `compact_alnum` every 20 characters (plus a trailing window `[len - 80 .. len]` so suffixes are never missed) and drops high-frequency boilerplate (`doc_freq > max_doc_freq`).
   - Online: slides with **stride 1 character** over `compact_alnum`. Any matching span of `>= window + stride` (`>= 100`) characters is guaranteed to align with at least one offline-sampled window.

### 3. Short Text Processing (`tokens.len() < ngram.order`)

Questions shorter than `N` words (e.g., `"What is the capital of France?"` — 6 tokens) cannot form a 13-gram. `decontam-rs` handles them in two ways:

1. **Question + Choices Combination**: if multiple-choice `choices` are present, concatenates question + choices and indexes the combined text into the n-gram and wrapped-paragraph sections.
2. **Two-Stage Short-Item Fallback (`ShortItemConfig`)**:
   - Filters out noisy/generic short strings using three gates: `3 <= tokens < 64`, normalized length `>= min_chars` (default `15`), and `doc_freq <= max_doc_freq` (default `3`, dropping repeated prompts like `"Choose the correct answer below"`).
   - Stores three structures:
     - `short_prefix3`: sorted `u64` hashes of the first 3 tokens
     - `short_full`: sorted `u64` hashes of the full short question
     - `short_lengths_mask`: a 64-bit bitmask recording which token lengths actually exist in the index
   - At query time, for each token offset `i` in a training document:
     1. Probe `window_hash(i, 3)` in `short_prefix3` — rejects ~99.9% of positions in one lookup.
     2. Only on a 3-token prefix hit, iterate the set bits of `short_lengths_mask` and verify `window_hash(i, len)` in `short_full`.

### 4. Source Metadata & Canary Checks

Alongside text checks, each document is checked against:
- **Holdout patterns**: case-insensitive substring rules on `dataset`, `url`, and `repo`.
- **Exact URLs**: sorted `u64` hash lookup of normalized benchmark URLs.
- **Eval repositories**: sorted lookup of normalized `owner/repo` slugs.
- **Canaries**: exact substring checks for benchmark canary strings.

### 5. `.decn` Binary Format, `mmap` Sharing & Monotonic Annotation

- **Atomic writes**: `.decn` files are written to a unique temp file, flushed + `sync_all`, and atomically renamed into place.
- **Fail-closed `mmap` reads**: `DecnReader` validates magic (`DECNRS01`), exact file length (rejecting truncation or trailing bytes), JSON metadata, and `normalizer_version` before serving queries. Multiple worker processes mapping the same local `.decn` file share one copy of physical memory via OS Page Cache, and `screen_batch` parallelizes across CPU cores with Rayon without locks.
- **Non-destructive, monotonic flagging**: `annotate_monotonic` tags rows with `excluded` / `passed`, `reasons`, and the cached `index_sha256` receipt rather than dropping rows. An already-excluded or failed row can never be flipped back to clean.

## Vision Decontamination: How It Works

Unlike text, raw image bytes change completely on JPEG re-encoding, resizing, or cropping. `VisionDecontamIndex` runs a **3-layer funnel** from cheapest to most semantically resilient, with each optional layer controlled via `Option<...>` in `VisionConfig`:

### Layer 1: Exact Byte SHA-256
- `O(1)` lookup on the 32-byte SHA-256 digest of encoded image bytes (`raw_bytes` or precomputed `sha256`).
- Immediately catches verbatim duplicates with zero false positives.

### Layer 2: Pure-Rust 2D-DCT Perceptual Hash (`pHash-64` + `PhashIndex`)
- **Hash computation (`compute_dct_phash64`)**:
  1. Bilinear downscale of grayscale pixels to `32 × 32`.
  2. Separable 2D DCT-II computing only the top-left `8 × 8` low-frequency block (discarding high-frequency JPEG artifacts and noise).
  3. Exclude DC `[0][0]` (overall image brightness) and threshold the remaining 63 AC coefficients against their median to pack a `u64` — invariant to resizing, re-encoding, and brightness/contrast shifts.
- **Hamming distance**: `(a ^ b).count_ones()` compiles to a single hardware `POPCNT` instruction.
- **Multi-Index Hashing (MIH) acceleration**: splits each 64-bit hash into four 16-bit inverted buckets. For `max_hamming_distance <= 3`, by the pigeonhole principle at least one 16-bit band must match identically, reducing search to 4 hash-table lookups. For `max_hamming_distance >= 4`, falls back to a contiguous `Vec<u64>` `POPCNT` scan for 100% exact recall.

### Layer 3: Semantic Vector Cosine Similarity (`VectorIndex`)
- Catches **crops, borders, screenshots, and watermarks** where both exact bytes and whole-image `pHash` fail.
- Stores L2-normalized benchmark embeddings (e.g., CLIP / SigLIP / DINOv2) in a single flat row-major `Vec<f32>` (`[M, dim]`) for cache-friendly, SIMD auto-vectorized dot products (`a · b >= cosine_threshold`, default `0.92`).
- Fail-closed on dimension mismatches, zero-norm vectors, and `NaN`/`Inf` values, with lock-free Rayon batching (`screen_batch`).

### `.vdecn` Persistence & Multi-Process `mmap` Sharing
- `VisionDecontamIndex::save_to_path` atomically writes a `.vdecn` (`VDECN001`) binary index with string-interned labels (`u32` IDs), sorted 32-byte SHA-256 digests, `u64` pHashes, and row-major L2-normalized `f32` vectors.
- `MmapVisionIndex::open` maps `.vdecn` read-only with fail-closed validation and runs SHA-256 binary search, `POPCNT` pHash scanning, and `f32` dot products directly over OS Page Cache without copying embeddings onto the heap.

## Audio Decontamination: How It Works

Unlike static images, audio is a time-series waveform where a short benchmark utterance may be embedded anywhere inside a long recording, or re-spoken by a different speaker. `AudioDecontamIndex` runs a **4-layer funnel**:

1. **Layer 1: Exact Byte SHA-256** — `O(1)` verbatim file copy detection.
2. **Layer 2: Pure-Rust Acoustic Sub-Fingerprinting (`AcousticFingerprintIndex`)**
   - Linearly resamples mono PCM to `16 kHz`, applies Hann-windowed `512`-sample frames (`256`-sample hop = 16 ms), runs an in-place radix-2 Cooley-Tukey FFT, and aggregates power across 33 log-spaced bands (`300..7500 Hz`).
   - Computes Haitsma-Kalker second-order energy differences `(E[t][b] - E[t][b+1]) - (E[t-1][b] - E[t-1][b+1]) > 0` (`1 u32` per frame) — mathematically invariant to uniform volume scaling and resilient to lossy re-encoding and mild noise.
   - Indexes each `u32` by its two 16-bit halves, votes on `offset = query_frame - eval_frame` (Shazam-style alignment to catch sub-clips embedded inside long audio), and verifies contiguous windows with `POPCNT` Bit-Error Rate (`BER <= max_bit_error_rate`).
3. **Layer 3: Semantic Audio Vector Cosine Similarity** — reuses `VectorIndex` for CLAP / WavLM / Whisper encoder embeddings.
4. **Layer 4: ASR Transcript Bridge** — optionally attaches an `Arc<TextDecontamIndex>` so speech transcripts pass directly through the `.decn` 13-gram / short-item / wrapped-paragraph text engine, catching re-recorded speech even when the raw waveform is completely different.

### `.adecn` Persistence & Multi-Process `mmap` Sharing
- `AudioDecontamIndex::save_to_path` atomically writes an `.adecn` (`ADECN001`) binary index storing string-interned labels, sorted 32-byte SHA-256 digests, clip descriptors + flat `u32` acoustic frames, and row-major L2-normalized `f32` vectors.
- `MmapAudioIndex::open` validates and maps `.adecn` read-only via OS Page Cache, keeping SHA-256, acoustic `u32` BER checks, and `f32` dot products zero-copy while optionally attaching a `.decn` `TextDecontamIndex` for Layer 4 ASR transcript screening.

## Video Decontamination: How It Works

`VideoDecontamIndex` composes `decontam-vision` and `decontam-audio` into a **3-layer video funnel**:

1. **Layer 1: Exact Video SHA-256** — `O(1)` detection of verbatim `.mp4`/`.mkv`/`.webm` copies.
2. **Layer 2: Temporal Sliding-Window Keyframe Consensus (`TemporalKeyframeConfig`)**
   - Screens sampled keyframes through `VisionDecontamIndex` (Exact SHA-256, `pHash-64`, semantic vectors), grouping hits by benchmark video label and timestamp (`timestamp_ms`).
   - Runs an `O(K log K)` two-pointer sliding window requiring at least `min_matching_frames` (default `3`) distinct frames matching the **same** benchmark video within `window_ms` (default `10_000` ms) — suppressing stray single-frame false positives (black fades, title cards, logos) while catching embedded benchmark clips inside long videos.
3. **Layer 3: Audio Track & ASR Transcript Screening** — routes the video's audio track and optional ASR transcript through `AudioDecontamIndex` + `.decn` `TextDecontamIndex`, catching visually re-edited or dubbed copies.

## Zero-Copy Arrow Integration (`decontam-arrow`)

`decontam-arrow` depends only on `arrow-array` and `arrow-schema` (v59, zero Parquet dependencies) so it plugs directly into Lance, Polars, DataFusion, DuckDB, or PyArrow pipelines:

- **Zero-copy input reads**: borrows `&str` directly from `Utf8` / `LargeUtf8` / `Utf8View` (`DocumentRef`), `&[f32]` directly from `FixedSizeList(Float32)`, `&[u32]` from `List(UInt32)` (audio sub-fingerprints), and `&[u64]` from `List(UInt64)` (video keyframe timestamps & pHashes).
- **Zero-copy column preservation**: all original input columns are forwarded via `Arc::clone` (0 bytes copied), appending only lightweight `contaminated` (`BooleanArray`), `decontam_reasons` (`StringArray`), and optional `decontam_index_sha256` (`StringArray`) columns.
- **Polymorphic dispatch**: `TextBatchScreener`, `VisionBatchScreener`, `AudioBatchScreener`, and `VideoBatchScreener` all implement `RecordBatchScreener` (`Send + Sync`, object-safe for `Box<dyn RecordBatchScreener>`).

## Measured Performance

Run on Apple Silicon with `cargo run --release --example bench` (100% safe Rust lookup & SIMD paths):

| Workload | Baseline | Optimized (`decontam-rs`) | Speedup / Throughput |
|---|---|---|---|
| `u64` sorted `mmap` lookup (2M entries, 15.3 MiB) | Plain binary search (`147.3 ns`) | **16-bit `PrefixBuckets`** (256 KiB, `40.8 ns`) | **3.61x** (`24.5 M lookups/s`) |
| Vision `pHash-64` search (100k hashes, `Hamming <= 3`) | Linear `POPCNT` (`112.8 µs`) | **CSR 4-band MIH** (0.94 ms build, `0.33 µs`) | **345.3x** (`3.06 M queries/s`) |
| Mapped `f32` cosine dot product (`10k × 512-dim`) | Scalar loop (`11.9 GiB/s`) | **8-wide SIMD-friendly** (`32.8 GiB/s`) | **2.76x** (`17.2 M dots/s`) |
| Text `.decn` end-to-end (13-gram + wrapped) | Single core (`42.5 MiB/s`) | **Rayon parallel** (`461.4 MiB/s`) | **10.85x** (`251k docs/s`) |
| Vision `.vdecn` `mmap` end-to-end (`5k × 256-dim`) | — | **Rayon + CSR MIH + 8-wide dot** | **150.7k images/s** (`0.01 ms/img`) |
| Audio FFT acoustic fingerprint (`5s @ 16kHz`) | — | **Pure-Rust radix-2 FFT** (`1.07 ms`) | **4,661x realtime** (`0.02 ms` query) |

## CLI Quickstart

### Text (`.decn`)

```bash
# 1. Build a .decn mmap index from a JSONL benchmark file
cargo run --release -- build \
  --input eval.jsonl \
  --output bench.decn \
  --ngram-order 13 \
  --holdout-pattern mmlu_test

# 2. Inspect header counts and SHA-256 receipt
cargo run --release -- inspect bench.decn

# 3. Screen a JSONL training corpus in parallel with Rayon
cargo run --release -- check \
  --index bench.decn \
  --input corpus.jsonl \
  --output results.jsonl
```

### Vision (`.vdecn`)

```bash
# 1. Build a .vdecn mmap index from a JSONL image manifest (sha256 / phash64 / embedding)
cargo run --release -- vision build \
  --input eval_images.jsonl \
  --output vision.vdecn

# 2. Inspect header counts, embedding dim, and SHA-256 receipt
cargo run --release -- vision inspect vision.vdecn

# 3. Screen a JSONL image sample manifest in parallel via read-only mmap + Rayon
cargo run --release -- vision check \
  --index vision.vdecn \
  --input samples.jsonl \
  --output vision_results.jsonl \
  --max-hamming 4 \
  --cosine-threshold 0.92
```

### Audio (`.adecn`)

```bash
# 1. Build an .adecn mmap index from a JSONL audio manifest (sha256 / fingerprints / embedding)
cargo run --release -- audio build \
  --input eval_audio.jsonl \
  --output audio.adecn

# 2. Inspect clip/frame counts, embedding dim, and SHA-256 receipt
cargo run --release -- audio inspect audio.adecn

# 3. Screen a JSONL audio manifest in parallel via read-only mmap + optional .decn ASR bridge
cargo run --release -- audio check \
  --index audio.adecn \
  --text-index bench.decn \
  --input audio_samples.jsonl \
  --output audio_results.jsonl
```

### Video (`video.vddecn` + `keyframes.vdecn` + `audio.adecn` Bundle)

```bash
# 1. Build a self-contained mmap video index bundle directory
cargo run --release -- video build \
  --input eval_videos.jsonl \
  --output video_bundle/

# 2. Inspect bundle manifest and SHA-256 receipt
cargo run --release -- video inspect video_bundle/

# 3. Screen a JSONL video manifest with temporal keyframe consensus + audio/ASR bridge
cargo run --release -- video check \
  --index video_bundle/ \
  --text-index bench.decn \
  --input video_samples.jsonl \
  --output video_results.jsonl \
  --min-matching-frames 3 \
  --window-ms 10000
```

## Library Quickstart

### Text

```rust
use decontam_rs::text::{
    BuilderConfig, Document, EvalItem, ScreenOptions, TextDecontamIndex, TextIndexBuilder,
};

let mut builder = TextIndexBuilder::new(BuilderConfig::default())?;
builder.add_eval_item(&EvalItem {
    text: "A satellite orbits Mars at an altitude of four hundred kilometers above the equator".into(),
    ..Default::default()
});
builder.write_to_path("bench.decn")?;

let index = TextDecontamIndex::open("bench.decn")?;
let result = index.screen(
    &Document {
        text: "Blog copy: orbits Mars at an altitude of four hundred kilometers above the equator".into(),
        ..Default::default()
    },
    &ScreenOptions::default(),
);
assert!(result.contaminated);
```

### Vision

```rust
use decontam_rs::vision::{
    EvalImage, ImageSample, VisionConfig, VisionDecontamIndex,
};

let mut index = VisionDecontamIndex::new(VisionConfig::default(), Some(4))?;
index.add_eval_image(&EvalImage {
    label: "mmmu_val_001".into(),
    raw_bytes: Some(b"eval-image-bytes".to_vec()),
    phash64: Some(0x1234_5678_9abc_def0),
    embedding: Some(vec![0.8, 0.6, 0.0, 0.0]),
    ..Default::default()
})?;

let result = index.screen(&ImageSample {
    embedding: Some(vec![0.79, 0.61, 0.05, 0.0]),
    ..Default::default()
})?;
assert!(result.contaminated);
```

### Audio

```rust
use std::sync::Arc;
use decontam_rs::audio::{AudioConfig, AudioDecontamIndex, AudioSample, EvalAudio, PcmAudio};
use decontam_rs::text::TextDecontamIndex;

let text_idx = Arc::new(TextDecontamIndex::open("bench.decn")?);
let mut index = AudioDecontamIndex::new(AudioConfig::default(), Some(4), Some(text_idx))?;
index.add_eval_audio(&EvalAudio {
    label: "librispeech_001".into(),
    pcm: Some(PcmAudio { samples: eval_pcm, sample_rate: 16_000 }),
    embedding: Some(vec![0.8, 0.6, 0.0, 0.0]),
    ..Default::default()
})?;

let result = index.screen(&AudioSample {
    transcript: Some("re-spoken benchmark utterance...".into()),
    ..Default::default()
})?;
assert!(result.contaminated);
```

### Arrow (`decontam-arrow`)

```rust
use std::sync::Arc;
use decontam_arrow::{RecordBatchScreener, TextBatchConfig, TextBatchScreener};
use decontam_text::TextDecontamIndex;

let index = Arc::new(TextDecontamIndex::open("bench.decn")?);
let screener: Box<dyn RecordBatchScreener> =
    Box::new(TextBatchScreener::new(index, TextBatchConfig::default()));

// Zero-copy: original Arrow columns are preserved via Arc::clone, appending `contaminated` & `decontam_reasons`.
let annotated_batch = screener.screen_record_batch(&input_batch)?;
```
