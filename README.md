# decontam-rs

Fast, read-only `mmap`-backed benchmark decontamination library and CLI in Rust.

`decontam-rs` compiles evaluation / holdout corpora into a compact, sorted `.decn` binary index so multiple worker processes on the same host share a single read-only copy through OS Page Cache and screen training corpora in parallel.

## How It Works

Decontamination runs in two phases: **offline index building** and **online read-only screening**.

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

## CLI Quickstart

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

## Library Quickstart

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

## Testing

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
```
