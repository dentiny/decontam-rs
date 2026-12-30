use std::hint::black_box;
use std::time::Instant;

use decontam_rs::audio::{compute_acoustic_fingerprints, AcousticConfig, AcousticFingerprintIndex};
use decontam_rs::norm::hash_str_u64;
use decontam_rs::text::format::{binary_search_le_u64, PrefixBuckets};
use decontam_rs::text::{
    BuilderConfig, Document, EvalItem, NgramConfig, ScreenOptions, TextDecontamIndex,
    TextIndexBuilder, WrappedParagraphConfig,
};
use decontam_rs::vision::{
    EvalImage, ImageSample, MmapVisionIndex, VisionConfig, VisionDecontamIndex,
};

fn main() {
    println!("=== decontam-rs Performance Benchmark ===\n");
    bench_prefix_buckets();
    bench_text_pipeline();
    bench_vision_mmap();
    bench_audio_fingerprint();
}

fn bench_prefix_buckets() {
    const TABLE_SIZE: usize = 2_000_000;
    const QUERIES: usize = 1_000_000;

    let mut hashes: Vec<u64> = (0..TABLE_SIZE as u64)
        .map(|i| {
            // Deterministic splitmix64 uniform hash generation
            let mut z = i.wrapping_add(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        })
        .collect();
    hashes.sort_unstable();
    hashes.dedup();

    let mut bytes = Vec::with_capacity(hashes.len() * 8);
    for &h in &hashes {
        bytes.extend_from_slice(&h.to_le_bytes());
    }

    let queries: Vec<u64> = (0..QUERIES as u64)
        .map(|i| {
            if i % 10 == 0 {
                hashes[(i as usize * 17) % hashes.len()]
            } else {
                hash_str_u64(&format!("miss-query-{i}"))
            }
        })
        .collect();

    let t_build = Instant::now();
    let buckets = PrefixBuckets::build(&bytes).unwrap();
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let mut hits_plain = 0usize;
    for &q in &queries {
        if binary_search_le_u64(black_box(&bytes), black_box(q)) {
            hits_plain += 1;
        }
    }
    let plain_sec = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let mut hits_bucket = 0usize;
    for &q in &queries {
        if buckets.contains(black_box(&bytes), black_box(q)) {
            hits_bucket += 1;
        }
    }
    let bucket_sec = t1.elapsed().as_secs_f64();
    assert_eq!(hits_plain, hits_bucket);

    println!(
        "[1] u64 Lookup Micro-Benchmark ({} entries = {:.1} MiB, {} queries)",
        hashes.len(),
        (bytes.len() as f64) / (1024.0 * 1024.0),
        QUERIES
    );
    println!("    PrefixBuckets build time : {build_ms:.2} ms (256 KiB)");
    println!(
        "    Plain binary_search      : {:.2} M lookups/s ({:.1} ns/lookup)",
        (QUERIES as f64 / plain_sec) / 1e6,
        plain_sec * 1e9 / QUERIES as f64
    );
    println!(
        "    16-bit PrefixBuckets     : {:.2} M lookups/s ({:.1} ns/lookup) -> {:.2}x speedup\n",
        (QUERIES as f64 / bucket_sec) / 1e6,
        bucket_sec * 1e9 / QUERIES as f64,
        plain_sec / bucket_sec
    );
}

fn bench_text_pipeline() {
    let dir = std::env::temp_dir().join(format!("decontam-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let idx_path = dir.join("bench.decn");

    let cfg = BuilderConfig {
        ngram: NgramConfig { order: 13 },
        wrapped_paragraph: Some(WrappedParagraphConfig::default()),
        short_item: None,
    };
    let mut builder = TextIndexBuilder::new(cfg).unwrap();
    for i in 0..20_000usize {
        builder.add_eval_item(&EvalItem {
            text: format!(
                "Benchmark problem {i}: compute the exact orbital velocity of spacecraft alpha {i} circling planet mars at altitude {} kilometers above equator",
                200 + (i % 900)
            ),
            ..Default::default()
        });
    }
    let summary = builder.write_to_path(&idx_path).unwrap();
    let index = TextDecontamIndex::open(&idx_path).unwrap();

    // Generate 2,000 realistic ~1.5 KB documents (~3 MB total)
    let docs: Vec<Document> = (0..2_000usize)
        .map(|i| {
            let mut text = String::with_capacity(1600);
            for p in 0..16 {
                text.push_str(&format!(
                    "Paragraph {p} of document {i} discusses distributed storage engines, memory mapped files, and zero copy slicing in Rust. "
                ));
            }
            if i % 20 == 0 {
                text.push_str("Benchmark problem 42: compute the exact orbital velocity of spacecraft alpha 42 circling planet mars at altitude 242 kilometers above equator.");
            }
            Document {
                text,
                ..Default::default()
            }
        })
        .collect();
    let total_mb: f64 = docs.iter().map(|d| d.text.len()).sum::<usize>() as f64 / (1024.0 * 1024.0);
    let opts = ScreenOptions::default();

    let t_seq = Instant::now();
    let seq_hits = docs
        .iter()
        .filter(|d| index.screen(d, &opts).contaminated)
        .count();
    let seq_sec = t_seq.elapsed().as_secs_f64();

    let t_par = Instant::now();
    let par_res = index.screen_batch(&docs, &opts);
    let par_hits = par_res.iter().filter(|r| r.contaminated).count();
    let par_sec = t_par.elapsed().as_secs_f64();
    assert_eq!(seq_hits, par_hits);

    println!(
        "[2] Text .decn End-to-End ({} ngrams, {} wrapped; {} docs = {:.2} MiB)",
        summary.ngram_count,
        summary.wrapped_count,
        docs.len(),
        total_mb
    );
    println!(
        "    Sequential : {:.1} MiB/s ({:.0} docs/s)",
        total_mb / seq_sec,
        docs.len() as f64 / seq_sec
    );
    println!(
        "    Rayon par  : {:.1} MiB/s ({:.0} docs/s, {:.2}x scaling)\n",
        total_mb / par_sec,
        docs.len() as f64 / par_sec,
        seq_sec / par_sec
    );

    let _ = std::fs::remove_dir_all(&dir);
}

fn bench_vision_mmap() {
    const NUM_EVAL: usize = 5_000;
    const DIM: usize = 256;
    const NUM_QUERIES: usize = 256;

    let dir = std::env::temp_dir().join(format!("decontam-vbench-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("bench.vdecn");

    let cfg = VisionConfig::default();
    let mut mem = VisionDecontamIndex::new(cfg.clone(), Some(DIM)).unwrap();
    for i in 0..NUM_EVAL {
        let mut emb = vec![0.01f32; DIM];
        emb[i % DIM] = 1.0;
        emb[(i * 7) % DIM] += 0.5;
        mem.add_eval_image(&EvalImage {
            label: format!("bench_{}", i % 20),
            phash64: Some((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
            embedding: Some(emb),
            ..Default::default()
        })
        .unwrap();
    }
    mem.save_to_path(&path).unwrap();
    let mmap_idx = MmapVisionIndex::open(&path, cfg).unwrap();

    let samples: Vec<ImageSample> = (0..NUM_QUERIES)
        .map(|i| {
            let mut emb = vec![0.01f32; DIM];
            emb[(i * 3) % DIM] = 1.0;
            ImageSample {
                phash64: Some(i as u64 * 12345),
                embedding: Some(emb),
                ..Default::default()
            }
        })
        .collect();

    let t = Instant::now();
    let res = mmap_idx.screen_batch(&samples).unwrap();
    let sec = t.elapsed().as_secs_f64();
    black_box(res);

    println!(
        "[3] Vision .vdecn mmap ({NUM_EVAL} eval images, {DIM}-dim f32 vectors, {NUM_QUERIES} queries)"
    );
    println!(
        "    Rayon mmap : {:.0} images/s ({:.2} ms/image)\n",
        NUM_QUERIES as f64 / sec,
        sec * 1000.0 / NUM_QUERIES as f64
    );

    let _ = std::fs::remove_dir_all(&dir);
}

fn bench_audio_fingerprint() {
    let sample_rate = 16_000u32;
    let duration_sec = 5.0f32;
    let n = (sample_rate as f32 * duration_sec) as usize;
    let pcm: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f32 / sample_rate as f32;
            0.5 * (2.0 * std::f32::consts::PI * (440.0 + 300.0 * t.sin()) * t).sin()
                + 0.3 * (2.0 * std::f32::consts::PI * 1600.0 * t).cos()
        })
        .collect();

    let t_fp = Instant::now();
    let fps = compute_acoustic_fingerprints(&pcm, sample_rate).unwrap();
    let fp_sec = t_fp.elapsed().as_secs_f64();

    let mut idx = AcousticFingerprintIndex::new();
    idx.insert(fps.clone(), "eval_clip_0");

    let t_q = Instant::now();
    let m = idx.query(&fps, &AcousticConfig::default());
    let q_ms = t_q.elapsed().as_secs_f64() * 1000.0;
    assert!(m.is_some());

    println!(
        "[4] Audio Acoustic Fingerprint ({duration_sec:.1}s @ 16kHz -> {} frames)",
        fps.len()
    );
    println!(
        "    FFT extract : {:.2} ms ({:.0}x realtime)",
        fp_sec * 1000.0,
        duration_sec as f64 / fp_sec
    );
    println!("    Offset query: {q_ms:.2} ms");
}
