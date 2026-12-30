use std::hint::black_box;
use std::time::Instant;

use decontam_rs::audio::{compute_acoustic_fingerprints, AcousticConfig, AcousticFingerprintIndex};
use decontam_rs::core::{dot_product_le_f32, read_le_u64};
use decontam_rs::norm::hash_str_u64;
use decontam_rs::text::format::{binary_search_le_u64, PrefixBuckets};
use decontam_rs::text::{
    BuilderConfig, Document, EvalItem, NgramConfig, ScreenOptions, TextDecontamIndex,
    TextIndexBuilder, WrappedParagraphConfig,
};
use decontam_rs::vision::{
    hamming_distance, EvalImage, ImageSample, MmapVisionIndex, PhashMihBands, VisionConfig,
    VisionDecontamIndex,
};

fn main() {
    println!("=== decontam-rs Performance Benchmark ===\n");
    bench_prefix_buckets();
    bench_text_pipeline();
    bench_vision_mmap();
    bench_audio_fingerprint();
    bench_phash_csr_mih();
    bench_simd_dot_product();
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
    println!("    Offset query: {q_ms:.2} ms\n");
}

fn bench_phash_csr_mih() {
    const TABLE_SIZE: usize = 100_000;
    const QUERIES: usize = 2_000;

    let hashes: Vec<u64> = (0..TABLE_SIZE as u64)
        .map(|i| {
            let mut z = i.wrapping_add(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        })
        .collect();
    let mut bytes = Vec::with_capacity(TABLE_SIZE * 8);
    for &h in &hashes {
        bytes.extend_from_slice(&h.to_le_bytes());
    }

    let queries: Vec<u64> = (0..QUERIES)
        .map(|i| {
            if i % 5 == 0 {
                hashes[(i * 37) % TABLE_SIZE] ^ (1u64 << 3) ^ (1u64 << 21) ^ (1u64 << 44)
            } else {
                hash_str_u64(&format!("phash-miss-{i}"))
            }
        })
        .collect();

    let t_build = Instant::now();
    let mih = PhashMihBands::build(&bytes).unwrap();
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let mut lin_hits = 0usize;
    for &q in &queries {
        let mut hit = false;
        for i in 0..TABLE_SIZE {
            if hamming_distance(q, read_le_u64(black_box(&bytes), i)) <= 3 {
                hit = true;
                break;
            }
        }
        if hit {
            lin_hits += 1;
        }
    }
    let lin_sec = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let mut mih_hits = 0usize;
    for &q in &queries {
        if mih.query(black_box(&bytes), black_box(q), 3).is_some() {
            mih_hits += 1;
        }
    }
    let mih_sec = t1.elapsed().as_secs_f64();
    assert_eq!(lin_hits, mih_hits);

    println!(
        "[5] Vision pHash-64 Search ({TABLE_SIZE} hashes, {QUERIES} queries, max_hamming = 3)"
    );
    println!("    CSR 4-band MIH build : {build_ms:.2} ms");
    println!(
        "    Linear POPCNT scan   : {:.0} queries/s ({:.2} us/query)",
        QUERIES as f64 / lin_sec,
        lin_sec * 1e6 / QUERIES as f64
    );
    println!(
        "    CSR 4-band MIH       : {:.0} queries/s ({:.2} us/query) -> {:.1}x speedup\n",
        QUERIES as f64 / mih_sec,
        mih_sec * 1e6 / QUERIES as f64,
        lin_sec / mih_sec
    );
}

#[inline(never)]
fn scalar_dot_le_f32(query: &[f32], row_le_bytes: &[u8]) -> f32 {
    let mut sum = 0.0f32;
    for (&q, b) in query.iter().zip(row_le_bytes.chunks_exact(4)) {
        sum += q * f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    }
    sum
}

fn bench_simd_dot_product() {
    const NUM_VECS: usize = 10_000;
    const DIM: usize = 512;
    const PASSES: usize = 50;

    let query: Vec<f32> = (0..DIM).map(|i| ((i % 29) as f32 - 14.0) * 0.01).collect();
    let mut matrix_bytes = Vec::with_capacity(NUM_VECS * DIM * 4);
    for r in 0..NUM_VECS {
        for c in 0..DIM {
            let v = (((r + c) % 23) as f32 - 11.0) * 0.01;
            matrix_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let row_bytes = DIM * 4;

    let t0 = Instant::now();
    let mut sum0 = 0.0f32;
    for _ in 0..PASSES {
        for row in matrix_bytes.chunks_exact(row_bytes) {
            sum0 += scalar_dot_le_f32(black_box(&query), black_box(row));
        }
    }
    let scalar_sec = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let mut sum1 = 0.0f32;
    for _ in 0..PASSES {
        for row in matrix_bytes.chunks_exact(row_bytes) {
            sum1 += dot_product_le_f32(black_box(&query), black_box(row));
        }
    }
    let simd_sec = t1.elapsed().as_secs_f64();
    black_box((sum0, sum1));

    let total_dots = (NUM_VECS * PASSES) as f64;
    let total_gb = (matrix_bytes.len() * PASSES) as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "[6] Mapped f32 Cosine Dot Product ({NUM_VECS} x {DIM}-dim, {PASSES} passes = {:.2} GiB scanned)",
        total_gb
    );
    println!(
        "    Scalar loop          : {:.2} M dots/s ({:.1} GiB/s)",
        (total_dots / scalar_sec) / 1e6,
        total_gb / scalar_sec
    );
    println!(
        "    8-wide SIMD-friendly : {:.2} M dots/s ({:.1} GiB/s) -> {:.2}x speedup",
        (total_dots / simd_sec) / 1e6,
        total_gb / simd_sec,
        scalar_sec / simd_sec
    );
}
