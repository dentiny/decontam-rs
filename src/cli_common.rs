use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;
use serde::Serialize;

use decontam_rs::{DecontamError, Result, ScreeningOutcome};

/// Generic JSONL output row emitted by `decontam [vision|audio|video] check`.
#[derive(Serialize)]
pub struct CheckOutputRow<R: Serialize> {
    pub line: usize,
    pub contaminated: bool,
    pub reasons: Vec<R>,
    pub index_sha256: String,
}

/// Parse a 64-character lowercase/uppercase hexadecimal SHA-256 string into 32 raw bytes.
pub fn parse_sha256_hex(hex: &str) -> Result<[u8; 32]> {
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

/// Stream non-empty JSONL records from `path`, invoking `on_record` on each deserialized item.
pub fn read_jsonl_records<T: DeserializeOwned>(
    path: &Path,
    mut on_record: impl FnMut(T) -> Result<()>,
) -> Result<()> {
    let file = File::open(path).map_err(|source| DecontamError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let reader = BufReader::new(file);
    for line_res in reader.lines() {
        let line = line_res.map_err(|source| DecontamError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: T = serde_json::from_str(trimmed)?;
        on_record(rec)?;
    }
    Ok(())
}

/// Stream JSONL samples from `input` in chunks of `batch_size`, screen each chunk via
/// `screen_batch`, write JSONL [`CheckOutputRow`] records to `output` (or stdout), and
/// log a summary line to `stderr`.
pub fn run_jsonl_check_batches<Raw, Sample, Outcome, Reason>(
    input: &Path,
    output: Option<&Path>,
    batch_size: usize,
    index_sha256: &str,
    mut convert: impl FnMut(Raw) -> Result<Sample>,
    mut screen_batch: impl FnMut(&[Sample]) -> Result<Vec<Outcome>>,
    mut into_reasons: impl FnMut(Outcome) -> Vec<Reason>,
) -> Result<()>
where
    Raw: DeserializeOwned,
    Outcome: ScreeningOutcome,
    Reason: Serialize,
{
    if batch_size == 0 {
        return Err(DecontamError::InvalidConfig(
            "batch_size must be >= 1".to_owned(),
        ));
    }

    let in_file = File::open(input).map_err(|source| DecontamError::Io {
        path: input.to_path_buf(),
        source,
    })?;
    let reader = BufReader::new(in_file);

    let out_path_for_err = output
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("<stdout>"));
    let mut writer: Box<dyn Write> = match output {
        Some(path) => {
            let f = File::create(path).map_err(|source| DecontamError::Io {
                path: path.to_path_buf(),
                source,
            })?;
            Box::new(BufWriter::new(f))
        }
        None => Box::new(BufWriter::new(io::stdout().lock())),
    };

    let mut total = 0usize;
    let mut contaminated = 0usize;
    let mut batch_samples: Vec<Sample> = Vec::with_capacity(batch_size);
    let mut batch_lines: Vec<usize> = Vec::with_capacity(batch_size);

    let mut flush_batch = |samples: &mut Vec<Sample>,
                           lines: &mut Vec<usize>,
                           contaminated: &mut usize|
     -> Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        let results = screen_batch(samples)?;
        for (line_no, outcome) in lines.iter().zip(results) {
            let is_hit = outcome.is_contaminated();
            if is_hit {
                *contaminated += 1;
            }
            let row = CheckOutputRow {
                line: *line_no,
                contaminated: is_hit,
                reasons: into_reasons(outcome),
                index_sha256: index_sha256.to_owned(),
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
            path: input.to_path_buf(),
            source,
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let raw: Raw = serde_json::from_str(trimmed)?;
        batch_samples.push(convert(raw)?);
        batch_lines.push(i + 1);
        total += 1;

        if batch_samples.len() >= batch_size {
            flush_batch(&mut batch_samples, &mut batch_lines, &mut contaminated)?;
        }
    }
    flush_batch(&mut batch_samples, &mut batch_lines, &mut contaminated)?;
    writer.flush().map_err(|source| DecontamError::Io {
        path: out_path_for_err,
        source,
    })?;

    eprintln!(
        "screened={total} contaminated={contaminated} clean={} index_sha256={index_sha256}",
        total - contaminated
    );
    Ok(())
}
