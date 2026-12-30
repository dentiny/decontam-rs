use xxhash_rust::xxh3::xxh3_64;

/// Normalize text for decontamination:
/// - lowercases Unicode characters
/// - replaces punctuation / symbols with ASCII spaces while preserving Unicode alphanumerics
/// - collapses consecutive whitespace into single ASCII spaces
pub fn normalize_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = true;

    for ch in input.chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                out.push(lower);
            }
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }

    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Normalize text and split into whitespace-delimited tokens.
pub fn tokenize(input: &str) -> Vec<String> {
    let norm = normalize_text(input);
    if norm.is_empty() {
        return Vec::new();
    }
    norm.split(' ').map(str::to_owned).collect()
}

/// Compact alphanumeric-only lowercase stream used for wrapped-paragraph matching,
/// making it resilient to PDF/web soft line breaks and whitespace reflows.
pub fn compact_alnum(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                out.push(lower);
            }
        }
    }
    out
}

/// Normalize a URL for exact-URL matching (strip scheme, `www.`, query/fragment, trailing `/`, lowercase).
pub fn normalize_url(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lower = trimmed.to_ascii_lowercase();
    let without_scheme = lower
        .strip_prefix("https://")
        .or_else(|| lower.strip_prefix("http://"))
        .unwrap_or(&lower);
    let without_www = without_scheme
        .strip_prefix("www.")
        .unwrap_or(without_scheme);
    let without_frag = without_www.split('#').next().unwrap_or(without_www);
    let without_query = without_frag.split('?').next().unwrap_or(without_frag);
    without_query.trim_end_matches('/').to_owned()
}

/// Normalize a repository slug (`owner/repo`), stripping common host prefixes and `.git`.
pub fn normalize_repo(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        return String::new();
    }
    let stripped = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .unwrap_or(&trimmed);
    let stripped = stripped
        .strip_prefix("github.com/")
        .or_else(|| stripped.strip_prefix("gitlab.com/"))
        .or_else(|| stripped.strip_prefix("huggingface.co/datasets/"))
        .or_else(|| stripped.strip_prefix("huggingface.co/"))
        .unwrap_or(stripped);
    let stripped = stripped.trim_matches('/');
    stripped.strip_suffix(".git").unwrap_or(stripped).to_owned()
}

/// Deterministic 64-bit hash (`XXH3-64`) for a string slice.
#[inline]
pub fn hash_str_u64(s: &str) -> u64 {
    xxh3_64(s.as_bytes())
}

/// Deterministic 64-bit hash of a token slice joined by single ASCII spaces.
pub fn hash_tokens_u64(tokens: &[String]) -> u64 {
    let total_len: usize =
        tokens.iter().map(String::len).sum::<usize>() + tokens.len().saturating_sub(1);
    let mut buf = Vec::with_capacity(total_len);
    for (idx, tok) in tokens.iter().enumerate() {
        if idx > 0 {
            buf.push(b' ');
        }
        buf.extend_from_slice(tok.as_bytes());
    }
    xxh3_64(&buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_punctuation_case_and_spaces() {
        assert_eq!(
            normalize_text("  Hello,   WORLD!!  What's 2+2? "),
            "hello world what s 2 2"
        );
    }

    #[test]
    fn normalizes_unicode_text() {
        assert_eq!(normalize_text("  Café — naïve, 2026! "), "café naïve 2026");
        assert_eq!(normalize_text("测试：第一题。"), "测试 第一题");
    }

    #[test]
    fn tokenizes_empty_and_normal_text() {
        assert!(tokenize("   !!! --- ").is_empty());
        assert_eq!(
            tokenize("Alpha, Beta; Gamma."),
            vec!["alpha", "beta", "gamma"]
        );
    }

    #[test]
    fn compact_alnum_ignores_linebreaks_and_punctuation() {
        let a = "If x + 2 = 5,\nwhat is x?";
        let b = "If  x+2=5, what is   x?";
        assert_eq!(compact_alnum(a), compact_alnum(b));
        assert_eq!(compact_alnum(a), "ifx25whatisx");
    }

    #[test]
    fn normalizes_urls() {
        assert_eq!(
            normalize_url("HTTPS://www.Example.COM/path/to/page/?a=1#top"),
            "example.com/path/to/page"
        );
        assert_eq!(normalize_url("http://example.com///"), "example.com");
        assert_eq!(normalize_url("   "), "");
    }

    #[test]
    fn normalizes_repos() {
        assert_eq!(
            normalize_repo("https://github.com/OpenAI/HumanEval.git/"),
            "openai/humaneval"
        );
        assert_eq!(
            normalize_repo("https://huggingface.co/datasets/openai/gsm8k"),
            "openai/gsm8k"
        );
        assert_eq!(normalize_repo("  owner/repo  "), "owner/repo");
    }

    #[test]
    fn hash_tokens_matches_joined_string_hash() {
        let toks = tokenize("The quick brown fox jumps");
        assert_eq!(
            hash_tokens_u64(&toks),
            hash_str_u64("the quick brown fox jumps")
        );
        assert_eq!(hash_tokens_u64(&[]), hash_str_u64(""));
    }
}
