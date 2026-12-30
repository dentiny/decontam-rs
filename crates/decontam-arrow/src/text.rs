use arrow_array::RecordBatch;
use decontam_core::Result;
use decontam_text::{DocumentRef, ScreenOptions, TextDecontamIndex};
use rayon::prelude::*;

use crate::columns::{append_decontam_columns, StringColumnView};

/// Column-mapping configuration for screening a text Arrow [`RecordBatch`].
#[derive(Debug, Clone)]
pub struct TextBatchConfig {
    /// Required text column name (`Utf8`, `LargeUtf8`, or `Utf8View`; default `"text"`).
    pub text_col: String,
    /// Optional URL column name.
    pub url_col: Option<String>,
    /// Optional repository slug column name.
    pub repo_col: Option<String>,
    /// Optional source dataset name column.
    pub dataset_col: Option<String>,
    /// Name of the appended boolean contamination column (default `"contaminated"`).
    pub contaminated_col: String,
    /// Name of the appended JSON reasons string column (default `"decontam_reasons"`).
    pub reasons_col: String,
    /// Optional name of the appended index SHA-256 audit column (default `Some("decontam_index_sha256")`).
    pub index_sha256_col: Option<String>,
    /// Per-document defense switches.
    pub options: ScreenOptions,
}

impl Default for TextBatchConfig {
    fn default() -> Self {
        Self {
            text_col: "text".to_owned(),
            url_col: None,
            repo_col: None,
            dataset_col: None,
            contaminated_col: "contaminated".to_owned(),
            reasons_col: "decontam_reasons".to_owned(),
            index_sha256_col: Some("decontam_index_sha256".to_owned()),
            options: ScreenOptions::default(),
        }
    }
}

/// Screen a text Arrow [`RecordBatch`] zero-copy in parallel using Rayon and return a new
/// [`RecordBatch`] with all original columns preserved via `Arc::clone` plus appended
/// `contaminated`, `decontam_reasons`, and optional `decontam_index_sha256` columns.
pub fn screen_text_batch(
    index: &TextDecontamIndex,
    batch: &RecordBatch,
    cfg: &TextBatchConfig,
) -> Result<RecordBatch> {
    let text_col = StringColumnView::from_batch(batch, &cfg.text_col)?;
    let url_col = cfg
        .url_col
        .as_deref()
        .map(|name| StringColumnView::from_batch(batch, name))
        .transpose()?;
    let repo_col = cfg
        .repo_col
        .as_deref()
        .map(|name| StringColumnView::from_batch(batch, name))
        .transpose()?;
    let dataset_col = cfg
        .dataset_col
        .as_deref()
        .map(|name| StringColumnView::from_batch(batch, name))
        .transpose()?;

    let num_rows = batch.num_rows();
    let row_results: Vec<(bool, String)> = (0..num_rows)
        .into_par_iter()
        .map(|row| {
            let doc = DocumentRef {
                text: text_col.get(row).unwrap_or(""),
                url: url_col.as_ref().and_then(|c| c.get(row)),
                repo: repo_col.as_ref().and_then(|c| c.get(row)),
                dataset: dataset_col.as_ref().and_then(|c| c.get(row)),
            };
            let res = index.screen_ref(doc, &cfg.options);
            let reasons_json =
                serde_json::to_string(&res.reasons).unwrap_or_else(|_| "[]".to_owned());
            (res.contaminated, reasons_json)
        })
        .collect();

    append_decontam_columns(
        batch,
        &row_results,
        &cfg.contaminated_col,
        &cfg.reasons_col,
        cfg.index_sha256_col.as_deref(),
        index.index_sha256(),
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{BooleanArray, LargeStringArray, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use decontam_core::DecontamError;
    use decontam_text::{BuilderConfig, EvalItem, NgramConfig, TextIndexBuilder};
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn screens_large_utf8_batch_zero_copy_and_preserves_original_columns() {
        let dir = tempdir().unwrap();
        let idx_path = dir.path().join("eval.decn");

        let mut builder = TextIndexBuilder::new(BuilderConfig {
            ngram: NgramConfig { order: 6 },
            wrapped_paragraph: None,
            short_item: None,
        })
        .unwrap();
        builder.add_eval_item(&EvalItem {
            text: "A satellite orbits Mars at an altitude of four hundred kilometers".to_owned(),
            url: Some("https://eval.example.org/q1".to_owned()),
            ..Default::default()
        });
        builder.write_to_path(&idx_path).unwrap();
        let index = TextDecontamIndex::open(&idx_path).unwrap();

        let schema = Arc::new(Schema::new(vec![
            Field::new("text", DataType::LargeUtf8, true),
            Field::new("url", DataType::Utf8, true),
        ]));
        let text_arr = Arc::new(LargeStringArray::from(vec![
            Some("Clean Rust programming guide."),
            Some("Copied: satellite orbits Mars at an altitude of four hundred kilometers."),
            None,
        ]));
        let url_arr = Arc::new(StringArray::from(vec![
            Some("https://doc.rust-lang.org"),
            None,
            Some("http://www.eval.example.org/q1/"),
        ]));
        let batch = RecordBatch::try_new(schema, vec![text_arr, url_arr]).unwrap();

        let cfg = TextBatchConfig {
            url_col: Some("url".to_owned()),
            ..Default::default()
        };
        let out = screen_text_batch(&index, &batch, &cfg).unwrap();
        assert_eq!(out.num_rows(), 3);
        assert!(Arc::ptr_eq(out.column(0), batch.column(0)));
        assert!(Arc::ptr_eq(out.column(1), batch.column(1)));

        let contaminated = out
            .column_by_name("contaminated")
            .unwrap()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        assert!(!contaminated.value(0));
        assert!(contaminated.value(1));
        assert!(contaminated.value(2));

        let reasons = out
            .column_by_name("decontam_reasons")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(reasons.value(0), "[]");
        assert!(reasons.value(1).contains("ngram_match"));
        assert!(reasons.value(2).contains("exact_url"));
    }

    #[test]
    fn fails_closed_on_missing_column_or_wrong_type() {
        let dir = tempdir().unwrap();
        let idx_path = dir.path().join("empty.decn");
        TextIndexBuilder::new(BuilderConfig::default())
            .unwrap()
            .write_to_path(&idx_path)
            .unwrap();
        let index = TextDecontamIndex::open(&idx_path).unwrap();

        let schema = Arc::new(Schema::new(vec![Field::new(
            "text",
            DataType::Int64,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(arrow_array::Int64Array::from(vec![1, 2]))],
        )
        .unwrap();

        assert!(matches!(
            screen_text_batch(&index, &batch, &TextBatchConfig::default()),
            Err(DecontamError::InvalidConfig(_))
        ));
    }
}
