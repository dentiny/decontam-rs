use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, LargeStringArray, RecordBatch, StringArray, StringViewArray,
};
use arrow_schema::{DataType, Field, Schema};
use decontam_core::{DecontamError, Result};
use decontam_text::{DocumentRef, ScreenOptions, TextDecontamIndex};
use rayon::prelude::*;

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

/// Zero-copy borrowed view over Arrow `Utf8`, `LargeUtf8`, or `Utf8View` columns.
enum StringColumnView<'a> {
    Utf8(&'a StringArray),
    LargeUtf8(&'a LargeStringArray),
    Utf8View(&'a StringViewArray),
}

impl<'a> StringColumnView<'a> {
    fn from_batch(batch: &'a RecordBatch, col_name: &str) -> Result<Self> {
        let col = batch.column_by_name(col_name).ok_or_else(|| {
            DecontamError::InvalidConfig(format!("missing Arrow column {col_name:?}"))
        })?;
        match col.data_type() {
            DataType::Utf8 => Ok(Self::Utf8(
                col.as_any()
                    .downcast_ref::<StringArray>()
                    .expect("Utf8 downcast"),
            )),
            DataType::LargeUtf8 => Ok(Self::LargeUtf8(
                col.as_any()
                    .downcast_ref::<LargeStringArray>()
                    .expect("LargeUtf8 downcast"),
            )),
            DataType::Utf8View => Ok(Self::Utf8View(
                col.as_any()
                    .downcast_ref::<StringViewArray>()
                    .expect("Utf8View downcast"),
            )),
            other => Err(DecontamError::InvalidConfig(format!(
                "column {col_name:?} must be Utf8, LargeUtf8, or Utf8View; got {other:?}"
            ))),
        }
    }

    #[inline]
    fn get(&self, row: usize) -> Option<&'a str> {
        match self {
            Self::Utf8(arr) => (!arr.is_null(row)).then(|| arr.value(row)),
            Self::LargeUtf8(arr) => (!arr.is_null(row)).then(|| arr.value(row)),
            Self::Utf8View(arr) => (!arr.is_null(row)).then(|| arr.value(row)),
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

    let contaminated_arr = BooleanArray::from_iter(row_results.iter().map(|(c, _)| Some(*c)));
    let reasons_arr = StringArray::from_iter_values(row_results.iter().map(|(_, r)| r.as_str()));

    let mut fields: Vec<Arc<Field>> = batch.schema().fields().iter().cloned().collect();
    let mut columns: Vec<ArrayRef> = batch.columns().to_vec();

    fields.push(Arc::new(Field::new(
        &cfg.contaminated_col,
        DataType::Boolean,
        false,
    )));
    columns.push(Arc::new(contaminated_arr));

    fields.push(Arc::new(Field::new(
        &cfg.reasons_col,
        DataType::Utf8,
        false,
    )));
    columns.push(Arc::new(reasons_arr));

    if let Some(sha_col) = &cfg.index_sha256_col {
        let sha = index.index_sha256();
        let sha_arr = StringArray::from_iter_values(std::iter::repeat_n(sha, num_rows));
        fields.push(Arc::new(Field::new(sha_col, DataType::Utf8, false)));
        columns.push(Arc::new(sha_arr));
    }

    let out_schema = Arc::new(Schema::new_with_metadata(
        fields,
        batch.schema().metadata().clone(),
    ));
    RecordBatch::try_new(out_schema, columns)
        .map_err(|err| DecontamError::InvalidConfig(format!("failed to build output batch: {err}")))
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;
    use decontam_text::{BuilderConfig, EvalItem, NgramConfig, TextIndexBuilder};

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
            None, // null text with matching URL
        ]));
        let url_arr = Arc::new(StringArray::from(vec![
            Some("https://doc.rust-lang.org"),
            None,
            Some("http://www.eval.example.org/q1/"),
        ]));
        let batch = RecordBatch::try_new(schema, vec![text_arr.clone(), url_arr.clone()]).unwrap();

        let cfg = TextBatchConfig {
            url_col: Some("url".to_owned()),
            ..Default::default()
        };
        let out = screen_text_batch(&index, &batch, &cfg).unwrap();
        assert_eq!(out.num_rows(), 3);
        // Original columns preserved zero-copy (exact same Arc pointers!)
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
