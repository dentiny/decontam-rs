use std::sync::Arc;

use arrow_array::RecordBatch;
use decontam_audio::MmapAudioIndex;
use decontam_core::Result;
use decontam_text::TextDecontamIndex;
use decontam_video::MmapVideoIndex;
use decontam_vision::MmapVisionIndex;

use crate::audio::{screen_audio_batch, AudioBatchConfig};
use crate::text::{screen_text_batch, TextBatchConfig};
use crate::video::{screen_video_batch, VideoBatchConfig};
use crate::vision::{screen_vision_batch, VisionBatchConfig};

/// Object-safe, thread-safe Apache Arrow [`RecordBatch`] decontamination operator.
///
/// Implemented across all four modalities ([`TextBatchScreener`], [`VisionBatchScreener`],
/// [`AudioBatchScreener`], and [`VideoBatchScreener`]) so columnar engines (e.g. Lance,
/// DataFusion, Polars, or custom workers) can compose or dynamically dispatch screeners
/// via `Box<dyn RecordBatchScreener>` or `Arc<dyn RecordBatchScreener>`.
pub trait RecordBatchScreener: Send + Sync {
    /// Human-readable modality identifier (e.g. `"text"`, `"vision"`, `"audio"`, `"video"`).
    fn modality(&self) -> &'static str;

    /// SHA-256 hex digest of the underlying `mmap` decontamination index for audit receipts.
    fn index_sha256(&self) -> &str;

    /// Screen one Arrow [`RecordBatch`] zero-copy, returning a new batch with original
    /// columns preserved via `Arc::clone` and decontamination columns appended.
    fn screen_record_batch(&self, batch: &RecordBatch) -> Result<RecordBatch>;

    /// Screen a sequence of [`RecordBatch`]es in order.
    fn screen_record_batches(&self, batches: &[RecordBatch]) -> Result<Vec<RecordBatch>> {
        batches
            .iter()
            .map(|batch| self.screen_record_batch(batch))
            .collect()
    }
}

/// [`RecordBatchScreener`] adapter wrapping a shared [`TextDecontamIndex`] and [`TextBatchConfig`].
#[derive(Debug, Clone)]
pub struct TextBatchScreener {
    index: Arc<TextDecontamIndex>,
    config: TextBatchConfig,
}

impl TextBatchScreener {
    pub fn new(index: Arc<TextDecontamIndex>, config: TextBatchConfig) -> Self {
        Self { index, config }
    }

    pub fn config(&self) -> &TextBatchConfig {
        &self.config
    }
}

impl RecordBatchScreener for TextBatchScreener {
    fn modality(&self) -> &'static str {
        "text"
    }

    fn index_sha256(&self) -> &str {
        self.index.index_sha256()
    }

    fn screen_record_batch(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        screen_text_batch(&self.index, batch, &self.config)
    }
}

/// [`RecordBatchScreener`] adapter wrapping a shared [`MmapVisionIndex`] and [`VisionBatchConfig`].
#[derive(Debug, Clone)]
pub struct VisionBatchScreener {
    index: Arc<MmapVisionIndex>,
    config: VisionBatchConfig,
}

impl VisionBatchScreener {
    pub fn new(index: Arc<MmapVisionIndex>, config: VisionBatchConfig) -> Self {
        Self { index, config }
    }

    pub fn config(&self) -> &VisionBatchConfig {
        &self.config
    }
}

impl RecordBatchScreener for VisionBatchScreener {
    fn modality(&self) -> &'static str {
        "vision"
    }

    fn index_sha256(&self) -> &str {
        self.index.index_sha256()
    }

    fn screen_record_batch(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        screen_vision_batch(&self.index, batch, &self.config)
    }
}

/// [`RecordBatchScreener`] adapter wrapping a shared [`MmapAudioIndex`] and [`AudioBatchConfig`].
#[derive(Debug, Clone)]
pub struct AudioBatchScreener {
    index: Arc<MmapAudioIndex>,
    config: AudioBatchConfig,
}

impl AudioBatchScreener {
    pub fn new(index: Arc<MmapAudioIndex>, config: AudioBatchConfig) -> Self {
        Self { index, config }
    }

    pub fn config(&self) -> &AudioBatchConfig {
        &self.config
    }
}

impl RecordBatchScreener for AudioBatchScreener {
    fn modality(&self) -> &'static str {
        "audio"
    }

    fn index_sha256(&self) -> &str {
        self.index.index_sha256()
    }

    fn screen_record_batch(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        screen_audio_batch(&self.index, batch, &self.config)
    }
}

/// [`RecordBatchScreener`] adapter wrapping a shared [`MmapVideoIndex`] and [`VideoBatchConfig`].
#[derive(Debug, Clone)]
pub struct VideoBatchScreener {
    index: Arc<MmapVideoIndex>,
    config: VideoBatchConfig,
}

impl VideoBatchScreener {
    pub fn new(index: Arc<MmapVideoIndex>, config: VideoBatchConfig) -> Self {
        Self { index, config }
    }

    pub fn config(&self) -> &VideoBatchConfig {
        &self.config
    }
}

impl RecordBatchScreener for VideoBatchScreener {
    fn modality(&self) -> &'static str {
        "video"
    }

    fn index_sha256(&self) -> &str {
        self.index.index_sha256()
    }

    fn screen_record_batch(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        screen_video_batch(&self.index, batch, &self.config)
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{BooleanArray, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use decontam_text::{BuilderConfig, EvalItem, NgramConfig, TextIndexBuilder};
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn dynamic_dispatch_record_batch_screener_works() {
        let dir = tempdir().unwrap();
        let idx_path = dir.path().join("dyn.decn");

        let mut builder = TextIndexBuilder::new(BuilderConfig {
            ngram: NgramConfig { order: 4 },
            wrapped_paragraph: None,
            short_item: None,
        })
        .unwrap();
        builder.add_eval_item(&EvalItem {
            text: "alpha beta gamma delta epsilon".to_owned(),
            ..Default::default()
        });
        builder.write_to_path(&idx_path).unwrap();

        let index = Arc::new(TextDecontamIndex::open(&idx_path).unwrap());
        let screener: Box<dyn RecordBatchScreener> =
            Box::new(TextBatchScreener::new(index, TextBatchConfig::default()));

        assert_eq!(screener.modality(), "text");
        assert_eq!(screener.index_sha256().len(), 64);

        let schema = Arc::new(Schema::new(vec![Field::new("text", DataType::Utf8, false)]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(StringArray::from(vec![
                "clean document",
                "prefix alpha beta gamma delta suffix",
            ]))],
        )
        .unwrap();

        let outputs = screener.screen_record_batches(&[batch]).unwrap();
        let contaminated = outputs[0]
            .column_by_name("contaminated")
            .unwrap()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        assert!(!contaminated.value(0));
        assert!(contaminated.value(1));
    }
}
