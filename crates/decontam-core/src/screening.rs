use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::Result;

/// Common interface for any modality's per-sample screening result
/// (`ScreenResult`, `VisionScreenResult`, `AudioScreenResult`, `VideoScreenResult`).
///
/// Implementing this trait lets a modality plug directly into generic downstream
/// utilities such as [`annotate_monotonic`] and [`DecontamScreener`].
pub trait ScreeningOutcome {
    /// Returns `true` if the screened sample matched at least one benchmark/holdout defense.
    fn is_contaminated(&self) -> bool;
}

/// Unified, thread-safe screening interface implemented by every decontamination index
/// across all modalities (text, vision, audio, video — both in-memory and `mmap`-backed).
///
/// Implementors provide single-sample [`Self::screen_sample`] and automatically inherit
/// lock-free parallel [`Self::screen_samples`] powered by Rayon.
pub trait DecontamScreener: Sync {
    /// Input sample type accepted by this screener (e.g. `Document`, `ImageSample`, `AudioSample`, `VideoSample`).
    type Sample: Sync;

    /// Per-sample screening output implementing [`ScreeningOutcome`].
    type Outcome: ScreeningOutcome + Send;

    /// Screen a single sample against all enabled defenses.
    fn screen_sample(&self, sample: &Self::Sample) -> Result<Self::Outcome>;

    /// Screen a slice of samples in parallel using Rayon.
    fn screen_samples(&self, samples: &[Self::Sample]) -> Result<Vec<Self::Outcome>> {
        samples.par_iter().map(|s| self.screen_sample(s)).collect()
    }
}

/// Non-destructive, row-level annotation state supporting monotonic updates across all modalities.
///
/// Monotonic invariants:
/// - `excluded == Some(true)` can never be cleared back to `Some(false)` or `None`.
/// - `passed == Some(false)` can never be promoted back to `Some(true)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RowAnnotation {
    /// `Some(true)` if excluded by any decontamination pass, `Some(false)` if certified clean, `None` if unscreened.
    pub excluded: Option<bool>,
    /// `Some(false)` if failed any hygiene or decontamination gate, `Some(true)` if certified passing, `None` if pending.
    pub passed: Option<bool>,
}

/// Merge any modality's [`ScreeningOutcome`] into an existing [`RowAnnotation`] monotonically.
///
/// When `certify_clean` is `true`, rows that are neither previously excluded nor newly
/// contaminated are promoted to `excluded = Some(false)` and `passed = Some(true)` unless
/// `prev.passed` was already `Some(false)`.
pub fn annotate_monotonic<O: ScreeningOutcome>(
    prev: RowAnnotation,
    outcome: &O,
    certify_clean: bool,
) -> RowAnnotation {
    let excluded_true = prev.excluded == Some(true) || outcome.is_contaminated();
    if excluded_true {
        return RowAnnotation {
            excluded: Some(true),
            passed: Some(false),
        };
    }

    let excluded = if certify_clean {
        Some(false)
    } else {
        prev.excluded
    };
    let passed = match prev.passed {
        Some(false) => Some(false),
        _ if certify_clean => Some(true),
        other => other,
    };
    RowAnnotation { excluded, passed }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq, Eq)]
    struct MockOutcome(bool);

    impl ScreeningOutcome for MockOutcome {
        fn is_contaminated(&self) -> bool {
            self.0
        }
    }

    struct OddScreener;

    impl DecontamScreener for OddScreener {
        type Sample = usize;
        type Outcome = MockOutcome;

        fn screen_sample(&self, sample: &usize) -> Result<MockOutcome> {
            Ok(MockOutcome(sample % 2 == 1))
        }
    }

    #[test]
    fn default_parallel_screen_samples_and_monotonic_annotation() {
        let screener = OddScreener;
        let samples = [0usize, 1, 2, 3, 4];
        let outcomes = screener.screen_samples(&samples).unwrap();
        assert_eq!(
            outcomes,
            vec![
                MockOutcome(false),
                MockOutcome(true),
                MockOutcome(false),
                MockOutcome(true),
                MockOutcome(false),
            ]
        );

        let hit = annotate_monotonic(RowAnnotation::default(), &outcomes[1], true);
        assert_eq!(
            hit,
            RowAnnotation {
                excluded: Some(true),
                passed: Some(false),
            }
        );
        // Subsequent clean pass never clears prior exclusion
        assert_eq!(annotate_monotonic(hit, &outcomes[0], true), hit);
    }
}
