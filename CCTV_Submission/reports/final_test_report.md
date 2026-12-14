# Final held-out test report

## Status

The `>=85%` test-accuracy objective was **not met**. The recorded final held-out
test accuracy is **0.720339** on 118 videos from 35 source groups.

The selected model was `r50_32_gru_aug`, using
`results/features/resnet50_32f_c77883d3ab85d0b2.npz` and the validation-selected
threshold `0.735`. The test split was not used for model selection, threshold
selection, training, or retraining.

An initial `final` invocation aborted during post-evaluation artifact generation
because the error-analysis code indexed a 2-D probability array as 1-D. That
attempt did not write `results/final_test_metrics.json` or
`results/final_test_lock.json` and did not print metrics. The bug was fixed,
compile checks and the full test suite were rerun, a fresh backup was taken, and
the recorded final evaluation was then run. The test split was loaded during
both invocations; only the completed run's metrics are reported here.

## Final metrics

| Metric | Value |
|---|---:|
| Accuracy | 0.720339 |
| Balanced accuracy | 0.711806 |
| Macro precision | 0.722831 |
| Macro recall | 0.711806 |
| Macro F1 | 0.712895 |
| Weighted F1 | 0.716813 |
| ROC-AUC | 0.760417 |
| Group-balanced error | 0.268463 |
| False-positive rate | 0.388889 |
| False-negative rate | 0.187500 |
| Errors | 33 / 118 |

Per class:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.733333 | 0.611111 | 0.666667 | 54 |
| Shoplifting | 0.712329 | 0.812500 | 0.759124 | 64 |

Confusion matrix:

| True \ Predicted | Normal | Shoplifting |
|---|---:|---:|
| Normal | 33 | 21 |
| Shoplifting | 12 | 52 |

## Validation-to-test gap

| Evaluation | Accuracy | Macro F1 | ROC-AUC |
|---|---:|---:|---:|
| Clean validation | 0.850877 | 0.849942 | 0.875620 |
| 5-fold CV mean for selected feature/model family | 0.726365 | 0.723021 | not used for selection |
| Final held-out test | 0.720339 | 0.712895 | 0.760417 |

The final result is 13.05 percentage points below validation accuracy and close
to the group-aware CV mean. This indicates that the clean validation split was
optimistic, not that the final test result should be adjusted or rerun.

## Error analysis

- 21 false positives and 12 false negatives.
- The model predicted `Shoplifting` for 73 of 118 test videos, despite 64 true
  `Shoplifting` videos.
- 24 of 33 errors had confidence at least 0.9, so most errors were confident
  rather than near-threshold ambiguity.
- Videos from mixed-label source groups accounted for 26 errors on 64 videos
  (40.6% error rate), versus 7 errors on 54 videos (13.0%) from single-label
  groups.
- Errors concentrate in a few groups, especially `main282` with 5 errors,
  `main206` with 4, and `main107` with 4.
- The mixed-label group effect suggests visually similar scenes across labels,
  but the hypotheses in `results/final_error_analysis.csv` are diagnostic only
  and not causal explanations.

## Interpretation

The selected architecture and feature pipeline did not generalize to the
required level. The validation split is small and appears non-representative of
group-level variation. Cross-validation was the better generalization estimate
for this protocol. The high false-positive rate and high-confidence errors
suggest the model learned source/appearance associations that do not transfer
cleanly to held-out groups.

No threshold, checkpoint, model, or feature pipeline was changed after the test
result. Further work must use a new experiment directory and must treat the
current test split as already spent.

## Artifacts

- `results/final_test_metrics.json`
- `results/final_test_lock.json`
- `results/final_test_predictions.csv`
- `results/final_error_analysis.csv`
- `results/figures/final_confusion_matrix.png`
- `results/figures/error_1.png` through `error_5.png`
