# Field-of-View Experiment Report

Protocol SHA256: `72e2485eb3cab17ab1d13b224a270e8b796af29eab6bbfca6b36c9b7682eeacb`
Generated: `2026-11-04T07:35:47+00:00`

## Single change

Baseline: `Resize(256)` + `CenterCrop(224)`. Candidate: aspect-preserving letterbox to `224x224`, bilinear interpolation, constant RGB padding `[124, 116, 103]`, existing ImageNet normalization.

ResNet-18 `IMAGENET1K_V1`, 8 evenly spaced frames, mean + standard deviation pooling, 1024-d features, unchanged `StandardScaler` + `LinearSVC(C=0.0001, class_weight=None, dual="auto", tol=0.0001, max_iter=50000, random_state=42)`.

## Training-only OOF result

| Metric | Baseline | FOV candidate | Delta |
|---|---:|---:|---:|
| Accuracy | 0.706406 | 0.685053 | -0.021352 |
| Balanced accuracy | 0.706851 | 0.684423 | -0.022428 |
| Macro F1 | 0.705510 | 0.683682 | -0.021827 |
| Group-balanced error | 0.289247 | 0.307340 | +0.018094 |
| FP / FN | 74 / 91 | 83 / 94 | +9 / +3 |

Pre-registered gate passed: **False**.

The OOF gate failed. By protocol, validation features were not extracted and validation was not evaluated.

## Fold-level OOF metrics

| Model | Fold | Macro F1 | Balanced acc | Group error | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.656414 | 0.656035 | 0.287437 | 23 | 16 |
| baseline | 1 | 0.686275 | 0.687400 | 0.320413 | 16 | 19 |
| baseline | 2 | 0.661278 | 0.660656 | 0.325188 | 20 | 17 |
| baseline | 3 | 0.758909 | 0.762179 | 0.236818 | 10 | 17 |
| baseline | 4 | 0.755487 | 0.767647 | 0.283796 | 5 | 22 |
| fov_letterbox | 0 | 0.651442 | 0.651093 | 0.319697 | 21 | 19 |
| fov_letterbox | 1 | 0.620645 | 0.620379 | 0.382353 | 22 | 20 |
| fov_letterbox | 2 | 0.634628 | 0.634262 | 0.357018 | 21 | 19 |
| fov_letterbox | 3 | 0.740554 | 0.741667 | 0.247967 | 13 | 16 |
| fov_letterbox | 4 | 0.765290 | 0.774510 | 0.236574 | 6 | 20 |

## OOF paired group-clustered bootstrap

| Metric | Mean | 95% CI low | 95% CI high |
|---|---:|---:|---:|
| delta_macro_f1 | -0.021971 | -0.057073 | +0.013570 |
| delta_balanced_accuracy | -0.022475 | -0.057714 | +0.013270 |
| delta_group_balanced_error_rate | +0.018373 | -0.024894 | +0.061913 |
| delta_errors | +12.087100 | -8.000000 | +32.000000 |
| delta_false_positive | +8.996600 | -7.000000 | +26.000000 |
| delta_false_negative | +3.090500 | -14.000000 | +20.000000 |

## Integrity and isolation

All integrity checks passed: **True**.

Test isolation counters: **0 test videos opened, 0 test caches loaded, 0 test predictions read, 0 test metrics read, 0 test error tables read**.

The test split was listed only to assert exclusion. No test artifact was used for extraction, training, selection, or evaluation.

## Limitations

- Letterboxing preserves the full field of view but reduces effective resolution: `640x352` becomes about `224x123` content plus padding.
- Validation contains only 114 videos from 40 groups; one-shot confirmation may remain imprecise.
- Source groups are filename-derived recording-ID proxies, not verified camera or store identities.
- Labels are source-folder video-level labels and were not independently verified.
- The test set is not pristine from prior project phases, but this experiment did not access it.
- No statistical significance claim is made beyond the reported interval estimates.

## Deviations

None recorded. If any safeguard failed, the experiment aborted rather than working around it.
