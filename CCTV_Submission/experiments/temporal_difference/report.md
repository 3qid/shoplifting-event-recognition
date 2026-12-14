# Stage 1: Temporal-Difference Feature Experiment

- Protocol SHA256: `61f5a9442f87bcb8e8d017f713fb151e4e965a99f8297e047f3eedd7299941f0`
- Stage 0 protocol: `82f09a06ef7cf81388b3dfd60a1114d24ba0a4038982377fcd5aa09a1fe7754d`
- Corrected training folds: `562` videos / `189` components
- Validation features extracted: `False`
- Validation evaluated: `False`

## Feature Configuration

- Frames: `8` existing evenly spaced frames; original baseline preprocessing.
- Transform: `Resize(256, bilinear); CenterCrop(224); ToTensor; ImageNet Normalize`.
- Backbone: `resnet18` / `IMAGENET1K_V1`; embedding dimension `512`.
- Per-frame L2 normalization; `7` adjacent cosine distances.
- Statistics in order: `mean, std, min, max, median, slope`.
- Output order: `cos_mean, cos_std, cos_min, cos_max, cos_median, cos_slope`.
- Standard deviation `ddof=0`; slope against step index `0..6`.
- Candidate: `concat(pooled_mean_std_1024, temporal_6)`; dimension `1030`.
- Feature config hash: `52f695ff6f8d040fd6ffb89760de1771624001354455f1c9f0da9790dea14cfc`

## Extraction Verification

- Training videos extracted: `562`
- Frame indices matched to frozen pooled cache: `562`
- Pooled reconstruction max absolute difference: `9.537e-07`
- Per-video frame cache files: `562`
- Extraction failures: `0`

## Pooled OOF Results

| Metric | Baseline | Candidate | Delta |
|---|---:|---:|---:|
| Macro F1 | 0.701257 | 0.702967 | +0.001710 |
| Balanced accuracy | 0.701735 | 0.703374 | +0.001639 |
| Accuracy | 0.702847 | 0.704626 | +0.001779 |
| Group-balanced error | 0.300260 | 0.303611 | +0.003351 |
| False positives | 80 | 80 | +0 |
| False negatives | 87 | 86 | -1 |
| Errors | 167 | 166 | -1 |

## Paired Group-Bootstrap Uncertainty

Intervals are 95% percentile intervals from `10,000` paired group-clustered resamples over the `189` corrected components. Duplicate sampled components are treated as distinct replicate clusters.

| Metric | Mean | 2.5% | 97.5% |
|---|---:|---:|---:|
| delta_macro_f1 | +0.001728 | -0.003614 | +0.008129 |
| delta_balanced_accuracy | +0.001658 | -0.003497 | +0.007716 |
| delta_group_balanced_error_rate | +0.003345 | -0.004056 | +0.015873 |
| delta_false_positive | +0.000000 | +0.000000 | +0.000000 |
| delta_false_negative | -1.018600 | -5.000000 | +2.000000 |
| delta_errors | -1.018600 | -5.000000 | +2.000000 |

## Fold-Level Results

| Fold | Videos | Components | Macro F1 base | Macro F1 cand | Delta | Group err base | Group err cand | Delta | FP base/cand | FN base/cand |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 112 | 35 | 0.766667 | 0.766667 | +0.000000 | 0.273039 | 0.273039 | +0.000000 | 5/5 | 21/21 |
| 1 | 115 | 37 | 0.662183 | 0.670181 | +0.007998 | 0.301480 | 0.296075 | -0.005405 | 22/22 | 16/15 |
| 2 | 114 | 37 | 0.734801 | 0.734801 | +0.000000 | 0.274614 | 0.297136 | +0.022523 | 14/14 | 16/16 |
| 3 | 111 | 41 | 0.706349 | 0.706349 | +0.000000 | 0.281562 | 0.281562 | +0.000000 | 19/19 | 13/13 |
| 4 | 110 | 39 | 0.625757 | 0.625757 | +0.000000 | 0.367521 | 0.367521 | +0.000000 | 20/20 | 21/21 |

## Pre-Registered Gate

- Candidate macro F1 gain: `+0.001710` (required >= `0.005`): `False`
- Candidate group-balanced error change: `+0.003351` (required <= `0.005`): `True`
- **Gate passed: `False`**
- Action: `stop; do not extract or evaluate validation`

## Integrity and Isolation

- All integrity checks passed: `True`
- Authoritative artifacts compared: `20`
- Total checks: `33`
- Validation videos opened: `0`
- Validation features extracted: `0`
- Test videos/caches/predictions/metrics/errors accessed: `0`

## Limitations

- This experiment uses eight sampled frames, not dense frame-level temporal modelling.
- Adjacent-frame cosine statistics summarize motion magnitude and trend, not action localisation.
- The experiment is evaluated on corrected training-only OOF folds; validation was not evaluated.
- The gate was fixed before extraction and was not adapted after seeing results.
