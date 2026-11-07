# Stage 0: Near-Duplicate-Aware Re-Baseline

- Protocol SHA256: `82f09a06ef7cf81388b3dfd60a1114d24ba0a4038982377fcd5aa09a1fe7754d`
- Corrected baseline stage: training-only OOF
- Validation scored: `False`
- Stage 1 started: `False`

## Frozen Design

- Cosine threshold: `0.99`
- Detected near-duplicate pairs: `15`
- Cross-source-group pairs: `9`
- Cross-split pairs: `3`
- Corrected training groups: `189`
- Clean validation: `111` videos / `38` groups (Normal `51`, Shoplifting `60`)

### Merged Near-Duplicate Components

| Component | Source groups | Videos | Train | Validation | Labels | Cross-split |
|---|---|---:|---:|---:|---|---:|
| main134 | main134, main182 | 4 | 2 | 2 | Normal, Shoplifting | True |
| main137 | main137, main173 | 2 | 2 | 0 | Shoplifting | False |
| main139 | main139, main174 | 2 | 2 | 0 | Normal | False |
| main141 | main141, main176 | 2 | 1 | 1 | Shoplifting | True |
| main143 | main143, main179 | 6 | 6 | 0 | Normal | False |
| main71 | main71, main79 | 2 | 2 | 0 | Shoplifting | False |

### Excluded Validation Videos

| Video | Label | Group | Component | Reason |
|---|---|---|---|---|
| normal/normal/main182_Trim.mp4 | Normal | main182 | main134 | excluded: component contains training video |
| shoplifting/shoplifting/main176_Trim1.mp4 | Shoplifting | main176 | main141 | excluded: component contains training video |
| shoplifting/shoplifting/main182_Trim2.mp4 | Shoplifting | main182 | main134 | excluded: component contains training video |

### Corrected Folds

| Fold | Videos | Groups | Normal | Shoplifting |
|---:|---:|---:|---:|---:|
| 0 | 112 | 35 | 52 | 60 |
| 1 | 115 | 37 | 52 | 63 |
| 2 | 114 | 37 | 51 | 63 |
| 3 | 111 | 41 | 51 | 60 |
| 4 | 110 | 39 | 51 | 59 |

## Corrected Baseline OOF

The frozen `StandardScaler + LinearSVC` baseline was refit without tuning on the corrected training-only group-aware folds.

| Metric | Value |
|---|---:|
| Macro F1 | 0.701257 |
| Balanced accuracy | 0.701735 |
| Accuracy | 0.702847 |
| Group-balanced error | 0.300260 |
| False positives | 80 |
| False negatives | 87 |
| Errors | 167 |
| Videos | 562 |
| Corrected groups | 189 |
| Error-free groups | 88 |

### Group-Clustered Bootstrap

| Metric | Mean | 2.5% | 97.5% |
|---|---:|---:|---:|
| macro_f1 | 0.699927 | 0.654504 | 0.744399 |
| balanced_accuracy | 0.700964 | 0.655036 | 0.746207 |
| group_balanced_error_rate | 0.300083 | 0.262107 | 0.337528 |
| false_positive | 80.219700 | 58.000000 | 105.000000 |
| false_negative | 86.861300 | 68.000000 | 108.000000 |

### Fold-Level Results

| Fold | Videos | Groups | Macro F1 | Balanced accuracy | Group error | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 112 | 35 | 0.766667 | 0.776923 | 0.273039 | 5 | 21 |
| 1 | 115 | 37 | 0.662183 | 0.661477 | 0.301480 | 22 | 16 |
| 2 | 114 | 37 | 0.734801 | 0.735761 | 0.274614 | 14 | 16 |
| 3 | 111 | 41 | 0.706349 | 0.705392 | 0.281562 | 19 | 13 |
| 4 | 110 | 39 | 0.625757 | 0.625955 | 0.367521 | 20 | 21 |

## Descriptive Reference

Original-fold baseline OOF macro F1: `0.705510`; FP/FN: `74/91`. This reference is descriptive only; it uses the original folds and is not used for selection.

## Integrity

- All integrity checks passed: `True`
- Authoritative artifacts compared: `19`
- Test videos/caches/predictions/metrics/errors accessed: `0`

## Limitations

- The corrected validation subset is restricted confirmation only; it is not a new independent test set.
- Near-duplicates are defined by cosine similarity on frozen pooled features at a fixed threshold.
- Stage 0 evaluates training-only OOF performance; it does not evaluate validation or test performance.
- Temporal-difference features and Stage 1 were not started.
