# Stage 0 Protocol: Near-Duplicate-Aware Re-Baseline

- Protocol SHA256: `82f09a06ef7cf81388b3dfd60a1114d24ba0a4038982377fcd5aa09a1fe7754d`
- Created UTC: `2026-11-04T07:52:52+00:00`
- Cosine threshold: `0.99`
- Scope: training and validation only; test paths are listed only for exclusion.

## Frozen Near-Duplicate Graph

- Detected pairs: `15`
- Cross-source-group pairs: `9`
- Cross-split pairs: `3`
- Merged components: `6`

| Component | Source groups | Videos | Train | Validation | Labels | Cross-split |
|---|---|---:|---:|---:|---|---:|
| main134 | main134, main182 | 4 | 2 | 2 | Normal, Shoplifting | True |
| main137 | main137, main173 | 2 | 2 | 0 | Shoplifting | False |
| main139 | main139, main174 | 2 | 2 | 0 | Normal | False |
| main141 | main141, main176 | 2 | 1 | 1 | Shoplifting | True |
| main143 | main143, main179 | 6 | 6 | 0 | Normal | False |
| main71 | main71, main79 | 2 | 2 | 0 | Shoplifting | False |

## Frozen Corrected Splits

- Corrected training groups: `189`
- Corrected training videos: `562`
- Clean validation videos: `111`
- Clean validation groups: `38`
- Excluded validation videos: `3`

| Fold | Videos | Groups | Normal | Shoplifting |
|---:|---:|---:|---:|---:|
| 0 | 112 | 35 | 52 | 60 |
| 1 | 115 | 37 | 52 | 63 |
| 2 | 114 | 37 | 51 | 63 |
| 3 | 111 | 41 | 51 | 60 |
| 4 | 110 | 39 | 51 | 59 |

## Frozen Baseline

- The classifier is unchanged from the authoritative baseline.
- Parameters: `{"C": 0.0001, "class_weight": null, "dual": "auto", "fit_intercept": true, "intercept_scaling": 1, "loss": "squared_hinge", "max_iter": 50000, "multi_class": "ovr", "penalty": "l2", "random_state": 42, "tol": 0.0001, "verbose": 0}`
- Folds: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
- Bootstrap: `10000` group-clustered resamples, seed `42`.
- Validation predictions are not produced or scored in Stage 0.

## Frozen Checks

- `expected_pair_count_matched`: `True`
- `expected_cross_group_pairs_matched`: `True`
- `expected_cross_split_pairs_matched`: `True`
- `expected_corrected_train_groups_matched`: `True`
- `expected_clean_validation_matched`: `True`
- `no_component_overlap_train_clean_validation`: `True`
- `no_detected_pair_crossing_train_clean_validation`: `True`
