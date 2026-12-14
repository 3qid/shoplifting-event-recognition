# Group-Aware Split Report

Generated: `2026-11-02T05:19:08+00:00`

## Method

- Algorithm: `StratifiedGroupKFold + exhaustive val/test fold-pair search`
- Random seed: `42`
- Folds: `7`
- Validation fold: `0`
- Test fold: `3`
- Group key: `source_group` (`main<ID>` from the filename)

Exact 70/15/15 is not possible when entire recordings must stay in one split. The selected fold pair is the closest achievable result; a random video-level split was deliberately not used.

## Distribution

| Split | Videos | Share | Groups | Normal | Shoplifting |
|---|---:|---:|---:|---:|---:|
| train | 562 | 70.8% | 193 | 257 | 305 |
| validation | 114 | 14.4% | 40 | 52 | 62 |
| test | 118 | 14.9% | 35 | 54 | 64 |

Dataset total: **794 videos**, **268 recording groups**.

## Integrity checks

| Split pair | Shared groups |
|---|---:|
| train_vs_validation | 0 |
| train_vs_test | 0 |
| validation_vs_test | 0 |

- Zero group overlap: **True**
- Every usable video assigned exactly once: **True**
- Test set locked: **True**

## Test-set policy

The test split is locked. It may not be used for feature selection, hyperparameter tuning, or choosing between models. It will be evaluated once.

No videos were excluded for being unreadable.
