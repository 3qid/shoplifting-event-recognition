# Source identity diagnostic

Generated: `2026-11-04T06:12:51+00:00`

## Purpose

Test whether the frozen 1024-d feature space encodes source-recording identity more strongly than chance, and whether same-group cross-label similarity exceeds different-group same-label similarity.

## Scope and data isolation

- Splits analyzed: **train and validation only**
- Test rows selected: **0**
- Test rows scored or evaluated: **0**
- Model retrained or modified: **no**
- Existing model, features, labels, splits, reports, or experiment outputs modified: **no**

## Method

- Features were L2-normalized and compared by cosine similarity.
- Each source group centroid is the mean of its normalized video features.
- For an evaluated video, its own-group centroid excludes that video; other group centroids use all videos in the split.
- Candidate groups are all groups in the split. Singleton groups cannot be leave-one-out evaluated but remain candidate centroids for other videos.
- Group-balanced top-1 and top-5 average recall equally across evaluable groups.
- The shuffled null permutes group labels across videos within a split, preserving the group-size multiset, then recomputes centroids and identification.
- The pairwise-similarity null resamples whole source groups with replacement.

## Identification results

| Split | Videos | Groups | Evaluated videos | Evaluated groups | Top-1 | Top-5 | Uniform top-1 | Uniform top-5 | Null top-1 95th | Top-1 excess | Null p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 562 | 193 | 508 | 139 | 0.6909 | 0.9016 | 0.0052 | 0.0259 | 0.0132 | +67.78 pp | 0.0005 |
| Validation | 114 | 40 | 109 | 35 | 0.8532 | 0.9725 | 0.0250 | 0.1250 | 0.0549 | +79.83 pp | 0.0005 |

## Pairwise similarity

| Split | Comparison | Pairs | Groups | Mean cosine | Median cosine | Bootstrap 95% CI |
|---|---|---:|---:|---:|---:|---:|
| Train | Same group, different label | 290 | 66 | 0.9328 | 0.9418 | [0.9247, 0.9406] |
| Train | Different group, same label | 78651 | 193 | 0.8408 | 0.8447 | [0.8352, 0.8468] |
| Train | Difference (same-group cross-label minus different-group same-label) | 78941 | 193 | +0.0920 | - | [+0.0821, +0.1011] |
| Validation | Same group, different label | 47 | 13 | 0.9425 | 0.9519 | [0.9355, 0.9533] |
| Validation | Different group, same label | 3096 | 40 | 0.8397 | 0.8413 | [0.8297, 0.8499] |
| Validation | Difference (same-group cross-label minus different-group same-label) | 3143 | 40 | +0.1027 | - | [+0.0917, +0.1158] |

## Acceptance

- Validation top-1 must exceed the shuffled-null 95th percentile by at least **10.0 percentage points**.
- The 95% group-bootstrap interval for same-group cross-label minus different-group same-label mean cosine must be entirely above zero.

- Validation top-1: **0.8532**
- Shuffled-null 95th percentile: **0.0549**
- Excess: **+79.83 pp**
- Pairwise difference: **+0.1027**
- Pairwise 95% CI: **[+0.0917, +0.1158]**

**Verdict: `supported`**

The validation evidence supports the statement that source-group identity is strongly represented in the frozen feature space. This is a known-group, transductive diagnostic; it does not establish causality or prove that a source-invariance method will improve classification.

## Limitations

- Source groups are filename-derived recording IDs, not verified source metadata.
- The diagnostic is transductive and requires several clips per source group; singleton groups cannot be leave-one-out evaluated.
- Known-group identification is not the same as generalization to unseen groups, cameras, scenes, or single-video inference.
- Similarity is descriptive and does not prove that source identity causes errors.
- Labels are dataset-provided video-level labels and were not independently verified.

## Integrity

- Frozen model SHA256 before: `cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8`
- Frozen model SHA256 after: `cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8`
- Model unchanged: **True**
- Selected paths exactly match the train and validation entries in `splits.json`.
- Train, validation, and test source groups are disjoint.
- No test row was selected, scored, evaluated, or reported.

## Outputs

- `experiments/source_identity_diagnostic/source_identity_metrics.json`
- `experiments/source_identity_diagnostic/source_identity_per_video.csv`
- `experiments/source_identity_diagnostic/source_identity_group_summary.csv`
- `experiments/source_identity_diagnostic/pairwise_similarity_summary.csv`
- `experiments/source_identity_diagnostic/shuffled_null_distribution.csv`
- `experiments/source_identity_diagnostic/report.md`
