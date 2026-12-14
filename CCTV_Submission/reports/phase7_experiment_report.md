# Phase 7 validation-only experiment: temporal max pooling

Generated: `2026-11-03T03:04:25+00:00`

## Decision summary

Status: **not_supported**.

The experiment did not improve validation macro F1 and balanced accuracy in a consistent direction. The frozen baseline remains the reference model.

- Validation accuracy delta: **-0.0351**
- Validation balanced accuracy delta: **-0.0354**
- Validation macro F1 delta: **-0.0351**
- FPR delta: **+0.0385**
- FNR delta: **+0.0323**

This is validation evidence only. The test split was not touched.

## Phase 6 finding addressed

Phase 6 found that validation errors clustered by recording group, many errors were close to the decision boundary, and false negatives often sat on the Normal side of the feature space. The frozen representation is a static mean + standard deviation over eight frames, which can dilute brief action evidence. Phase 6 also found lower motion in test errors, though that evidence was descriptive and not a causal explanation.

## Pre-registered hypothesis

Adding a per-dimension temporal maximum over the same eight frame embeddings should preserve brief high-activation evidence. The expected benefit was higher Shoplifting recall and macro F1; the expected trade-off was a possible increase in false positives from amplified scene activations.

Plan: `reports/phase7_experiment_plan.md`

## Single change

- Baseline: frozen `StandardScaler` + `LinearSVC(C=0.0001)` on 1024-d mean + standard deviation features.
- Experiment: the same 1024-d features concatenated with a new 512-d per-dimension temporal maximum, giving 1536-d features.
- Classifier, regularisation, threshold, frame sampling, backbone, and transforms were unchanged. No hyperparameter was tuned.
- Scaler and classifier were fitted on training videos only.

## Artifact integrity

- Baseline artifact snapshot: `reports/phase7_baseline_artifacts.json`
- Frozen model SHA256: `cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8`
- Model version: `baseline-linsvc_c0p0001-20261102T062122Z`
- Features SHA256: `eae1f2cfa99b5a8276f25ff286af13a53e6269fc275095819c57ca2b7dab5753`
- Labels SHA256: `e61d4f036d0ecec9c8d421030d40a0b399a0d11ad9ff6ed9b14d2565e17449b4`
- Splits SHA256: `6e60d5400e0eed99a206acee90036fbc2a54790c79294986e7ffc92286cc7fbd`
- Phase 4/5 artifacts passed the pre-experiment integrity checks; none were overwritten.

## Data isolation

- Training videos: **562**
- Validation videos: **114**
- Validation recording groups: **40**
- Temporal feature rows: **676** (train **562**, validation **114**)
- Test rows in the temporal cache: **0**
- Test rows used for training or selection: **0**
- Test predictions or metrics computed: **False**
- Locked split changed: **False**
- Group IDs or labels used as input features: **False**

## Temporal feature extraction

- Cache: `data/processed/phase7_temporal/temporal_features.npz`
- Manifest: `data/processed/phase7_temporal/temporal_features_manifest.json`
- Cache reused: **True**
- Extraction seconds: **353.359**
- Recomputed mean max absolute difference vs Phase 3: **0**
- Recomputed std max absolute difference vs Phase 3: **2.38e-07**
- Only the eight frame embeddings already used in Phase 3 were re-read; no new frames or temporal offsets were introduced.

## Validation comparison

| Metric | Baseline | Temporal max | Delta |
|---|---:|---:|---:|
| Accuracy | 0.7807 | 0.7456 | -0.0351 |
| Balanced accuracy | 0.7844 | 0.7491 | -0.0354 |
| Macro precision | 0.7826 | 0.7475 | -0.0351 |
| Macro recall | 0.7844 | 0.7491 | -0.0354 |
| Macro F1 | 0.7805 | 0.7454 | -0.0351 |
| Weighted precision | 0.7873 | 0.7521 | -0.0352 |
| Weighted recall | 0.7807 | 0.7456 | -0.0351 |
| Weighted F1 | 0.7811 | 0.7460 | -0.0350 |
| FPR | 0.1731 | 0.2115 | +0.0385 |
| FNR | 0.2581 | 0.2903 | +0.0323 |

## Per-class validation metrics

| Class | Model | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| Normal | Baseline | 0.7288 | 0.8269 | 0.7748 | 52 |
| Normal | Temporal max | 0.6949 | 0.7885 | 0.7387 | 52 |
| Shoplifting | Baseline | 0.8364 | 0.7419 | 0.7863 | 62 |
| Shoplifting | Temporal max | 0.8000 | 0.7097 | 0.7521 | 62 |

## Confusion matrices

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Baseline | 43 | 9 | 16 | 46 |
| Temporal max | 41 | 11 | 18 | 44 |

![Validation confusion matrices](phase7_confusion_matrices.png)

## FP/FN trade-off

- False positives fixed: **0**
- False positives introduced: **2**
- False negatives fixed: **0**
- False negatives introduced: **2**
- Correct to error: **4**
- Error to correct: **0**
- Net correct-video change: **-4**

No baseline validation error was fixed; all four changed videos moved from correct to error. The experiment increased both false positives and false negatives, so it did not trade one error type for the other.

Normal recall: baseline **0.8269**, experiment **0.7885**. Shoplifting recall: baseline **0.7419**, experiment **0.7097**.

## Uncertainty

The validation set has only 114 videos from 40 recording groups. A paired group-clustered bootstrap resampled whole recording groups **2000** times out of **2000** requested replicates.

| Metric | Delta mean | 95% interval | P(better) |
|---|---:|---:|---:|
| Accuracy | -0.0349 | [-0.0775, +0.0000] | 0.000 |
| Balanced accuracy | -0.0353 | [-0.0803, +0.0000] | 0.000 |
| Macro F1 | -0.0357 | [-0.0806, +0.0000] | 0.000 |
| FPR | +0.0373 | [+0.0000, +0.1132] | 0.000 |
| FNR | +0.0333 | [+0.0000, +0.0893] | 0.000 |

Intervals that include zero are inconclusive. The bootstrap is descriptive; it does not turn validation evidence into test evidence.

## Decision

**not_supported**. The experiment did not improve validation macro F1 and balanced accuracy in a consistent direction. The frozen baseline remains the reference model.

The frozen baseline remains the reference unless a stakeholder explicitly accepts a validation-only change. No test evaluation, model replacement, or deployment is performed in this phase.

## Limitations

- The validation split is small and group-clustered; metric differences may not generalise to new recording groups.
- Max pooling is heuristic: it can preserve brief action evidence but can also amplify background or scene-specific activations.
- The labels are source-folder video-level labels, not verified annotations.
- The experiment uses the same eight frames and ResNet-18 backbone; it does not model motion direction, pose, or object interactions.
- No test result was computed or changed. This report does not establish real-world shoplifting-detection performance.

## Outputs

- Machine-readable comparison: `reports/phase7_validation_comparison.json`
- Validation comparison table: `reports/phase7_validation_comparison.csv`
- Per-video validation predictions: `reports/phase7_validation_predictions.csv`
- Bootstrap differences: `reports/phase7_bootstrap_differences.csv`
- Confusion matrices: `reports/phase7_confusion_matrices.png`
- Temporal cache manifest: `data/processed/phase7_temporal/temporal_features_manifest.json`
