# Source-Variance Projection Experiment

Created: 2026-11-04T06:54:05+00:00

## Summary

- Selected k: **0**
- Verdict: **`no_source_projection_justified`**
- Source-specific claim supported: **False**
- Validation macro F1: baseline **0.78055**, candidate **0.78055**
- Validation group-balanced error rate: baseline **0.20208**, candidate **0.20208**

## Method

- Frozen features: ResNet18 mean + standard deviation vectors, dimension 1024.
- Candidate k values: 0, 1, 2, 4, 8, 16, 32.
- For k > 0: train-only `StandardScaler`, equal-group-weighted between-group scatter, remove top-k source-variance directions, second train-only `StandardScaler`, unchanged `LinearSVC`.
- k = 0 is the exact frozen baseline control: no projection and no second scaler.
- All scalers, group means, scatter matrices, projections, and classifiers are fitted only on the training partition of each inner fold or on the full training split.
- Validation group identities are used only after predictions are fixed, for group-level metrics and bootstrap resampling.
- k selection rule: Pooled OOF macro F1 shortlist within 0.005 of the best; then lowest pooled OOF group-balanced error rate; ties by smaller k; require >=0.005 OOF macro-F1 gain over k=0.

## Training-Only Inner CV

| k | Pooled OOF macro F1 | Pooled OOF balanced accuracy | Pooled OOF group error | Errors | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.70551 | 0.70685 | 0.28925 | 165 | 74 | 91 |
| 1 | 0.69269 | 0.69354 | 0.28922 | 172 | 80 | 92 |
| 2 | 0.68166 | 0.68217 | 0.30623 | 178 | 85 | 93 |
| 4 | 0.65679 | 0.65738 | 0.34571 | 192 | 91 | 101 |
| 8 | 0.66850 | 0.66855 | 0.34471 | 185 | 92 | 93 |
| 16 | 0.60130 | 0.60116 | 0.38278 | 222 | 114 | 108 |
| 32 | 0.59189 | 0.59185 | 0.35787 | 226 | 123 | 103 |

- Best pooled OOF macro F1: **0.70551**
- Shortlist within 0.005: **[0]**
- Chosen before gain rule: **k=0**
- Gain over k=0: **+0.00000**
- Fallback to k=0: **False**
- Final selected k: **0**

## Projection Diagnostics

| k | Groups available | Groups used | Components | Removed between-group variance |
|---:|---:|---:|---:|---:|
| 0 | 193 | 0 | 0 | 0.00000 |
| 1 | 193 | 139 | 1 | 0.15267 |
| 2 | 193 | 139 | 2 | 0.21614 |
| 4 | 193 | 139 | 4 | 0.31301 |
| 8 | 193 | 139 | 8 | 0.44077 |
| 16 | 193 | 139 | 16 | 0.58972 |
| 32 | 193 | 139 | 32 | 0.74431 |

## Validation Comparison

| Metric | Baseline | Candidate | Difference |
|---|---:|---:|---:|
| accuracy | 0.78070 | 0.78070 | +0.00000 |
| balanced_accuracy | 0.78443 | 0.78443 | +0.00000 |
| precision_macro | 0.78259 | 0.78259 | +0.00000 |
| recall_macro | 0.78443 | 0.78443 | +0.00000 |
| f1_macro | 0.78055 | 0.78055 | +0.00000 |
| precision_weighted | 0.78731 | 0.78731 | +0.00000 |
| recall_weighted | 0.78070 | 0.78070 | +0.00000 |
| f1_weighted | 0.78106 | 0.78106 | +0.00000 |
| true_negative | 43 | 43 | +0 |
| false_positive | 9 | 9 | +0 |
| false_negative | 16 | 16 | +0 |
| true_positive | 46 | 46 | +0 |
| n_errors | 25 | 25 | +0 |
| group_balanced_error_rate | 0.20208 | 0.20208 | +0.00000 |
| group_balanced_accuracy | 0.79792 | 0.79792 | +0.00000 |
| mixed_group_error_rate | 0.40909 | 0.40909 | +0.00000 |
| pure_group_error_rate | 0.10000 | 0.10000 | +0.00000 |
| n_error_free_groups | 25 | 25 | +0 |
| n_error_groups | 15 | 15 | +0 |

### Group-Level Validation Metrics

- Baseline error-free groups: 25 / 40; groups with errors: 15.
- Candidate error-free groups: 25 / 40; groups with errors: 15.
- Baseline mixed-group error rate: 0.40909; pure-group error rate: 0.10000.
- Candidate mixed-group error rate: 0.40909; pure-group error rate: 0.10000.

## Paired Group-Clustered Bootstrap

Method: paired group-clustered percentile bootstrap; unit: source_group; valid resamples: 10000 / 10000.

| Difference | Mean | 95% CI low | 95% CI high |
|---|---:|---:|---:|
| delta_macro_f1 | +0.00000 | +0.00000 | +0.00000 |
| delta_balanced_accuracy | +0.00000 | +0.00000 | +0.00000 |
| delta_group_balanced_error_rate | +0.00000 | +0.00000 | +0.00000 |
| delta_errors | +0.00000 | +0.00000 | +0.00000 |
| delta_false_positive | +0.00000 | +0.00000 | +0.00000 |
| delta_false_negative | +0.00000 | +0.00000 | +0.00000 |

## Group-Shuffled Projection Control

Not run: Selected k=0; no projection was fitted. No source-specific claim is made.

## Predefined Outcome

**Verdict: `no_source_projection_justified`**

### Success Criteria

| Criterion | Passed |
|---|---:|
| macro_f1_at_least_0.79055 | False |
| balanced_accuracy_at_least_0.78443 | False |
| errors_at_most_23 | False |
| false_positive_at_most_10 | True |
| false_negative_at_most_17 | True |
| group_balanced_error_at_most_0.18208 | False |
| group_balanced_error_delta_ci_entirely_below_zero | False |
| mixed_group_error_at_most_0.40909 | False |
| pure_group_error_at_most_0.10000 | True |
| selected_k_positive | False |

### Rejection Criteria

| Criterion | Triggered |
|---|---:|
| macro_f1_below_0.78555 | True |
| macro_f1_delta_ci_entirely_below_zero | False |
| balanced_accuracy_below_0.77443 | False |
| false_positive_above_11 | False |
| false_negative_above_18 | False |
| errors_above_27 | False |
| group_balanced_error_above_0.22208 | False |
| group_balanced_error_delta_ci_entirely_above_zero | False |
| selected_k_zero | True |

A source-specific mechanism claim requires both the predefined overall success criteria and both shuffled-group percentile comparisons to pass.

## Limitations

- Source groups are filename-derived recording-ID proxies, not verified camera or store metadata.
- The experiment evaluates one validation split and does not establish generalization to unseen cameras, stores, or recording groups.
- Validation group identities are used only for post-prediction metrics and bootstrap resampling, not as model inputs.
- The source-variance projection may remove nuisance and label-relevant variation together.
- Labels are dataset-provided video-level labels and were not independently verified.
- No test row was selected, scored, inspected, or reported.

## Integrity

- Frozen model SHA256 before: `cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8`
- Frozen model SHA256 after: `cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8`
- Model unchanged: **True**
- Features unchanged: **True**
- Labels unchanged: **True**
- Splits unchanged: **True**
- Baseline predictions reproduced: **True**
- Test rows selected: **0**
- Test rows scored: **0**
- All integrity checks passed: **True**

## Outputs

- `experiments/source_variance_projection/run_experiment.py`
- `experiments/source_variance_projection/report.md`
- `experiments/source_variance_projection/metrics.json`
- `experiments/source_variance_projection/inner_cv_results.csv`
- `experiments/source_variance_projection/projection_diagnostics.csv`
- `experiments/source_variance_projection/validation_comparison.csv`
- `experiments/source_variance_projection/validation_predictions_projection.csv`
- `experiments/source_variance_projection/validation_group_comparison.csv`
- `experiments/source_variance_projection/group_bootstrap_differences.csv`
- `experiments/source_variance_projection/shuffled_group_projection_control.csv`
- `experiments/source_variance_projection/integrity_checks.json`
