# Phase 4 validation report

Generated: `2026-11-02T06:21:22+00:00`

## Scope

This report contains **validation-only** results. The test split was loaded only for integrity checks and was not passed to any scaler, classifier, metric, or selection rule.

## Candidate grid

Every candidate is a scikit-learn `Pipeline` with `StandardScaler` fitted on the training split only, followed by one linear classifier.

- Logistic Regression (L2, lbfgs, unweighted): C = 0.0001, 0.001, 0.01, 0.1, 1, 10
- Logistic Regression (L2, lbfgs, `class_weight=balanced`): C = 0.001, 0.01, 0.1
- LinearSVC (L2, unweighted): C = 0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10

The grid spans strong to weak regularisation. All other estimator settings are recorded in `validation_results.json`.

## Training data checks

- Videos: **794**; features: **1024**
- Class counts: Normal **363**, Shoplifting **431**
- Train / validation / test: **562 / 114 / 118**
- Features finite: **True**
- Paths unique: **True**
- Path overlap: `{'train_vs_validation': 0, 'train_vs_test': 0, 'validation_vs_test': 0}`
- Group overlap: `{'train_vs_validation': 0, 'train_vs_test': 0, 'validation_vs_test': 0}`
- Feature config hash: `f87b4d5d2873e9c5d6a3b27eb01b9cf845eea23301476791621b7b7faa4438c6`
- labels.csv SHA256: `e61d4f036d0ecec9c8d421030d40a0b399a0d11ad9ff6ed9b14d2565e17449b4`
- features.npz SHA256: `eae1f2cfa99b5a8276f25ff286af13a53e6269fc275095819c57ca2b7dab5753`
- Test set locked: **True**; test rows used for training or selection: **0**

## Candidate comparison

| Candidate | Family | C | Class weight | Accuracy | Balanced acc. | Macro P | Macro R | Macro F1 | FPR | FNR |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `logreg_c0.0001` | logistic_regression | 0.0001 | none | 0.7368 | 0.7270 | 0.7421 | 0.7270 | 0.7285 | 0.3846 | 0.1613 |
| `logreg_c0.001` | logistic_regression | 0.001 | none | 0.7719 | 0.7671 | 0.7718 | 0.7671 | 0.7684 | 0.2885 | 0.1774 |
| `logreg_c0.01` | logistic_regression | 0.01 | none | 0.7368 | 0.7317 | 0.7358 | 0.7317 | 0.7328 | 0.3269 | 0.2097 |
| `logreg_c0.1` | logistic_regression | 0.1 | none | 0.7018 | 0.6979 | 0.6994 | 0.6979 | 0.6984 | 0.3462 | 0.2581 |
| `logreg_c1` | logistic_regression | 1.0 | none | 0.7018 | 0.6963 | 0.6998 | 0.6963 | 0.6972 | 0.3654 | 0.2419 |
| `logreg_c10` | logistic_regression | 10.0 | none | 0.7105 | 0.7060 | 0.7085 | 0.7060 | 0.7067 | 0.3462 | 0.2419 |
| `logreg_balanced_c0.001` | logistic_regression | 0.001 | balanced | 0.7719 | 0.7733 | 0.7712 | 0.7733 | 0.7713 | 0.2115 | 0.2419 |
| `logreg_balanced_c0.01` | logistic_regression | 0.01 | balanced | 0.7544 | 0.7540 | 0.7528 | 0.7540 | 0.7532 | 0.2500 | 0.2419 |
| `logreg_balanced_c0.1` | logistic_regression | 0.1 | balanced | 0.7105 | 0.7075 | 0.7082 | 0.7075 | 0.7078 | 0.3269 | 0.2581 |
| `linsvc_c1e-05` | linear_svm | 1e-05 | none | 0.7281 | 0.7376 | 0.7433 | 0.7376 | 0.7275 | 0.1538 | 0.3710 |
| `linsvc_c0.0001` **selected** | linear_svm | 0.0001 | none | 0.7807 | 0.7844 | 0.7826 | 0.7844 | 0.7805 | 0.1731 | 0.2581 |
| `linsvc_c0.001` | linear_svm | 0.001 | none | 0.7281 | 0.7267 | 0.7261 | 0.7267 | 0.7264 | 0.2885 | 0.2581 |
| `linsvc_c0.01` | linear_svm | 0.01 | none | 0.7105 | 0.7060 | 0.7085 | 0.7060 | 0.7067 | 0.3462 | 0.2419 |
| `linsvc_c0.1` | linear_svm | 0.1 | none | 0.7105 | 0.7060 | 0.7085 | 0.7060 | 0.7067 | 0.3462 | 0.2419 |
| `linsvc_c1` | linear_svm | 1.0 | none | 0.7193 | 0.7156 | 0.7172 | 0.7156 | 0.7162 | 0.3269 | 0.2419 |
| `linsvc_c10` | linear_svm | 10.0 | none | 0.7193 | 0.7156 | 0.7172 | 0.7156 | 0.7162 | 0.3269 | 0.2419 |

FPR is `FP / (FP + TN)` with Shoplifting as the positive class; FNR is `FN / (FN + TP)`.

## Class-specific metrics

| Candidate | Normal P | Normal R | Normal F1 | Shoplifting P | Shoplifting R | Shoplifting F1 |
|---|---:|---:|---:|---:|---:|---:|
| `logreg_c0.0001` | 0.7619 | 0.6154 | 0.6809 | 0.7222 | 0.8387 | 0.7761 |
| `logreg_c0.001` | 0.7708 | 0.7115 | 0.7400 | 0.7727 | 0.8226 | 0.7969 |
| `logreg_c0.01` | 0.7292 | 0.6731 | 0.7000 | 0.7424 | 0.7903 | 0.7656 |
| `logreg_c0.1` | 0.6800 | 0.6538 | 0.6667 | 0.7188 | 0.7419 | 0.7302 |
| `logreg_c1` | 0.6875 | 0.6346 | 0.6600 | 0.7121 | 0.7581 | 0.7344 |
| `logreg_c10` | 0.6939 | 0.6538 | 0.6733 | 0.7231 | 0.7581 | 0.7402 |
| `logreg_balanced_c0.001` | 0.7321 | 0.7885 | 0.7593 | 0.8103 | 0.7581 | 0.7833 |
| `logreg_balanced_c0.01` | 0.7222 | 0.7500 | 0.7358 | 0.7833 | 0.7581 | 0.7705 |
| `logreg_balanced_c0.1` | 0.6863 | 0.6731 | 0.6796 | 0.7302 | 0.7419 | 0.7360 |
| `linsvc_c1e-05` | 0.6567 | 0.8462 | 0.7395 | 0.8298 | 0.6290 | 0.7156 |
| `linsvc_c0.0001` **selected** | 0.7288 | 0.8269 | 0.7748 | 0.8364 | 0.7419 | 0.7863 |
| `linsvc_c0.001` | 0.6981 | 0.7115 | 0.7048 | 0.7541 | 0.7419 | 0.7480 |
| `linsvc_c0.01` | 0.6939 | 0.6538 | 0.6733 | 0.7231 | 0.7581 | 0.7402 |
| `linsvc_c0.1` | 0.6939 | 0.6538 | 0.6733 | 0.7231 | 0.7581 | 0.7402 |
| `linsvc_c1` | 0.7000 | 0.6731 | 0.6863 | 0.7344 | 0.7581 | 0.7460 |
| `linsvc_c10` | 0.7000 | 0.6731 | 0.6863 | 0.7344 | 0.7581 | 0.7460 |

## Confusion matrices

| Candidate | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| `logreg_c0.0001` | 32 | 20 | 10 | 52 |
| `logreg_c0.001` | 37 | 15 | 11 | 51 |
| `logreg_c0.01` | 35 | 17 | 13 | 49 |
| `logreg_c0.1` | 34 | 18 | 16 | 46 |
| `logreg_c1` | 33 | 19 | 15 | 47 |
| `logreg_c10` | 34 | 18 | 15 | 47 |
| `logreg_balanced_c0.001` | 41 | 11 | 15 | 47 |
| `logreg_balanced_c0.01` | 39 | 13 | 15 | 47 |
| `logreg_balanced_c0.1` | 35 | 17 | 16 | 46 |
| `linsvc_c1e-05` | 44 | 8 | 23 | 39 |
| `linsvc_c0.0001` | 43 | 9 | 16 | 46 |
| `linsvc_c0.001` | 37 | 15 | 16 | 46 |
| `linsvc_c0.01` | 34 | 18 | 15 | 47 |
| `linsvc_c0.1` | 34 | 18 | 15 | 47 |
| `linsvc_c1` | 35 | 17 | 15 | 47 |
| `linsvc_c10` | 35 | 17 | 15 | 47 |

![Validation confusion matrices](validation_confusion_matrices.png)

## Selected model

- **Candidate:** `linsvc_c0.0001`
- **Model version:** `baseline-linsvc_c0p0001-20261102T062122Z`
- **Family:** linear_svm
- **Score type:** `decision_function`
- **Hyperparameters:** `{"C": 0.0001, "class_weight": null, "dual": "auto", "max_iter": 50000, "tol": 0.0001}`
- **Validation accuracy:** 0.7807
- **Validation balanced accuracy:** 0.7844
- **Validation macro precision:** 0.7826
- **Validation macro recall:** 0.7844
- **Validation macro F1:** 0.7805
- **Validation weighted F1:** 0.7811
- **Confusion matrix (TN, FP, FN, TP):** 43, 9, 16, 46
- **Normal:** precision 0.7288, recall 0.8269, F1 0.7748, support 52
- **Shoplifting:** precision 0.8364, recall 0.7419, F1 0.7863, support 62

## Selection rationale

Macro F1 balances precision and recall across both classes. The false-positive rate tie-breaker reflects the operational cost of flagging normal behaviour as shoplifting. Selection used only the 114-video validation split; no test metric was computed.

The ranking key was `(macro F1, -FPR, balanced accuracy, -candidate order)`, evaluated on the validation split only.

## Trade-offs

- Macro F1 treats both classes equally, so a model cannot win merely by favouring the majority class.
- The FPR tie-breaker penalises false alarms on normal clips, which matter for a shoplifting alerting system.
- The `balanced` Logistic Regression variants reweight classes; they can raise Normal recall but may lower Normal precision.
- Strong regularisation (small `C`) can underfit; weak regularisation (large `C`) can exploit noise in the 1024-d features.
- Logistic Regression produces probability-like scores; LinearSVC produces margins. Neither is calibrated here.

### Selected-model trade-off

`linsvc_c0.0001` has the best validation macro F1 (0.7805) and a relatively low FPR (0.1731), but it misses 16 of 62 Shoplifting clips (FNR 0.2581). `logreg_balanced_c0.001` is a plausible alternative when missed Shoplifting is weighted more heavily: it has FNR 0.2419, FPR 0.2115, and macro F1 0.7713. This trade-off should be decided with stakeholder costs, not by the test set.

## Reproducibility

- Random seed: **42**
- Package versions: `{"joblib": "1.5.3", "matplotlib": "3.10.9", "numpy": "2.4.6", "pandas": "3.0.3", "pytest": "9.2.0", "scikit-learn": "1.8.0", "torch": "2.12.0", "torchvision": "0.27.0"}`
- Feature config hash: `f87b4d5d2873e9c5d6a3b27eb01b9cf845eea23301476791621b7b7faa4438c6`
- Pipeline: `StandardScaler` followed by the selected classifier; the scaler was fitted on the training split only.

## Caveats

- Model selection uses the validation split only; test performance is not computed in this phase.
- The validation split has only 114 videos, so small metric differences may not be stable.
- Features are frame-based aggregates; motion and temporal order are not modelled explicitly.
- Labels are source-folder video-level labels, not independently verified annotations.
- The linear probability/margin scores are not calibrated.
- Default classification thresholds are used (0.5 for Logistic Regression, 0 for LinearSVC).

## Generated files

- `models/baseline_pipeline.joblib`
- `models/model_metadata.json`
- `data/processed/training_data_check.json`
- `reports/validation_results.json`
- `reports/validation_results.csv`
- `reports/validation_per_class_metrics.csv`
- `reports/validation_predictions_selected.csv`
- `reports/validation_confusion_matrices.png`
- `reports/validation_report.md`
