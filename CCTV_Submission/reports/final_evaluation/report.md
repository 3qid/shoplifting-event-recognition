# Final evaluation package

Generated: `2026-11-04T07:10:12+00:00`

## Status

This package **reuses the saved Phase 5 held-out test predictions**. It does not re-score the frozen model.

The test set was previously evaluated in Phase 5 and its errors were inspected in Phase 6. Therefore this is a **reproducibility and reporting package for the already-frozen baseline**, not a new pristine first-touch held-out evaluation.

## Integrity

All **198** packaging checks passed.

- Model SHA256: `cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8`
- Features SHA256: `eae1f2cfa99b5a8276f25ff286af13a53e6269fc275095819c57ca2b7dab5753`
- Labels SHA256: `e61d4f036d0ecec9c8d421030d40a0b399a0d11ad9ff6ed9b14d2565e17449b4`
- Splits SHA256: `6e60d5400e0eed99a206acee90036fbc2a54790c79294986e7ffc92286cc7fbd`
- Feature config hash: `f87b4d5d2873e9c5d6a3b27eb01b9cf845eea23301476791621b7b7faa4438c6`
- Frozen feature manifest SHA256: `1604bdb137469d34a0ad5359b7179a3b93dfcf0d17918017304f62c4fb75cfe3`
- Public feature manifest SHA256: `6a37e984882afac8a6757b3305c72f8b1c07e3509bd52f4de83d3c2ae39b6151`
- Phase 5 predictions SHA256: `4ec02eea494526ec3e5823f3903f04855036be268c3451436fb6d0c43ab63119`
- Test set locked: **True**
- New model scoring performed: **False**
- Model retrained or modified: **False**
- Existing artifacts modified: **False**

The Phase 5 recorded feature-manifest hash corresponds to `data/processed/features_manifest.json`. The public manifest is a sanitized copy with a different file hash but the same feature config hash and dataset counts.

## Held-out test set

- Videos: **118**
- Recording groups: **35**
- Normal: **54**
- Shoplifting: **64**

## Test metrics

- Accuracy: **0.7373**
- Balanced accuracy: **0.7332**
- Macro precision: **0.7359**
- Macro recall: **0.7332**
- Macro F1: **0.7341**
- Weighted F1: **0.7365**
- False-positive rate: **0.3148**
- False-negative rate: **0.2188**

### Confusion matrix

| True \ Predicted | Normal | Shoplifting |
|---|---:|---:|
| Normal | 37 | 17 |
| Shoplifting | 14 | 50 |

### Per-class metrics

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.7255 | 0.6852 | 0.7048 | 54 |
| Shoplifting | 0.7463 | 0.7812 | 0.7634 | 64 |

![Packaged Phase 5 test confusion matrix](final_test_confusion_matrix.png)

## Validation vs test

| Metric | Validation | Test | Delta (test - validation) |
|---|---:|---:|---:|
| accuracy | 0.7807 | 0.7373 | -0.0434 |
| balanced_accuracy | 0.7844 | 0.7332 | -0.0512 |
| precision_macro | 0.7826 | 0.7359 | -0.0467 |
| recall_macro | 0.7844 | 0.7332 | -0.0512 |
| f1_macro | 0.7805 | 0.7341 | -0.0465 |
| f1_weighted | 0.7811 | 0.7365 | -0.0445 |
| false_positive_rate | 0.1731 | 0.3148 | +0.1417 |
| false_negative_rate | 0.2581 | 0.2188 | -0.0393 |

## Generalization gap

Test accuracy is 0.0434 lower than validation accuracy. This is descriptive only; the model and threshold were not changed.

## Provenance

- Phase 5 evaluation created: `2026-11-02T06:26:08+00:00`
- Phase 5 evaluation type: `final held-out test`
- Phase 5 model version: `baseline-linsvc_c0p0001-20261102T062122Z`
- Phase 6 test errors inspected: **31** (17 false positives, 14 false negatives)
- Phase 6 error rows were checked against the saved Phase 5 predictions for path, label, prediction, and decision score.

## Limitations

- Dataset labels are source-folder video-level labels, not verified frame-level annotations.
- Features are mean/std aggregates of eight sampled frames; motion, pose, object interactions, and temporal order are not modelled explicitly.
- The test set is small and comes from one dataset and camera setup; this is not evidence of generalisation to other stores or cameras.
- The model is not calibrated and was not validated for real-time or high-stakes deployment.
- **This baseline must not be treated as a reliable real-world theft detection system or used to accuse individuals.**
- This package is not a pristine first-touch held-out evaluation.

## Generated files

- `reports/final_evaluation/final_test_metrics.json`
- `reports/final_evaluation/final_test_predictions.csv`
- `reports/final_evaluation/final_test_per_class.csv`
- `reports/final_evaluation/final_test_vs_validation.csv`
- `reports/final_evaluation/final_test_confusion_matrix.csv`
- `reports/final_evaluation/final_test_confusion_matrix.png`
- `reports/final_evaluation/integrity_checks.json`
- `reports/final_evaluation/provenance.json`
- `reports/final_evaluation/report.md`
- `reports/final_evaluation/console_output.txt`
