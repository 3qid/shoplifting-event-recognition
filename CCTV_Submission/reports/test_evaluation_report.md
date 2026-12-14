# Phase 5 final test evaluation

Generated: `2026-11-02T06:26:08+00:00`

## Integrity

All **48** pre-evaluation checks passed.

- Model version: `baseline-linsvc_c0p0001-20261102T062122Z`
- Selected candidate: `linsvc_c0.0001`
- Model SHA256: `cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8`
- Feature SHA256: `eae1f2cfa99b5a8276f25ff286af13a53e6269fc275095819c57ca2b7dab5753`
- Labels SHA256: `e61d4f036d0ecec9c8d421030d40a0b399a0d11ad9ff6ed9b14d2565e17449b4`
- Splits SHA256: `6e60d5400e0eed99a206acee90036fbc2a54790c79294986e7ffc92286cc7fbd`
- Feature config hash: `f87b4d5d2873e9c5d6a3b27eb01b9cf845eea23301476791621b7b7faa4438c6`
- Scaler fitted on **562** training rows
- Test set locked: **True**; test rows used for training or selection: **0**
- No retraining, retuning, or threshold change was performed.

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
- False-positive rate (Normal predicted Shoplifting): **0.3148**
- False-negative rate (Shoplifting predicted Normal): **0.2188**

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

![Test confusion matrix](test_confusion_matrix.png)

## Validation vs test

| Metric | Validation | Test | Delta (test - validation) |
|---|---:|---:|---:|
| Videos | 114 | 118 | n/a |
| Accuracy | 0.7807 | 0.7373 | -0.0434 |
| Balanced accuracy | 0.7844 | 0.7332 | -0.0512 |
| Macro precision | 0.7826 | 0.7359 | -0.0467 |
| Macro recall | 0.7844 | 0.7332 | -0.0512 |
| Macro F1 | 0.7805 | 0.7341 | -0.0465 |
| Weighted F1 | 0.7811 | 0.7365 | -0.0445 |
| FPR | 0.1731 | 0.3148 | +0.1417 |
| FNR | 0.2581 | 0.2188 | -0.0393 |

## Generalization gap

Test accuracy is 0.0434 lower than validation accuracy. The saved model and threshold were not changed. The gap is descriptive and may reflect sampling variation across held-out recording groups, scene or label differences, and the limited validation sample.

The validation estimate was based on 114 videos and the test estimate on 118 videos from different recording groups. No model or threshold adjustment was made after seeing the test metrics.

## Limitations

- Dataset labels are source-folder video-level labels; they are not verified frame-level annotations and may contain label noise.
- Features are mean/std aggregates of eight sampled frames; motion, pose, object interactions, and temporal order are not modelled explicitly.
- The test set is small and comes from one dataset and camera setup; this is not evidence of generalisation to other stores or cameras.
- The model is not calibrated and was not validated for real-time or high-stakes deployment.
- **This baseline must not be treated as a reliable real-world theft detection system or used to accuse individuals.**

## Reproducibility

- Random seed: **42**
- Package versions: `{"joblib": "1.5.3", "matplotlib": "3.10.9", "numpy": "2.4.6", "pandas": "3.0.3", "pytest": "9.2.0", "scikit-learn": "1.8.0", "torch": "2.12.0", "torchvision": "0.27.0"}`
- Test metric computed after all integrity checks passed.
- Saved predictions use the pipeline's default LinearSVC decision threshold.

## Generated files

- `reports/test_predictions.csv`
- `reports/test_evaluation.json`
- `reports/test_vs_validation_metrics.csv`
- `reports/test_per_class_metrics.csv`
- `reports/test_confusion_matrix.png`
- `reports/test_evaluation_report.md`
