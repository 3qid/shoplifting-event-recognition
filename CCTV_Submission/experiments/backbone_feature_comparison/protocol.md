# Stage 2 Protocol: Frozen Backbone Feature Comparison

- Protocol SHA256: `170f6caf6a01cbe038884ea599af5521291f58247ad93b763885e305ea2c51ba`
- Created UTC: `2026-11-05T09:47:43+00:00`
- Status: proposed, not run
- Scope: corrected training-only OOF first; clean validation confirmation only if the OOF gate passes
- Test policy: test videos, features, predictions, metrics, and error tables must not be read or used

## Hypothesis

Frozen ResNet-50 mean+std features will improve pooled OOF macro F1 by at least `0.005` over the corrected ResNet-18 baseline without increasing group-balanced error by more than `0.005`.

## Single Change

- Baseline backbone: `resnet18` / `IMAGENET1K_V1`
- Candidate backbone: `resnet50` / `IMAGENET1K_V1`
- Unchanged:
  - the exact eight `frame_indices` stored in each frozen per-video baseline cache;
  - `Resize(256, bilinear)`, `CenterCrop(224)`, `ToTensor`, and ImageNet normalization;
  - element-wise mean and standard-deviation pooling over eight frame embeddings;
  - `StandardScaler` followed by `LinearSVC(C=0.0001, class_weight=None, dual="auto", tol=0.0001, max_iter=50000, random_state=42)`;
  - decision threshold `0.0`;
  - corrected group-aware folds;
  - macro F1 and group-balanced error definitions.

## Frozen Data

- Training: `562` videos, `189` corrected components
- Folds: `experiments/near_duplicate_rebaseline/corrected_folds.csv`
- Clean validation membership: `experiments/near_duplicate_rebaseline/clean_validation.csv`
- Clean validation confirmation subset: `111` videos, `38` groups
- Test: excluded completely

## Feature Extraction

- Backbone: torchvision `resnet50`, `IMAGENET1K_V1`
- Weights URL: `https://download.pytorch.org/models/resnet50-0676ba61.pth`
- Layer: global average pool after `layer4`; `fc` replaced with `Identity`
- Raw frame embedding: `2048` dimensions
- Pooling: mean and standard deviation over eight frames -> `4096` dimensions, `float32`
- Cache: `experiments/backbone_feature_comparison/features/`
- Cache key: video path, sample hash, size, frame indices, backbone weights, and config hash
- Do not write to `data/processed/features.npz`, `data/processed/features/`, or any other protected cache.

## Classifier and Folds

- Pipeline: `StandardScaler` + `LinearSVC`
- Fixed parameters: `C=0.0001`, `class_weight=None`, `dual="auto"`, `fit_intercept=True`, `intercept_scaling=1`, `loss="squared_hinge"`, `max_iter=50000`, `multi_class="ovr"`, `penalty="l2"`, `random_state=42`, `tol=0.0001`, `verbose=0`
- No hyperparameter search.
- Scaler and classifier are fitted on the training partition of each corrected fold only.
- Threshold is fixed at zero.

## Baseline Reference

| Metric | Corrected ResNet-18 baseline |
|---|---:|
| Videos | 562 |
| Components | 189 |
| Accuracy | 0.702847 |
| Balanced accuracy | 0.701735 |
| Macro F1 | 0.701257 |
| Group-balanced error | 0.300260 |
| FP / FN | 80 / 87 |
| Errors | 167 |

## OOF Gate

Success requires all of:

- pooled OOF macro F1 `>= 0.706257` (`0.701257 + 0.005`);
- group-balanced error `<= 0.305260` (`0.300260 + 0.005`);
- no tuning and no validation/test feedback.

Report a paired group-clustered percentile bootstrap with `10,000` resamples over the `189` components, seed `42`.

If the OOF gate fails: stop, do not extract validation features, and write a negative report.

## Clean-Validation Confirmation

Only if the OOF gate passes:

- Fit on all `562` corrected training videos.
- Score the `111`-video / `38`-group clean validation subset once.
- Success requires:
  - macro F1 `>= 0.788626` (clean-validation baseline `0.783626 + 0.005`);
  - group-balanced error `<= 0.204561` (clean-validation baseline `0.199561 + 0.005`);
  - paired group-clustered bootstrap 95% CI for delta macro F1 not entirely below zero.
- Stop after reporting confirmation or failure. Do not evaluate test.

## Test Isolation

Required counters:

- test rows selected: `0`
- test rows read: `0`
- test videos opened: `0`
- test features extracted: `0`
- test predictions read: `0`
- test metrics read: `0`
- test error tables read: `0`

Do not read `reports/final_evaluation`, `reports/test_evaluation_report.md`, `reports/test_predictions.csv`, `reports/test_evaluation.json`, `reports/validation_error_analysis.csv`, or `reports/phase9_final_report.md`.

## Integrity

- Compute SHA256 before and after for the protected artifacts listed in `protocol.json`.
- Compare against the expected hashes recorded by the Stage 0 integrity artifacts.
- Abort on mismatch.
- Do not overwrite any existing file.
- Do not run Git commands.
- Do not run `src/train.py`.

## Outputs

- `experiments/backbone_feature_comparison/run_experiment.py`
- `experiments/backbone_feature_comparison/features/`
- `experiments/backbone_feature_comparison/features_manifest.json`
- `experiments/backbone_feature_comparison/oof_predictions.csv`
- `experiments/backbone_feature_comparison/oof_metrics.json`
- `experiments/backbone_feature_comparison/group_bootstrap_differences.csv`
- `experiments/backbone_feature_comparison/validation_predictions.csv` (only if OOF gate passes)
- `experiments/backbone_feature_comparison/validation_metrics.json` (only if OOF gate passes)
- `experiments/backbone_feature_comparison/integrity_checks.json`
- `experiments/backbone_feature_comparison/report.md`

## Dependency and Approval

torchvision ResNet-50 `IMAGENET1K_V1` weights are not cached locally. The run requires approval to download `resnet50-0676ba61.pth` from `https://download.pytorch.org/models/resnet50-0676ba61.pth`. If approval is not given, do not run the experiment.
