# Stage 1 Protocol: Temporal-Difference Features

- Protocol SHA256: `61f5a9442f87bcb8e8d017f713fb151e4e965a99f8297e047f3eedd7299941f0`
- Created UTC: `2026-11-04T18:29:36+00:00`
- Stage 0 protocol: `82f09a06ef7cf81388b3dfd60a1114d24ba0a4038982377fcd5aa09a1fe7754d`
- Stage 0 folds SHA256: `1368ee517b7d8c1c3c91dcc97a88feb6be742d95ee037b7fc2d1f0b56db3af13`

## Scope

- Corrected training-only group-aware folds from Stage 0.
- Validation features are not extracted or evaluated in Stage 1.
- Test videos, caches, predictions, metrics, and error tables are not accessed.

## Feature Configuration

- Frames: `8` existing evenly spaced frames per video.
- Transform: `Resize(256, bilinear); CenterCrop(224); ToTensor; ImageNet Normalize`.
- Embedding: `resnet18` / `IMAGENET1K_V1`, dimension `512`, per-frame L2.
- Adjacent cosine distances: `7` from eight frames.
- Temporal statistics: `mean, std, min, max, median, slope`.
- Temporal output order: `cos_mean, cos_std, cos_min, cos_max, cos_median, cos_slope`.
- Candidate join: `concat(pooled_mean_std_1024, temporal_6)`, dimension `1030`.
- Config hash: `52f695ff6f8d040fd6ffb89760de1771624001354455f1c9f0da9790dea14cfc`

## Frozen Model and Folds

- Baseline parameters: `{"C": 0.0001, "class_weight": null, "dual": "auto", "fit_intercept": true, "intercept_scaling": 1, "loss": "squared_hinge", "max_iter": 50000, "multi_class": "ovr", "penalty": "l2", "random_state": 42, "tol": 0.0001, "verbose": 0}`
- Folds: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
- Training videos: `562`; corrected components: `189`.

## Gate

- Candidate macro F1 gain must be at least `0.005`.
- Candidate group-balanced error may be at most `0.005` worse.
- If the gate fails, stop without validation extraction or evaluation.
- If the gate passes, report OOF results and stop without validation evaluation.
