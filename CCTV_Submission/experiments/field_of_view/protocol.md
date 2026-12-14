# Field-of-View Experiment Protocol

Frozen at: `2026-11-04T07:28:26+00:00`
Protocol SHA256: `72e2485eb3cab17ab1d13b224a270e8b796af29eab6bbfca6b36c9b7682eeacb`

## Single change

Baseline preprocessing: `Resize(256)` + `CenterCrop(224)`.

Candidate preprocessing: aspect-preserving letterbox to `224x224` with bilinear interpolation and constant RGB padding `[124, 116, 103]`, then the existing ImageNet normalization.

All other settings are unchanged: ResNet-18 `IMAGENET1K_V1`, 8 evenly spaced frames, mean + standard deviation pooling, 1024-d features, `StandardScaler`, and `LinearSVC(C=0.0001, class_weight=None, dual="auto", tol=0.0001, max_iter=50000, random_state=42)`.

## Development

- Training split only: 562 videos, 193 groups.
- 5-fold `StratifiedGroupKFold`, shuffle=True, random_state=42.
- Baseline control: reproduce `source_variance_projection` k=0 fold metrics exactly.
- No test videos, test caches, test predictions, test metrics, or test error tables are used.

## Gate

Candidate advances to validation only if:

- pooled OOF macro F1 is at least 0.005 above baseline;
- pooled OOF group-balanced error rate is not worse than baseline.

If the gate fails, validation features are neither extracted nor evaluated.

## One-shot validation

Only after the gate passes: fit once on all 562 training videos, predict the 114 validation videos once, and report metrics with a paired group-clustered bootstrap interval. No tuning or candidate selection follows validation.
