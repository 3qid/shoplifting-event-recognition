# Feature Extraction Report

Generated: `2026-11-02T05:36:25+00:00`
Elapsed: **1.0 seconds**

## Extraction setup

- Model: `resnet18` with `IMAGENET1K_V1` pretrained weights
- Frames per video: **8**, evenly spaced
- Preprocessing: Resize(256), CenterCrop(224), RGB, ImageNet mean/std
- Pooling: **mean + standard deviation**
- Feature dimension: **1024**
- Device: `cpu`
- Config hash: `f87b4d5d2873e9c5d6a3b27eb01b9cf845eea23301476791621b7b7faa4438c6`

## Results

- Expected videos: **794**
- Successfully featurised: **794**
- Failed: **0**

| Split | Videos with features | Normal | Shoplifting |
|---|---:|---:|---:|
| train | 562 | 257 | 305 |
| validation | 114 | 52 | 62 |
| test | 118 | 54 | 64 |

## Cache statistics

| Measure | Count |
|---|---:|
| Cache hits | 794 |
| Cache misses | 0 |
| Invalid cache entries recomputed | 0 |
| Features extracted | 0 |
| Cache files written | 0 |
| Failures | 0 |

- Cache directory: `data/processed/features`
- Cache schema: `1`

## Feature validation

- Combined matrix shape: **[794, 1024]**
- dtype: `float32`
- All values finite: **True**
- Every path unique and associated with one label/split: **True**

## Failed extractions

No extraction failures.

## Test-set policy

Features for the locked test split were extracted so that the cache is ready, but **no test label or test performance was used** to choose the extractor, preprocessing, features, or any hyperparameter. The test split remains locked.

## Warnings and limitations

- Validation and test features are cached for later use; no test performance was computed.
- Features are frame-based aggregates and do not explicitly model motion or time order.
- Labels are the source-folder video-level labels, not independently verified annotations.
- All features came from a valid cache, so pretrained weights were not reloaded.

## Outputs

- Combined features: `data/processed/features.npz`
- Feature manifest: `data/processed/features_manifest.public.json`
- Per-video index: `data/processed/features_index.csv`
- Failure log: `reports/feature_extraction_failures.csv`

Original videos were opened read-only and were not modified.
