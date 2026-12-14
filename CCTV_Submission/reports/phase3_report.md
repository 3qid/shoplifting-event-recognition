# Phase 3 Report — Preprocessing and Cached Feature Extraction

No classifier was trained or evaluated in this phase.

## 1. Model and preprocessing verification

- Extractor: `torchvision.models.resnet18`
- Weights: `ResNet18_Weights.IMAGENET1K_V1`
- Weights URL: `https://download.pytorch.org/models/resnet18-f37072fd.pth`
- Download completed successfully (44.7 MB) and the model loaded on CPU.
- The final fully connected layer was replaced with `Identity`, so the raw feature
  dimension is **512**.
- A probe batch through the model returned shape `(1, 512)`.
- torchvision's own `weights.transforms()` reports:
  `crop_size=[224]`, `resize_size=[256]`, ImageNet mean
  `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`, bilinear interpolation.
- Implemented preprocessing matches that recipe: Resize(256), CenterCrop(224),
  BGR→RGB conversion, ToTensor, ImageNet normalisation.
- Pooling: mean and standard deviation over the 8 frame features, concatenated to
  **1024 dimensions**.

## 2. Input manifests

`data/annotations/labels.csv` and `data/processed/splits.json` were read as
authoritative inputs. The script verifies:

- the labels file SHA-256 matches the split manifest;
- the split manifest marks the test set as locked;
- every readable video appears in exactly one split;
- the label set is exactly `Normal` / `Shoplifting`.

No split or label file was regenerated or changed.

## 3. Extraction results

### First run (cold cache)

```
Videos to process: 794
Device: cpu
Successfully cached: 794
Failed: 0
Cache hits/misses: 0/794
Invalid cache entries: 0
Combined matrix: 794 x 1024
All finite: True
Elapsed: 446.1 seconds
```

### Second run (warm cache)

```
Successfully cached: 794
Failed: 0
Cache hits/misses: 794/0
Invalid cache entries: 0
Features extracted: 0
Cache files written: 0
Elapsed: 20.05 seconds
```

The second run reused every cache entry and did not reload the pretrained weights.

A later warm-cache run, after adding the verified weights metadata to the manifest,
also reused all **794** entries and took **1.03 seconds** (`features_manifest.json`
records the most recent run's elapsed time and cache counters).

### Per-split feature counts

| Split | Videos | Normal | Shoplifting |
|---|---:|---:|---:|
| train | 562 | 257 | 305 |
| validation | 114 | 52 | 62 |
| test | 118 | 54 | 64 |

Test features are cached for the final evaluation only. No test label or test
performance was used for any choice in this phase.

## 4. Verification performed

Independent checks of `data/processed/features.npz`:

- Shape: **(794, 1024)**, dtype `float32`.
- All values finite: **True**.
- Every row is non-constant: **True**.
- Unique video paths: **794 of 794**.
- Stored config hash matches the manifest: **True**.
- Class counts: **363 Normal, 431 Shoplifting**.
- Split counts match the locked manifest: **562 / 114 / 118**.
- Labels associated correctly with every feature row: **True**.
- Splits associated correctly with every feature row: **True**.
- All 794 individual cache files reloaded and validated: **True**.
- Failure log rows: **0**.

## 5. Tests

Command:

```powershell
python -m pytest tests/ -q
```

Result:

```
7 passed, 1 warning in 4.16 seconds
```

The one warning comes from the installed `anyio` pytest plugin
(`CallSpec2` deprecation), not from project code.

Tests cover:

- evenly spaced frame indices, including short videos;
- transform output shape `(3, 224, 224)`;
- cache-key sensitivity to config, video, sample hash, and size;
- cache round-trip, config mismatch, label mismatch, NaN rejection, shape rejection;
- real extraction from a synthetic video, including shape/finite/metadata checks;
- clear error for a missing video;
- real labels/split consistency and test-set lock.

During development, test collection initially failed because `SPLIT_NAMES` was
missing from `src/config.py`. It was added, and the tests then passed.

## 6. Cache details

- Cache directory: `data/processed/features/`
- Cache files: **794**
- Cache size: **5,313,316 bytes** (~5.1 MiB)
- Combined features: `data/processed/features.npz` (**2,939,247 bytes**)
- Cache key: SHA-256 of `video_path`, source `sample_hash`, file size, and the
  full extraction-config hash.
- A cache entry is rejected if the path, label, split, sample hash, size, config
  hash, shape, or finite-value check fails. Invalid entries are recomputed and
  recorded, never silently accepted.

## 7. Failures

**0 failures.** `reports/feature_extraction_failures.csv` contains only its header.
If a video had failed, the path, label, split, and error would be logged and the
script would exit with a non-zero status.

## 8. Generated files

| File | Description |
|---|---|
| `src/preprocess.py` | Resumable feature extraction and cache validation |
| `tests/test_preprocess.py` | 7 preprocessing/cache/integrity tests |
| `data/processed/features/` | 794 per-video compressed feature caches |
| `data/processed/features.npz` | Combined `X`, labels, paths, splits, groups |
| `data/processed/features_manifest.json` | Extraction settings and actual run stats |
| `data/processed/features_index.csv` | Per-video cache/status/frame metadata |
| `reports/feature_extraction_report.md` | Generated human-readable report |
| `reports/feature_extraction_failures.csv` | Empty failure log |
| `reports/phase3_report.md` | This report |

## 9. Warnings and limitations

- Features are frame-based aggregates; they do not explicitly model motion or
  temporal order. This is a baseline, not an action-recognition model.
- Labels remain source-folder labels and were not independently verified.
- Test features exist but the test set remains locked; no test metric has been computed.
- Original videos were opened read-only and were not moved, renamed, or deleted.

## 10. Next phase

Phase 4 (not started): train the SVM/Logistic Regression baseline using only the
training split, select settings on the validation split, and keep the test split locked.
