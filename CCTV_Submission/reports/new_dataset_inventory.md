# New MNNIT dataset inventory

Generated: `2026-11-24T14:53:07+00:00`

Extraction root: `data/raw_new_mnnit/Dataset`
Source zip: `C:\Users\Hamda\Downloads\Shoplifting Dataset (2022) - CV Laboratory MNNIT Allahabad (1).zip`
The downloaded zip contained one nested `Dataset.zip`; both were extracted only under `data/raw_new_mnnit`.

## Totals

- New videos: **182**
- Existing project videos: **794**
- Readable new videos: **182**

### Videos per class

| class | videos |
|---|---|
| Normal | 90 |
| Shoplifting | 92 |

### File formats

| format | videos |
|---|---|
| .mp4 | 182 |

### Resolutions

| resolution | videos |
|---|---|
| 1920x1080 | 8 |
| 640x480 | 174 |

### Durations

| videos | min_s | median_s | mean_s | max_s |
|---|---|---|---|---|
| 182.0 | 5.2333 | 10.9334 | 11.1176 | 20.6667 |

## Folder and naming patterns

Folder chains:

| folder_chain | videos |
|---|---|
| Dataset / Normal | 90 |
| Dataset / Shoplifting | 92 |

Filename patterns:

| filename_pattern | videos |
|---|---|
| Normal (#).mp4 | 90 |
| Shoplifting (#).mp4 | 92 |

Explicit source-scene, camera, or recording-group token matches in new paths: **0**. The observed pattern is a class folder plus a sequential class-prefixed filename. Existing project groups use different identifiers such as: main100, main103, main104, main106, main107, main109, main111, main112, main113, main114, main115, main118, main119, main122, main123, main124, main126, main127, main129, main130.

Per-video metadata, including SHA-256, frame count, FPS, resolution, duration, folder chain, and filename pattern, is in `reports/new_dataset_inventory.csv`. Full SHA-256 records for both datasets are in `reports/new_dataset_sha256.csv`.
