# Dataset Inventory Report

Generated: `2026-11-02T05:18:45+00:00`

## Source and labels

- Dataset: **Development of Dataset for Detection of Various Events**
- DOI: https://doi.org/10.5281/zenodo.10149996
- Label source: `Zenodo_dataset`
- Label type: video-level labels taken from the source folders. They are **not** independently verified legal conclusions about behaviour.
- No timestamps, bounding boxes, or person identities are provided.

## Actual counts vs published counts

| Class | Actual videos | Published | Difference |
|---|---:|---:|---:|
| Normal | 363 | 360 | +3 |
| Shoplifting | 431 | 460 | -29 |
| **Total** | **794** | **790** | **+4** |

The published totals do not match the files in this workspace. The numbers above are the counts actually found and are the ones used by the project.

### File inventory

| Folder | All files | Videos | Other files |
|---|---:|---:|---:|
| Normal | 363 | 363 | 0 |
| Shoplifting | 437 | 431 | 6 |

Non-video files (excluded from the video dataset):

- `shoplifting/shoplifting/Picture1.png` (.png)
- `shoplifting/shoplifting/Picture2.png` (.png)
- `shoplifting/shoplifting/Picture3.png` (.png)
- `shoplifting/shoplifting/Picture4.png` (.png)
- `shoplifting/shoplifting/Picture5.png` (.png)
- `shoplifting/shoplifting/Picture6.png` (.png)

## Video verification

- Videos discovered: **794**
- Successfully opened and first frame decoded: **794**
- Unreadable: **0**
- Durations (seconds): min 2.53, max 21.05, mean 3.85, median 3.90

Resolutions:

| Width | Height | Videos |
|---:|---:|---:|
| 640 | 352 | 794 |

No unreadable videos were found.

## Recording groups (leakage control)

- Unique source recording IDs (`main<ID>`): **268**
- Groups containing both labels: **91**
- Videos inside those mixed-label groups: **384**

A group is defined by the `main<ID>` filename prefix. Clips from the same recording can appear in both source folders, so group-aware splitting is required.

### Group size distribution

| Videos in group | Number of groups |
|---:|---:|
| 1 | 68 |
| 2 | 79 |
| 3 | 40 |
| 4 | 24 |
| 5 | 28 |
| 6 | 9 |
| 7 | 9 |
| 8 | 7 |
| 9 | 2 |
| 10 | 1 |
| 11 | 1 |

## Duplicate checks

- Duplicate basenames: **0**
- Same-size file groups: **1**
- Exact duplicate videos (full MD5): **0**
- Identical sample-hash groups (first/last 64 KiB + size): **0**

## Environment

- Python: `3.13.13`
- Platform: `Windows-11-10.0.26200-SP0`

| Package | Version |
|---|---|
| numpy | 2.4.6 |
| pandas | 3.0.3 |
| scikit-learn | 1.8.0 |
| opencv-python-headless | 4.14.0.94 |
| torch | 2.12.0 |
| torchvision | 0.27.0 |
| pillow | 12.2.0 |
| matplotlib | 3.10.9 |
| streamlit | 1.66.1 |
| pytest | 9.2.0 |

## Notes

- Original videos were opened read-only; nothing was moved, renamed, or deleted.
- The `readable` column in `labels.csv` marks videos that OpenCV could open and decode.
- Source-folder labels are preserved even when the underlying content was not re-verified.
