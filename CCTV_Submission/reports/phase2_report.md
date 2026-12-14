# Phase 2 Report — Inventory and Group-Aware Split

Generated during Phase 2. No feature extraction or model training has been run.

## 1. Environment compatibility check

Before installing, wheels were downloaded with `--only-binary=:all:` and a `pip install --dry-run` was performed.

- Python: **3.13.13** (Windows 11, 64-bit)
- Existing: `torch 2.12.0+cpu`, `numpy 2.4.6`, `pandas 3.0.3`, `scikit-learn 1.8.0`
- `torchvision==0.27.0` metadata requires `torch==2.12.0` exactly — compatible with the installed version.
- `opencv-python-headless==4.14.0.94` provides a `cp37-abi3-win_amd64` wheel usable by Python 3.13.
- The dry run confirmed that the install would not upgrade `torch`, `numpy`, `pandas`, or `scikit-learn`.

## 2. Install command

```powershell
python -m pip install "opencv-python-headless==4.14.0.94" "torchvision==0.27.0" "streamlit==1.66.1" "pytest==9.2.0"
```

Installed versions:

```
opencv-python-headless 4.14.0.94
torchvision            0.27.0
streamlit              1.66.1
pytest                 9.2.0
torch                  2.12.0+cpu
```

Full freeze: `reports/environment.txt`.

## 3. Commands run

```powershell
python src/inspect_dataset.py
python src/split.py
```

### Actual inventory result

```
Normal videos      : 363
Shoplifting videos : 431
Total videos       : 794
Published total    : 790 (+4)
Unreadable         : 0
Recording groups   : 268
```

Published counts are 360 Normal and 460 Shoplifting (790 total). Actual counts are
363 Normal and 431 Shoplifting (794 total): **+3 Normal, -29 Shoplifting, +4 total**.
The six `Picture*.png` files in the shoplifting folder are not videos and are excluded.

### Actual split result

```
split         videos  groups   Normal  Shoplifting
train            562     193      257          305
validation       114      40       52           62
test             118      35       54           64
```

- Train share: 70.8%
- Validation share: 14.4%
- Test share: 14.9%
- Pairwise group overlap: **0 / 0 / 0**
- Every usable video assigned exactly once: **True**
- Test set locked: **True**

Exact 70/15/15 is impossible while keeping whole recordings together. The splitter
searched all validation/test fold pairs and chose the pair with the smallest class-count
deviation. No random video-level fallback was used.

## 4. Error encountered and fixed

The first `python src/split.py` run failed before writing any output:

```
TypeError: float() argument must be a string or a real number, not 'tuple'
```

Cause: the best fold-pair tuple was unpacked one level too deep in
`choose_val_test_folds`. Fixed by unpacking `(key, val_fold, test_fold)` and using
`key[0]` as the error value. The re-run succeeded and produced the manifest.

## 5. Warnings and limitations

- Published dataset counts do not match the files found. This project uses real counts.
- 6 PNG files were excluded from the video dataset.
- 91 recording groups contain clips from both source classes (384 videos). Groups are
  kept intact in one split to prevent recording-level leakage.
- One pair of files has the same byte size but different full MD5 hashes; they are not duplicates.
- All 794 videos are 640×352, 2.53–21.05 seconds long (one 21-second outlier).
- Labels are video-level source-folder labels. No timestamps or bounding boxes are available.
- Original videos were opened read-only and were not moved, renamed, or deleted.

## 6. Files generated

| File | Description |
|---|---|
| `data/annotations/labels.csv` | 794 rows with real paths, source labels, groups, probe results |
| `reports/dataset_inventory.json` | Machine-readable inventory and duplicate report |
| `reports/dataset_inventory.md` | Human-readable inventory report |
| `data/processed/splits.json` | Locked group-aware split manifest and integrity checks |
| `data/processed/splits.csv` | Per-video split assignment |
| `reports/split_report.md` | Human-readable split report |
| `reports/environment.txt` | Full `pip freeze` snapshot |
| `src/config.py` | Shared paths and constants |
| `src/inspect_dataset.py` | Reproducible dataset inventory |
| `src/split.py` | Group-aware split generator and verifier |
| `requirements.txt` | Pinned direct dependencies |
| `.gitignore` | Keeps raw videos, caches, and models out of Git |

## 7. Next phase

Phase 3 (not started): frame sampling and cached ResNet-18 feature extraction.
