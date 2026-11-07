# Shoplifting Event Recognition Baseline

Local research project for binary video classification on the Zenodo
**Development of Dataset for Detection of Various Events**
(`https://doi.org/10.5281/zenodo.10149996`).

The official reference is a frozen, group-aware LinearSVC baseline. Phase 8
adds reproducibility checks and a local demonstration; it does not retrain or
tune the model.

See `DATASET_ATTRIBUTION.md` for the dataset creators, DOI, CC BY 4.0 licence,
and citation information. Original video archives and still images are excluded
from Git and remain available from Zenodo.

## Frozen result

- Dataset: **794** videos, **363 Normal** and **431 Shoplifting**
- Split: **562 train / 114 validation / 118 test** videos
- Model: `StandardScaler` + `LinearSVC(C=0.0001, class_weight=None)`
- Features: 8-frame ResNet-18 mean + standard-deviation pooling, 1024 dimensions
- Model version: `baseline-linsvc_c0p0001-20261102T062122Z`
- Validation accuracy / balanced accuracy / macro F1:
  **0.7807 / 0.7844 / 0.7805**
- Frozen test accuracy / balanced accuracy / macro F1:
  **0.7373 / 0.7332 / 0.7341**

The test set was evaluated once in Phase 5 and is locked. Test metrics in this
repository are read from the frozen artifact, not recomputed.

Phase 7 tested temporal max pooling (`[mean, std, max]`). It was not adopted:
validation macro F1 was **0.7454** versus **0.7805**, with two new false
positives and two new false negatives. See
`reports/phase7_experiment_report.md`.

## Setup

Requires Python 3.13. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Expected data layout:

```text
normal\normal\*.mp4
shoplifting\shoplifting\*.mp4
```

Processed features, the locked split, labels, the model, and evaluation
artifacts are already stored under `data/`, `models/`, and `reports/`.
Portable execution uses `data/processed/features_manifest.public.json`; the
frozen original manifest is intentionally excluded from Git and remains local
for historical integrity checks.

## Readiness check

```powershell
python src/phase8_readiness.py
```

This verifies artifact hashes, the saved model, preprocessing configuration,
the locked split, the frozen test artifact, Phase 7's negative result, and a
local prediction smoke test. It writes:

- `reports/phase8_readiness_report.md`
- `reports/phase8_readiness.json`

A successful run reports `status: ready` and all checks passed.

## Local demonstration

Command line:

```powershell
python src/demo.py --video path\to\video.mp4
python src/demo.py --video path\to\video.mp4 --json
```

Optional local Streamlit interface:

```powershell
streamlit run src/demo_app.py
```

The demo loads the saved model, extracts the same 8-frame features, and shows
the predicted dataset label plus the raw LinearSVC decision-function score.
Videos are processed locally; nothing is uploaded to an external service.

The score is **not a probability** and is **not calibrated**. Positive values
favour Shoplifting and negative values favour Normal. The output is
experimental and is not proof of theft, criminal intent, or wrongdoing.

## Tests

```powershell
python -m pytest tests/ -q
```

The Phase 8 full-suite record is stored at `reports/phase8_pytest.txt`. After
running the suite, rerun `python src/phase8_readiness.py` so the readiness
report records the latest summary.

## VideoMAE experiment

The isolated VideoMAE experiment uses the same corrected grouped OOF folds as
the ResNet-18 baseline. It extracts frozen
`MCG-NJU/videomae-base-finetuned-kinetics` clip features, trains linear
classifiers, and writes `results/videomae_report.md` only after the OOF gate is
evaluated. Clean validation is used at most once after that gate passes; the
test split stays locked.

In the completed `K=4` run, the OOF gate passed, but clean validation did not
confirm the improvement, so the frozen ResNet-18 baseline remains the reference
model. See `results/videomae_report.md`.

```powershell
python -B run_videomae_experiment.py --config configs/videomae.yaml --stage extract --k 4
python -B run_videomae_experiment.py --config configs/videomae.yaml --stage oof
# Run validation only once, and only after the OOF gate passes:
python -B run_videomae_experiment.py --config configs/videomae.yaml --stage validation
python -B run_videomae_experiment.py --config configs/videomae.yaml --stage report
```

Do not rerun validation after it has been accessed; use a fresh experiment
directory for a new confirmation study. CPU extraction is slow: about **4-5
seconds per clip**. `K=4` training features take roughly **1-2 hours** on this
machine; exact `K=1,2,4,6` ablations take several hours longer. Intermediate
caches and reports are under `experiments/videomae_experiment/`. The optional
YOLO person-crop variant requires a GPU and is not run by default.

## Important boundaries

- Do not retrain, retune, or re-evaluate the locked test set for the demo or
  Phase 8.
- Do not modify `data/processed/features.npz`, `data/annotations/labels.csv`,
  `data/processed/splits.json`, or the Phase 5 evaluation artifacts.
- Labels are source-folder video-level labels, not verified frame-level
  annotations.
- The model is a small linear baseline from one dataset and camera setup. It
  must not be used for surveillance, accusation, or automated decisions about
  people.

## Key files

- `src/demo.py` - command-line prediction path
- `src/demo_app.py` - local Streamlit interface
- `src/phase8_readiness.py` - reproducibility and safety checks
- `DATASET_ATTRIBUTION.md` - dataset credit, licence, and citation
- `data/processed/features_manifest.public.json` - portable feature manifest
- `models/baseline_pipeline.joblib` - frozen model
- `models/model_metadata.json` - hashes, configuration, and metrics
- `reports/phase8_readiness_report.md` - generated readiness report
- `reports/phase5_evaluation_console.txt` - frozen evaluation record
- `reports/test_evaluation_report.md` - frozen test evaluation summary
- `reports/phase6_error_analysis.md` - error analysis
- `reports/phase7_experiment_report.md` - temporal pooling experiment
