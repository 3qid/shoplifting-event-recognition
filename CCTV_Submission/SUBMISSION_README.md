# CCTV Shoplifting Detection — Submission Package

This folder is a clean copy prepared from the original project. The original
project files were not modified or deleted.

## Included

- Runnable baseline demo: `src/demo_app.py`, `src/demo.py`, `src/preprocess.py`, `src/config.py`
- Frozen baseline model: `models/baseline_pipeline.joblib` and `models/model_metadata.json`
- Dependencies: `requirements.txt`
- Project overview: `README.md`, `DATASET_ATTRIBUTION.md`
- Academic deliverables and results, including:
  - `reports/phase9_final_report.md`
  - `reports/phase9_presentation_outline.md`
  - `reports/phase9_viva_questions.md`
  - `reports/final_test_report.md`
  - `reports/phase7_experiment_report.md`
  - `reports/phase8_readiness_report.md`
  - `results/final_test_metrics.json`, `results/selected_model.json`, `results/experiments.csv`
  - `results/figures/`, `results/predictions/`, `results/cv_*.json`
- Full Python source under `src/` (including `src/v2/`) and `app.py`
- Tests under `tests/`
- Three small real video clips used only for smoke tests/demo:
  - `normal/normal/main111_Trim1.mp4`
  - `normal/normal/main203_Trim9.mp4`
  - `shoplifting/shoplifting/main111_Trim2.mp4`
- `results/models/r50_32_gru_aug.pt`, the README-selected research checkpoint,
  retained for completeness. It is not used by the baseline demo.

Missing report documents were restored from
`backups/v2_prechange_20261125_001422.zip` into this submission copy only.

## How to run

Install dependencies (the pinned PyTorch build may require the official CUDA
index):

```powershell
pip install -r requirements.txt
```

Launch the baseline Streamlit demo:

```powershell
streamlit run src/demo_app.py
```

Or run one prediction from the command line:

```powershell
python -m src.demo normal/normal/main111_Trim1.mp4 --json
```

## Model and prediction verification

- `models/baseline_pipeline.joblib` SHA-256:
  `cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8`
  (matches `models/model_metadata.json`).
- `src/demo.py::load_reference_model()` verifies the model hash and the feature
  configuration hash before any prediction.
- Smoke prediction on `normal/normal/main111_Trim1.mp4`:
  label `Normal`, decision score `-0.33669438135483537`, 8 frames.
  The same score and label were produced by the original project.

## Verification performed in this copy

- `python -m pytest tests/ -q` → **94 passed**, 1 unrelated pytest warning.
- `python -m py_compile app.py src/demo_app.py src/demo.py src/accuracy_runner.py` → passed.
- Import check for `app`, `src.demo_app`, `src.demo`, `src.accuracy_runner` → passed.
- Baseline model load check → passed.

## Excluded from the submission copy

- `.git/`, `__pycache__/`, `.pyc` files, `.pytest_cache/`, temporary files.
- `experiments/finetune_accuracy/frames_cache/` (~2.7 GiB of `.npy` caches).
- Unused experimental checkpoints, `.npz` feature caches, and v2 model/feature artifacts.
- `results/features/` (~636 MiB) and unused `results/models/*.pt` checkpoints.
- The original video dataset, except the three small smoke-test clips listed above.
- `backups/` (used only to restore the missing documents, then excluded).

Note: the root `app.py` research dashboard needs
`results/features/resnet50_32f_c77883d3ab85d0b2.npz` (~179 MiB) to run its
temporal prediction path. That feature cache is excluded to meet the 100 MB
limit; the source and the selected checkpoint are included, but the runnable
prediction interface in this package is the baseline demo above.

## ZIP archive

Measured `CCTV_Submission.zip` size: **31,796,441** bytes
(limit: strictly below 100,000,000 bytes).
