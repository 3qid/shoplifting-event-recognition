# Shoplifting Event Recognition

Local research project for binary video classification on the Zenodo
**Development of Dataset for Detection of Various Events**
(`https://doi.org/10.5281/zenodo.10149996`).

The current objective is to reach at least **85% accuracy on a genuinely unseen
test split**, using validation-only model selection and a single final test
evaluation. Results are reported exactly as measured; validation accuracy is not
presented as test accuracy.

See `DATASET_ATTRIBUTION.md` for the dataset creators, DOI, CC BY 4.0 licence,
and citation information. Original video archives and still images are excluded
from Git and remain available from Zenodo.

All explanatory Markdown documents are consolidated into one submission file:
`SUBMISSION_REPORT.md` at the project root.

## Dataset storage

The raw assignment dataset is kept outside the submitted project folder at:

```text
C:\Users\Hamda\recognition_dataset\
├── normal\
├── shoplifting\
└── data\
    ├── external\
    └── raw_new_mnnit\
```

Directory junctions with the same names remain in the project so existing
scripts resolve `normal/normal/*.mp4` and `shoplifting/shoplifting/*.mp4`
unchanged. These junctions contain no video data and are ignored by Git. Copy
or submit only the project folder; keep `C:\Users\Hamda\recognition_dataset\`
separate.

The original video dataset is excluded from this folder to save storage space
(MB).

## Current selected model

The selected model is frozen in `results/selected_model.json`:

- Experiment: `r50_32_gru_aug`
- Kind: single temporal model
- Features: `results/features/resnet50_32f_c77883d3ab85d0b2.npz`
- Backbone: ResNet-50 ImageNet-1K, 32 uniformly sampled frames, 2048 dimensions
- Temporal model: bidirectional GRU with gated attention pooling
- Configuration: hidden width 256, 1 layer, dropout 0.3
- Training: class-weighted cross entropy, label smoothing 0.05, AdamW,
  learning rate 0.001, weight decay 0.0001, cosine annealing, early stopping
  patience 10, seed 42
- Augmentation: feature noise 0.02, frame dropout 0.1, temporal shift 1,
  mixup 0.1
- Best epoch: 10
- Validation threshold: 0.735
- Validation accuracy: **0.850877**
- Validation balanced accuracy: **0.850496**
- Validation macro F1: **0.849942**
- Validation ROC-AUC: **0.875620**
- Saved model: `results/models/r50_32_gru_aug.pt`

Selection was performed only from validation rows in
`results/experiments.csv`. The test split was not used for training,
hyperparameter selection, threshold selection, or model ranking.

## Selection decision

The single `r50_32_gru_aug` model was selected because it had the highest
validation accuracy and a saved model that can be finalized without combining
different feature spaces. Probability ensembles reached similar or slightly
lower validation accuracy and stronger out-of-fold CV diagnostics, but they
also showed that the validation set is optimistic. The decision recorded here
is therefore conservative: freeze the best validation single model, then report
the true held-out result once.

Top validation experiments:

| Experiment | Accuracy | Macro F1 | ROC-AUC | Threshold |
|---|---:|---:|---:|---:|
| `r50_32_gru_aug` | 0.850877 | 0.849942 | 0.875620 | 0.735 |
| `r50_gru_16_32` | 0.842105 | 0.840881 | 0.890199 | 0.580 |
| `r50_convnext32_gru` | 0.842105 | 0.839687 | 0.879963 | 0.610 |
| `combined32_gru_aug` | 0.833333 | 0.833321 | 0.892680 | 0.690 |
| `r50_32_three_heads` | 0.833333 | 0.832288 | 0.866625 | 0.525 |

Group-aware 5-fold CV was run on train plus validation only, with the test split
excluded. Mean CV accuracy was materially lower than clean validation accuracy:

| CV experiment | Mean accuracy | Mean macro F1 |
|---|---:|---:|
| `r50_32_gru_aug_cv` | 0.726365 | 0.723021 |
| `convnext32_gru_aug_cv` | 0.732302 | 0.728433 |
| `combined32_gru_aug_cv` | 0.729448 | 0.724846 |
| `r50_32_gru_10ep_cv` | 0.728032 | 0.723980 |
| `convnext32_gru_10ep_cv` | 0.747206 | 0.744485 |
| `r3d16_gru_10ep_cv` | 0.676102 | 0.672807 |
| `mvit16_gru_10ep_cv` | 0.690818 | 0.688745 |

Out-of-fold probability ensembles were diagnostics only, not the selected
model:

| OOF ensemble | Accuracy | Macro F1 |
|---|---:|---:|
| 20-epoch R50 + ConvNeXt | 0.738166 | 0.734158 |
| 20-epoch R50 + combined features | 0.742604 | 0.738760 |
| 10-epoch R50 + ConvNeXt | 0.747041 | 0.743716 |
| 10-epoch R50 + ConvNeXt at OOF threshold 0.515 | 0.750000 | not used for selection |

## Locked split

The split is fixed in `data/processed/splits.csv` and
`data/processed/splits.json`; groups never cross splits.

| Split | Normal | Shoplifting | Total |
|---|---:|---:|---:|
| Train | 257 | 305 | 562 |
| Validation | 52 | 62 | 114 |
| Test | 54 | 64 | 118 |

Integrity details are in `reports/split_report.md`.

## Held-out test result

The final test evaluation was run with:

```powershell
python -m src.accuracy_runner final --device auto
```

The `>=85%` objective was **not met**:

- Test accuracy: **0.720339**
- Balanced accuracy: **0.711806**
- Macro F1: **0.712895**
- ROC-AUC: **0.760417**
- Errors: **33 / 118**

This is 13.05 percentage points below clean validation accuracy and close to
the group-aware CV mean, so the validation result was optimistic. The full
diagnosis is in `reports/final_test_report.md`.

The recorded run wrote:

- `results/final_test_metrics.json`
- `results/final_test_lock.json`
- `results/final_error_analysis.csv`
- `results/final_test_predictions.csv`
- `results/figures/final_confusion_matrix.png`
- up to five diagnostic frame strips under `results/figures/`

An initial finalization attempt aborted during post-evaluation artifact
generation before metrics or a lock were written; the bug was fixed, the full
suite was rerun, a fresh backup was taken, and the recorded evaluation was then
run. See `reports/final_test_report.md` for the exact disclosure.

Do not rerun `final` to search for a better outcome. Do not change the
threshold, retrain the model, or evaluate alternate checkpoints after seeing
test results. The current test split is spent; further experiments must use a
new protocol and experiment directory.

The previous frozen baseline evaluation is preserved under
`reports/test_evaluation.json`, `reports/test_predictions.csv`, and
`reports/test_evaluation_report.md`; it is historical and is not used to select
the new temporal model.

## v2 repeated group-CV experiments

The spent final test split is not reused. For the second experiment round, the
old train/validation/test assignments are dissolved into one 794-video pool and
used only for repeated, group-aware cross-validation. These are **CV estimates
from a second experiment round**, not a new untouched held-out test result.

Protocol:

- `StratifiedGroupKFold`: 5 folds x 3 repeats, seeds 42/43/44.
- Source group derived from the clip filename is the grouping key; no group
  appears in both train and evaluation for any fold.
- Inside each outer training fold, 3 group-disjoint inner folds produce
  out-of-fold probabilities for threshold and temperature fitting. A separate
  inner-disjoint validation fold selects early stopping and epoch count.
- The outer evaluation fold is touched only once per fold for probabilities and
  metrics. No threshold, checkpoint, or hyperparameter is selected from outer
  fold metrics.
- The optional fresh v2 final group set is skipped because no untouched groups
  remain in the 794-video pool. No new final-test lock is claimed.

A timestamped pre-change backup was created at
`backups/v2_prechange_20261125_001422.zip` with manifest
`backups/v2_prechange_20261125_001422_manifest.csv`.

Run v2 from the project root:

```powershell
python -m src.v2.run_experiment --exp B0 --device auto
python -m src.v2.run_experiment --exp E1a --device auto
python -m src.v2.extract --kind videomae --device auto
python -m src.v2.extract --kind clip --device auto
python -m src.v2.extract --kind person --device auto
python -m src.v2.run_experiment --exp E2_videomae --device auto
python -m src.v2.run_experiment --exp E2_clip --device auto
python -m src.v2.run_experiment --exp E3_person --device auto
python -m src.v2.experiments --add-e4-from E1c
python -m src.v2.run_experiment --exp E4_E1c_gb --device auto
python -m src.v2.run_experiment --exp E4_E1c_gd --device auto
python -m src.v2.ensemble --exp E5_ensemble --members B0,E1a,E1b,E1c
python -m src.v2.make_report
```

`python -m src.v2.run_all` runs the full B0/E1/E2/E3 sequence and report when
all required features/models are available. The report selects the best config
by mean nested-OOF macro F1, then nested-OOF accuracy, and writes
`experiments/v2/results/best_pipeline.json` plus
`experiments/v2/reports/v2_report.md`.

Key v2 artifacts:

- `experiments/v2/results/folds.csv` - frozen repeated group-fold assignments
- `experiments/v2/results/specs/specs.json` - experiment specifications
- `experiments/v2/results/metrics_*.json` - per-experiment CV summaries
- `experiments/v2/results/fold_metrics_*.csv` - per-fold metrics
- `experiments/v2/results/logs/` - run logs
- `experiments/v2/reports/v2_report.md` - final comparison and limitations

The Streamlit app has a `v2 repeated-CV model` selector. It uses
`best_pipeline.json` when present and labels the result as repeated CV, not as
a held-out test.

## R-series literature baselines

Six paper-inspired pipelines were re-implemented under the same frozen v2 folds
and nested threshold protocol. They are not exact reproductions; paper scores
are context only. Final details are in
`experiments/v2/reports/literature_baselines_report.md`.

Run or reproduce them from the project root after the v2 folds exist:

```powershell
$env:CUDA_VISIBLE_DEVICES = "0"
python -m src.v2.lit_features --kind all --device auto
python -m src.v2.lit_train --exp R1 --device auto --screen
python -m src.v2.lit_train --exp R2 --device auto --screen
python -m src.v2.lit_train --exp R3 --device auto --screen
python -m src.v2.lit_train --exp R4 --device auto --screen
python -m src.v2.lit_train --exp R5 --device auto --screen
python -m src.v2.lit_train --exp R6 --device auto --screen
python -m src.v2.lit_train --exp R1 --device auto
python -m src.v2.lit_train --exp R2 --device auto
python -m src.v2.lit_train --exp R3 --device auto
python -m src.v2.lit_train --exp R4 --device auto
python -m src.v2.lit_train --exp R5 --device auto
python -m src.v2.lit_train --exp R6 --device auto
python -m src.v2.lit_report
```

Screen mode runs 5 folds x 1 repeat; full mode resumes those folds and completes
5 folds x 3 repeats. R-series outputs use separate `metrics_R*.json` and
`fold_metrics_R*.csv` files and never overwrite the completed v2 experiments.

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

## Reproduction commands

Feature extraction used by the selected model:

```powershell
python -m src.accuracy_runner extract --frames 32 --backbone resnet50 --device auto --batch-size 128 --chunk-size 64
```

Selected validation experiment:

```powershell
python -m src.accuracy_runner temporal --name r50_32_gru_aug --features results/features/resnet50_32f_c77883d3ab85d0b2.npz --architecture gru --hidden-dim 256 --num-layers 1 --dropout 0.3 --epochs 30 --patience 10 --batch-size 32 --lr 0.001 --weight-decay 0.0001 --label-smoothing 0.05 --noise-std 0.02 --frame-dropout 0.1 --temporal-shift 1 --mixup 0.1 --seed 42 --notes "resnet50 32f gru with feature augmentation and mixup"
```

Validation-only selection, CV, and reporting:

```powershell
python -m src.accuracy_runner select
python -m src.accuracy_runner cv --name r50_32_gru_aug_cv --features results/features/resnet50_32f_c77883d3ab85d0b2.npz --architecture gru --epochs 20 --folds 5 --device auto
python -m src.accuracy_runner report
```

Every experiment must be logged to `results/experiments.csv`. All
DataLoaders use `num_workers=0` on this Windows setup.

## Streamlit application

Run the root application with:

```powershell
streamlit run app.py
```

The app shows the selected model, validation/CV diagnostics, final test metrics
when the artifact exists, the experiment log, and a local video prediction
path. Uploaded videos are processed locally. The app does not retrain or tune
the model and does not write to the test split.

A separate baseline-only interface remains available:

```powershell
streamlit run src/demo_app.py
```

## Backups

Before changing anything, before adding a new backbone, and immediately before
the final test, copy the full project outside OneDrive with PowerShell
`robocopy`. Verified timestamped backups include:

```text
C:\Users\Hamda\recognition_backup_20261124_1656
C:\Users\Hamda\recognition_backup_20261124_1724
C:\Users\Hamda\recognition_backup_20261124_1744
```

The `1744` backup was taken immediately before the recorded final evaluation.
Verification recorded `RobocopyExit=1`, `results\experiments.csv=True`,
`results\models=True`, `data\processed\splits.csv=True`,
`results\selected_model.json=True`, `app.py=True`, and
`tests\test_accuracy_runner.py=True`. Robocopy exit code 1 means files were
copied successfully.

Never read, modify, or delete any `C:\Users\Hamda\recognition_backup_*`
directory.

## Tests

```powershell
python -m pytest tests/ -q
python -m py_compile app.py src/accuracy_runner.py
```

The suite includes split integrity, preprocessing, evaluation, demo,
error-analysis, Phase 7/8, accuracy-runner, and v2 fold/transform/threshold unit
tests.

## Historical frozen LinearSVC baseline

The earlier baseline remains reproducible and documented for comparison:

- Dataset: 794 videos, 363 Normal and 431 Shoplifting
- Split: 562 train / 114 validation / 118 test videos
- Model: `StandardScaler` + `LinearSVC(C=0.0001, class_weight=None)`
- Features: 8-frame ResNet-18 mean and standard-deviation pooling, 1024 dimensions
- Model version: `baseline-linsvc_c0p0001-20261102T062122Z`
- Validation accuracy / balanced accuracy / macro F1: 0.7807 / 0.7844 / 0.7805
- Frozen test accuracy / balanced accuracy / macro F1: 0.7373 / 0.7332 / 0.7341

Phase 7 tested temporal max pooling for that baseline and did not adopt it; see
`reports/phase7_experiment_report.md`. The isolated VideoMAE gate did not
confirm an improvement; see `results/videomae_report.md`.

Readiness checks for the historical baseline are available with:

```powershell
python src/phase8_readiness.py
```

## Limitations

- Clean validation accuracy of 85.09% is optimistic relative to 5-fold CV
  around 72.8% for the selected feature/model family.
- The validation split has only 114 videos, so threshold selection is unstable.
- DINOv2 was not used. CLIP was evaluated in v2 after the cached model became
  available on this machine.
- R3D-18 and MViT-v1-B features were evaluated under CV and validation but did
  not beat the ResNet-50 temporal models.
- Error-analysis brightness is sampled from decoded frames, but the remaining
  hypotheses are heuristic and are not causal explanations.
- Labels are source-folder video-level labels, not verified frame-level
  annotations.
- The model is a small research classifier from one dataset and camera setup.
  It must not be used for surveillance, accusation, or automated decisions
  about people.

## Key files

- `app.py` - root Streamlit application
- `src/accuracy_runner.py` - accuracy pipeline for extraction, validation, CV, selection, and final evaluation
- `results/experiments.csv` - full experiment log
- `results/selected_model.json` - validation-only frozen selection
- `results/final_test_metrics.json` - final held-out metrics after the single final run
- `results/models/r50_32_gru_aug.pt` - selected saved model
- `results/features/` - extracted feature arrays
- `results/predictions/` - validation prediction arrays
- `data/processed/splits.csv` - locked split manifest
- `reports/split_report.md` - split integrity report
- `reports/final_test_report.md` - final held-out result and diagnosis
- `src/v2/` - repeated group-CV experiment code
- `experiments/v2/results/folds.csv` - frozen repeated group folds
- `experiments/v2/reports/v2_report.md` - v2 comparison report
- `src/demo.py` - historical LinearSVC command-line demo
- `src/demo_app.py` - historical LinearSVC Streamlit demo
- `DATASET_ATTRIBUTION.md` - dataset credit, licence, and citation
