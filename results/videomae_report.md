# VideoMAE experiment report

Generated: `2026-11-05T13:04:25Z`

## Scope and safeguards

- Scope: training-only corrected group-aware OOF comparison against the frozen ResNet-18 baseline.
- Clean validation is evaluated at most once, and only when the pre-specified OOF gate passes.
- The locked test split was not evaluated.
- No baseline artifact was modified.
- This is not a deployment or real-world theft-detection claim.

## Environment

- Platform: `Windows-11-10.0.26200-SP0`
- Python: `3.13.13`
- Torch: `2.12.0`
- Transformers: `5.10.2`
- scikit-learn: `1.8.0`
- OpenCV: `unknown`
- CUDA available: `False`
- Device: `cpu`
- Model: `MCG-NJU/videomae-base-finetuned-kinetics`
- Frames per clip: `16`
- Default clips: `4`
- Ablation clips: `[1, 2, 4, 6]`
- QKV bias compatibility layers patched: `12`
- Config hash: `95cc9292c098973d4683f842ba6dde5f5bee422303c7e8e2ff6b80a7d8a9901e`

## Out-of-fold results

- Training videos: **562**
- Folds: **5**
- Corrected components: **189**

| Candidate | Feature set | Classifier | K | Macro F1 | Group-balanced error | PR-AUC | ROC-AUC | FP | FN |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `videomae_meanstd_logreg` | VideoMAE mean+std | logreg | 4 | 0.711505 | 0.278544 | 0.830701 | 0.800740 | 80 | 81 |
| `videomae_meanstd_linsvc` | VideoMAE mean+std | linsvc | 4 | 0.732228 | 0.254640 | 0.839962 | 0.800485 | 67 | 83 |
| `videomae_meanstd_resnet_logreg` | VideoMAE mean+std + ResNet-18 | logreg | 4 | 0.724928 | 0.260851 | 0.802039 | 0.790534 | 81 | 72 |
| `videomae_meanstd_resnet_linsvc` | VideoMAE mean+std + ResNet-18 | linsvc | 4 | 0.732432 | 0.270079 | 0.839593 | 0.810053 | 65 | 85 |
| `resnet_meanstd_linsvc_balanced` | ResNet-18 mean+std | linsvc | 8 | 0.706983 | 0.300084 | 0.782921 | 0.766358 | 76 | 88 |
| `resnet_meanstd_logreg_balanced` | ResNet-18 mean+std | logreg | 8 | 0.696590 | 0.280396 | 0.766522 | 0.757352 | 87 | 82 |

ResNet-18 rows use the same balanced classifier as the VideoMAE candidates and are matched controls, not selection candidates.


### Baseline reference

- Baseline macro F1: **0.701257**
- Baseline group-balanced error: **0.300260**

### Matched classifier control

- ResNet-18 + balanced LinearSVC macro F1: **0.706983**
- ResNet-18 + balanced LinearSVC group-balanced error: **0.300084**
- VideoMAE-only selected candidate macro F1 delta vs control: **+0.025245**
- VideoMAE-only selected candidate group-balanced error delta vs control: **-0.045444**

### Acceptance gate

- Selection pool: VideoMAE-only candidates; ResNet-only controls and concatenated ResNet candidates are not selection candidates
- Selected candidate: `videomae_meanstd_linsvc`
- Selected macro F1: **0.732228**
- Required macro F1: **0.706257**
- Macro F1 gain: **+0.030971**
- Selected group-balanced error: **0.254640**
- Maximum allowed group-balanced error: **0.305260**
- Group-balanced error delta: **-0.045620**
- Gate status: **PASS**

### Group-clustered bootstrap

- Paired delta macro F1 mean: **+0.031647**
- 95% CI: **[-0.009322, +0.074059]**
- Probability delta > 0: **0.9295**
- Valid resamples: **2000**
- The 95% CI includes zero, so the OOF improvement is directionally positive but not statistically conclusive.

### Threshold analysis (OOF probabilities)

Threshold candidate: `videomae_meanstd_logreg`.

| Threshold | Precision | Recall | F1 | FP | FN |
|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.579767 | 0.977049 | 0.727717 | 216 | 7 |
| 0.20 | 0.632159 | 0.940984 | 0.756258 | 167 | 18 |
| 0.30 | 0.671717 | 0.872131 | 0.758916 | 130 | 39 |
| 0.40 | 0.691429 | 0.793443 | 0.738931 | 108 | 63 |
| 0.50 | 0.736842 | 0.734426 | 0.735632 | 80 | 81 |
| 0.60 | 0.768657 | 0.675410 | 0.719023 | 62 | 99 |
| 0.70 | 0.832579 | 0.603279 | 0.699620 | 37 | 121 |
| 0.80 | 0.870056 | 0.504918 | 0.639004 | 23 | 151 |
| 0.90 | 0.920000 | 0.301639 | 0.454321 | 8 | 213 |

- Suggested high-recall threshold: **0.24** (precision 0.650235, recall 0.908197, target recall 0.90, met=True).

## Ablations

- Not run. Exact K=1,2,6 extraction was deferred because it adds several hours of CPU time.

## Clean validation

- Evaluated: **True** (single access after OOF gate passed)
- Candidate: `videomae_meanstd_linsvc`
- Videos: **111**
- Groups: **38**
- Selected C: **0.0001**
- Macro F1: **0.756757** (baseline 0.783626, delta -0.026869)
- Group-balanced error: **0.247880** (baseline 0.199561, delta +0.048319)
- Shoplifting precision/recall/F1: **0.823529 / 0.700000 / 0.756757**
- Normal precision/recall/F1: **0.700000 / 0.823529 / 0.756757**
- FP/FN/errors: **9 / 18 / 27**
- PR-AUC: **0.858665**
- ROC-AUC: **0.816993**

## Decision

- **Do not adopt the VideoMAE candidate.** The OOF gate passed, but clean validation did not confirm the improvement.
- Validation macro F1 delta vs baseline: **-0.026869**.
- Validation group-balanced error delta vs baseline: **+0.048319**.
- The frozen ResNet-18 baseline remains the reference model.

## Interpretation

- The OOF result is the primary evidence. Validation is a restricted confirmation subset, not a new independent test set.
- The test split remains locked and was not evaluated.
- CPU-only extraction makes the experiment slower; the optional YOLO person-crop variant was not attempted because no GPU is available.
- Concatenating ResNet-18 with VideoMAE did not materially improve OOF macro F1 over VideoMAE-only LinearSVC and worsened group-balanced error.
- The matched ResNet-18 control with the same balanced LinearSVC reached OOF macro F1 0.706983, so class weighting alone does not explain the VideoMAE OOF gain.
- The source labels are clip-level folder labels, not independently verified frame-level annotations.
- The linear classifiers are not calibrated for operational decision-making.

## Reproduce

```powershell
python -B run_videomae_experiment.py --config configs/videomae.yaml --stage extract --k 4
python -B run_videomae_experiment.py --config configs/videomae.yaml --stage oof
# Run validation only once, and only after the OOF gate passes:
python -B run_videomae_experiment.py --config configs/videomae.yaml --stage validation
python -B run_videomae_experiment.py --config configs/videomae.yaml --stage report
```

Do not rerun validation after it has been accessed; use a fresh experiment directory for a new confirmation study.
The optional `--stage ablations` command was not run for this report because exact K=1,2,6 extraction adds several hours of CPU time.

Intermediate outputs are under `experiments/videomae_experiment/`.
