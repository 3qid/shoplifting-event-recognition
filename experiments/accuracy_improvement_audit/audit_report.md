# Accuracy-Improvement Audit

Created: `2026-11-05T09:47:43+00:00`

## Scope and isolation

- Read-only, training-only audit of the existing project artifacts.
- No model retraining, feature extraction, validation scoring, or test scoring.
- No Git command was run.
- No package was installed and no dataset or weight was downloaded.
- No existing dataset, split, label, feature, model, report, or experiment output was modified.
- Training rows read: `562` videos, `193` source groups, `189` corrected components.
- Validation rows read: `0`. Test rows read: `0`.
- Test videos, test features, test predictions, test metrics, and test error tables were not selected or used.
- The earlier proposal review had read `reports/phase9_final_report.md`, which contains locked test metrics. Those metrics were not used in this audit and are not used for the proposed experiment.

## Reproduced baseline

| Metric | Value |
|---|---:|
| Videos | 562 |
| Corrected components | 189 |
| Accuracy | 0.702847 |
| Balanced accuracy | 0.701735 |
| Macro F1 | 0.701257 |
| Group-balanced error | 0.300260 |
| FP / FN | 80 / 87 |
| Errors | 167 |

These values reproduce the corrected training-only OOF reference in `experiments/near_duplicate_rebaseline/`.

## Findings

### 1. The data is strongly grouped and source-homogeneous

- All 562 training videos are `640x352`; 561 are `30.0 fps`, one is `30.022 fps`.
- Durations are approximately `3.0-21.1 s` (median `3.9 s`).
- Training source groups range from 1 to 10 videos; `54` are singleton groups.
- `66` training groups are mixed-label, containing `276/562` videos (`49.1%`).
- Train classes are `257 Normal / 305 Shoplifting`; minority/majority ratio `0.8426`.
- No duplicate `sample_hash` values were found in training.

**Interpretation:** recording group, not just class, is a major data axis. A random video split would leak scene and source appearance; the corrected group-aware folds are necessary.

### 2. Mixed-label groups have much higher OOF errors

| Training subset | Videos | Errors | Error rate |
|---|---:|---:|---:|
| Mixed-label groups | 276 | 106 | 0.384058 |
| Pure-label groups | 286 | 61 | 0.213287 |

**Interpretation:** mixed-label groups are harder and may contain genuine within-recording label ambiguity, boundary effects, or label noise. This is descriptive, not causal.

### 3. Errors are broad but include a boundary-heavy component

- `101/189` components have at least one OOF error.
- Top 1 / 3 / 5 components contain `6 / 15 / 22` of `167` errors (`3.6% / 9.0% / 13.2%`).
- Median absolute decision score is `0.1609` for errors and `0.2806` for correct videos.
- `54/167` errors are within `|score| <= 0.10`; `97/167` are within `|score| <= 0.20`.
- Fold macro F1 ranges from `0.625757` to `0.766667`.

**Interpretation:** errors are not confined to a few bad groups. A substantial share sits near the decision boundary, but `70/167` errors are farther than `0.20` from it, so threshold adjustment alone is unlikely to solve the problem.

### 4. Source identity is strongly encoded in the frozen feature space

| Split | Top-1 identification | Null 95th percentile | Excess |
|---|---:|---:|---:|
| Train | 0.6909 | 0.0132 | +67.78 pp |
| Validation | 0.8532 | 0.0549 | +79.83 pp |

- Same-group, different-label mean cosine: train `0.9328`, validation `0.9425`.
- Different-group, same-label mean cosine: train `0.8408`, validation `0.8397`.
- Difference: train `+0.0920` `[+0.0821, +0.1011]`; validation `+0.1027` `[+0.0917, +0.1158]`.

**Interpretation (high confidence):** the frozen ResNet-18 representation encodes recording/source identity far above chance. This is consistent with source-scene overfitting, but the diagnostic does not prove causality.

### 5. Single-axis fixes have already failed

| Experiment | Change | Result |
|---|---|---|
| Temporal max | `[mean, std, max]` | Validation macro F1 `0.7454` vs `0.7805` |
| 16-frame sampling | 16 vs 8 frames | Validation macro F1 `0.7631` vs `0.7805` |
| Temporal difference | 6 motion statistics | OOF `0.702967` vs `0.701257`; gate failed |
| Field of view | letterbox instead of crop | OOF `0.683682` vs `0.705510`; gate failed |
| Classifier comparison | LinearSVC vs logistic regression | LinearSVC still best |
| Source-variance projection | remove top-k source directions | Selected `k=0`; no projection justified |
| Group-offset validation | leave-one-out score centering | Overall errors `24 -> 48`; not supported |

**Interpretation:** the bottleneck is more likely the frozen representation and source/scene structure than a missing hand-built temporal statistic, sampling density, crop policy, classifier family, or simple score calibration.

### 6. Near-duplicates and label ambiguity need care

- `15` near-duplicate pairs were detected at cosine `>= 0.99`.
- `9` cross source groups, `3` cross splits, `5` cross label.
- Training-only merged components: `main137`, `main139`, `main143`, `main71`.
- Only one training pair is cross-label: `main189_Trim1` (Normal) vs `main189_Trim2` (Shoplifting), cosine `0.994098`.
- Four validation pairs are cross-label: `main83`, `main203`, `main111`, `main220`.

**Interpretation:** some filename-derived source groups are imperfect proxies, and some near-duplicates cross label boundaries. Relabelling or deleting videos is not justified by this audit alone.

## Bottleneck ranking

| Rank | Bottleneck | Evidence | Confidence | Consequence |
|---:|---|---|---|---|
| 1 | Frozen representation / source-scene overfitting | Strong source identification; representation-only variants fail | High | Test a stronger frozen backbone under identical controls |
| 2 | Label ambiguity in mixed groups | `49.1%` of training videos in mixed groups; `38.4%` vs `21.3%` error | Medium-high | Audit labels/event boundaries before relabelling |
| 3 | Boundary and fold sensitivity | `97/167` errors within `0.20`; fold F1 `0.626-0.767` | Medium | Use grouped uncertainty and report fold spread |
| 4 | Limited data diversity | One dataset, one resolution, limited scenes, `54` singleton groups | Medium-high | More independent recordings matter more than more clips from existing groups |
| 5 | Class imbalance | `257/305`; ratio `0.8426` | Low | Not the first target; macro metrics already used |

## Data recommendation

- Do not add, remove, duplicate, or relabel data for the next experiment.
- Do not download external data or weights without explicit approval.
- For a later data phase, prioritise new independent recordings, cameras, stores, and scenes rather than more clips from existing source groups.
- Before any relabelling, manually audit mixed-label groups and the five cross-label near-duplicate pairs. Keep the original labels until evidence justifies a change.
- Treat `source_group` as a filename-derived proxy, not verified camera metadata.

## Recommended next experiment

**Name:** frozen backbone feature comparison: ResNet-50 vs ResNet-18.

**Single change:** replace the frozen ResNet-18 `IMAGENET1K_V1` backbone with frozen ResNet-50 `IMAGENET1K_V1`; keep the same eight frame indices, preprocessing, mean+standard-deviation pooling, `StandardScaler`, `LinearSVC(C=0.0001)`, corrected folds, metric definitions, and threshold at zero.

**Why this experiment:** it directly tests the highest-confidence bottleneck, the representation, while changing only one component. It reuses the frozen split/folds and does not require labels, test data, or classifier tuning.

**Dependency:** torchvision ResNet-50 `IMAGENET1K_V1` weights are not cached locally. The run requires approval to download `resnet50-0676ba61.pth` from `https://download.pytorch.org/models/resnet50-0676ba61.pth`. If approval is not given, the experiment must not run.

## Rejected alternatives

| Alternative | Reason rejected now |
|---|---|
| More temporal pooling/difference features | Two pre-registered temporal changes already failed; frame-level MIL would need re-extraction and has no stronger evidence |
| More frames or different field of view | 16-frame and letterbox experiments were worse |
| Classifier or threshold tuning | Classifier comparison selected LinearSVC; boundary errors are only part of the problem |
| Source-variance projection | Selected `k=0`; no projection justified |
| Group-offset or transductive calibration | Overall validation errors increased; not deployable for single-video inference |
| Relabel mixed groups or delete near-duplicates | Audit evidence is descriptive; changes would be unvalidated and risk destroying real data |
| Download external data | Not permitted without approval; does not test the current representation cleanly |

## Pre-registered evaluation

### Training-only OOF stage

- Fit per corrected fold: `StandardScaler` then `LinearSVC(C=0.0001, class_weight=None, dual="auto", tol=0.0001, max_iter=50000, random_state=42)`.
- Primary metric: pooled OOF macro F1.
- Success requires all of:
  - macro F1 `>= 0.706257` (baseline `0.701257` + `0.005`);
  - group-balanced error `<= 0.305260` (baseline `0.300260` + `0.005`);
  - no hyperparameter search and no validation/test feedback.
- Report paired group-clustered bootstrap with `10,000` resamples over the `189` components, seed `42`, as uncertainty evidence.
- If the OOF gate fails: stop, do not extract validation features, and write a negative report.

### Clean-validation confirmation stage, only if OOF passes

- Fit on all `562` corrected training videos and score the `111`-video / `38`-group clean validation subset once.
- Success requires:
  - macro F1 `>= 0.788626` (clean-validation baseline `0.783626` + `0.005`);
  - group-balanced error `<= 0.204561` (clean-validation baseline `0.199561` + `0.005`);
  - paired group-clustered bootstrap 95% CI for delta macro F1 not entirely below zero.
- Stop after reporting validation confirmation. Do not evaluate the test split in this experiment.

## Artifacts and integrity

New files created by this audit:

- `experiments/accuracy_improvement_audit/audit_analysis.py`
- `experiments/accuracy_improvement_audit/audit_output.json`
- `experiments/accuracy_improvement_audit/audit_report.md`

Proposed protocol files:

- `experiments/backbone_feature_comparison/protocol.md`
- `experiments/backbone_feature_comparison/protocol.json`

Frozen hashes reverified during this audit:

| Artifact | SHA256 |
|---|---|
| `models/baseline_pipeline.joblib` | `cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8` |
| `data/processed/features.npz` | `eae1f2cfa99b5a8276f25ff286af13a53e6269fc275095819c57ca2b7dab5753` |
| `data/annotations/labels.csv` | `e61d4f036d0ecec9c8d421030d40a0b399a0d11ad9ff6ed9b14d2565e17449b4` |
| `data/processed/splits.json` | `6e60d5400e0eed99a206acee90036fbc2a54790c79294986e7ffc92286cc7fbd` |

All existing integrity records checked (`near_duplicate_rebaseline`, `temporal_difference`, `field_of_view`, `source_variance_projection`) report `all_passed: true`.

Protocol hashes are canonical hashes over compact JSON with the `protocol_sha256` field omitted, not raw file-byte hashes:

- Stage 0: `82f09a06ef7cf81388b3dfd60a1114d24ba0a4038982377fcd5aa09a1fe7754d`
- Temporal difference: `61f5a9442f87bcb8e8d017f713fb151e4e965a99f8297e047f3eedd7299941f0`
- Field of view: `72e2485eb3cab17ab1d13b224a270e8b796af29eab6bbfca6b36c9b7682eeacb`

## Limitations

- The audit is training-only; it cannot establish validation or test improvement.
- Source groups are filename-derived proxies, not verified camera or store identities.
- Associations between mixed groups, source identity, and errors are descriptive, not causal.
- The clean validation subset is a restricted confirmation set, not a new independent test set.
- ResNet-50 requires a one-time weight download and longer CPU extraction; no download has occurred.
- The locked test set remains untouched and must not be used for this experiment.
