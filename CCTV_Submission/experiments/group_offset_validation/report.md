# Group-offset validation diagnostic

## Purpose

Test whether leave-one-out source-group decision-score centering reduces validation errors, especially mixed-label group errors. This is a diagnostic experiment, not a model-selection result.

## Data isolation

- Selected split: **validation only**
- Full validation: **114 videos, 40 source groups**
- Paired eligible subset: **109 videos, 35 source groups**
- Excluded singleton videos: **5 videos, 5 groups** (all Shoplifting)
- Test videos selected: **0**
- Test videos scored: **0**
- Test predictions or metrics written: **no**
- Frozen model retrained or modified: **no**

The five excluded singleton videos are reported separately. Full-validation baseline metrics and paired-subset metrics are not treated as directly comparable.

## Method

For every validation video in a group with at least two validation videos:

1. Take the decision scores of the other validation videos in the same `source_group`.
2. Use their median as the leave-one-out group offset.
3. Subtract that offset from the video's own decision score.
4. Predict Shoplifting if the adjusted score is `>= 0.0`; otherwise Normal.

No labels are used to calculate offsets. No training or test scores are used. The frozen model, features, split, threshold, and classifier are unchanged.

## Full validation baseline (114 videos)

| Metric | Value |
|---|---:|
| Accuracy | 0.7807 |
| Balanced accuracy | 0.7844 |
| Macro F1 | 0.7805 |
| Confusion matrix `[[TN, FP], [FN, TP]]` | `[[43, 9], [16, 46]]` |
| FP / FN | 9 / 16 |
| FPR / FNR | 0.1731 / 0.2581 |
| Errors | 25 |

## Paired eligible subset (109 videos)

### Summary

| Comparison | Videos | Accuracy | Balanced accuracy | Macro F1 | FP | FN | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 109 | 0.7798 | 0.7819 | 0.7798 | 9 | 15 | 24 |
| Adjusted | 109 | 0.5596 | 0.5604 | 0.5596 | 22 | 26 | 48 |

### Group type

| Comparison | Videos | Accuracy | Balanced accuracy | Macro F1 | FP | FN | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixed baseline | 44 | 0.5909 | 0.6000 | 0.5901 | 6 | 12 | 18 |
| Mixed adjusted | 44 | 0.6818 | 0.6833 | 0.6812 | 6 | 8 | 14 |
| Pure baseline | 65 | 0.9077 | 0.9077 | 0.9077 | 3 | 3 | 6 |
| Pure adjusted | 65 | 0.4769 | 0.4773 | 0.4768 | 16 | 18 | 34 |

Mixed-group error change: **-4**. Pure-group error change: **+28**.

### Prediction transitions

- Baseline errors: **24**
- Adjusted errors: **48**
- Baseline errors corrected: **9**
- New errors introduced: **33**
- Net error change: **+24**
- Still errors: **15**
- Still correct: **52**

### Group-clustered uncertainty

Paired group-clustered percentile bootstrap over **35 eligible source groups**:

- Requested resamples: **2000**
- Valid resamples: **2000**
- Delta errors mean: **+23.811**, 95% interval **[+11.000, +37.000]**
- Delta macro F1 mean: **-0.2176**, 95% interval **[-0.3425, -0.0952]**
- Delta balanced accuracy mean: **-0.2176**, 95% interval **[-0.3421, -0.0915]**

This resamples whole source groups using fixed adjusted scores; offsets are not recomputed inside each resample.

Mixed-group-only paired group-clustered bootstrap over **13 mixed source groups**:

- Valid resamples: **2000**
- Delta errors mean: **-4.080**, 95% interval **[-10.000, +2.000]**
- Delta macro F1 mean: **+0.0964**, 95% interval **[-0.0387, +0.2378]**

The mixed-only error reduction is directionally favorable, but this interval includes zero and the overall effect is clear harm.

## Hypothesis verdict

**Verdict: `not_supported_overall`**

The adjusted rule reduced mixed-group errors from **18 to 14** and improved mixed-group macro F1 from **0.5901 to 0.6812**. However, pure-group errors rose from **6 to 34**, and total paired errors rose from **24 to 48**. The overall group-clustered interval is entirely above zero, so leave-one-out group centering is not supported as a correction.

Rule: supported only if the paired eligible total errors decrease, mixed-group errors decrease, and the paired group-bootstrap 95% interval for delta errors is entirely below zero. Clearly worse overall performance is reported as not supported even if the mixed-only error count falls.

This experiment cannot establish causality. The mixed-only reduction is consistent with group-level score offsets contributing to some mixed-group errors, but it is not statistically decisive and the same adjustment destroys performance on pure-label groups.

## Important limitations

- The paired eligible subset has only **109 videos in 35 groups**; mixed groups contain only **13 groups**.
- The five excluded singleton videos are all Shoplifting, so the paired subset has a different class balance from full validation.
- Leave-one-out group centering removes group-level offsets, but it can also remove genuine group-level class priors.
- This is a **transductive diagnostic**: it requires multiple clips from the same source group. It is not suitable for a real-time system that receives one video at a time.
- Even if adjusted results improve, that does not establish generalization to new groups, new cameras/scenes, or one-video inference.
- Labels remain source-folder video-level labels and were not independently verified.

## Integrity

- Frozen model SHA256 before: `cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8`
- Frozen model SHA256 after: `cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8`
- Model unchanged: **True**
- Reproduced scores and predictions matched the saved baseline validation predictions.
- Reproduced baseline metrics matched `models/model_metadata.json`.
- No existing reports, features, labels, splits, model, threshold, or experiment outputs were modified.
