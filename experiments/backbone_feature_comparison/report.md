# Backbone feature comparison: frozen ResNet-50 vs frozen ResNet-18

- Generated: 2026-11-07T10:57:21.526168+00:00
- Protocol: `experiments/backbone_feature_comparison/protocol.md` (SHA256 `170f6caf6a01cbe038884ea599af5521291f58247ad93b763885e305ea2c51ba`)
- Backbone: `resnet50` `IMAGENET1K_V1` (frozen)
- Feature: mean+std over the exact eight stored frame indices, 4096-d
- Classifier: `StandardScaler` + `LinearSVC(C=0.0001)`, threshold 0.0
- Total runtime: 33.5 min

## Corrected training-only OOF

562 videos across 189 components and 5 group-aware folds.

| metric | value |
| --- | --- |
| accuracy | 0.713523 |
| balanced accuracy | 0.713102 |
| macro F1 | 0.712276 |
| group-balanced error | 0.295587 |
| false positives | 75 |
| false negatives | 86 |
| errors | 161 |

### Per-fold

| fold | train | test | macro F1 | accuracy | group error | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 450 | 112 | 0.709751 | 0.714286 | 0.337324 | 5 | 27 |
| 1 | 447 | 115 | 0.666501 | 0.695652 | 0.264350 | 29 | 6 |
| 2 | 448 | 114 | 0.745438 | 0.745614 | 0.305019 | 10 | 19 |
| 3 | 451 | 111 | 0.792186 | 0.792793 | 0.214460 | 10 | 13 |
| 4 | 452 | 110 | 0.616152 | 0.618182 | 0.364103 | 21 | 21 |

### OOF gate

- macro F1 0.712276 vs required >= 0.706257 (baseline 0.701257)
- group-balanced error 0.295587 vs required <= 0.305260 (baseline 0.300260)
- result: **PASS**

### Paired component-clustered bootstrap (OOF)

| metric | mean delta | 95% CI low | 95% CI high |
| --- | --- | --- | --- |
| delta_macro_f1 | +0.010857 | -0.026956 | +0.048205 |
| delta_accuracy | +0.010483 | -0.027257 | +0.047452 |
| delta_balanced_accuracy | +0.011227 | -0.026724 | +0.048679 |
| delta_group_balanced_error_rate | -0.004395 | -0.049132 | +0.042155 |
| delta_errors | -5.850500 | -27.000000 | +15.000000 |
| delta_false_positive | -4.938300 | -21.000000 | +11.000000 |
| delta_false_negative | -0.912200 | -17.000000 | +16.000000 |

## Clean validation confirmation

111 videos across 38 groups. Model fit on all 562 corrected training videos.

| metric | value |
| --- | --- |
| accuracy | 0.702703 |
| balanced accuracy | 0.705882 |
| macro F1 | 0.702606 |
| group-balanced error | 0.302120 |
| false positives | 13 |
| false negatives | 20 |
| errors | 33 |

- Baseline accuracy 0.783784, macro F1 0.783626
- Delta accuracy -0.081081, delta macro F1 -0.081020, delta group error +0.102558

| requirement | result |
| --- | --- |
| macro F1 >= 0.788626 | FAIL |
| group error <= 0.204561 | FAIL |
| bootstrap 95% CI not entirely below zero | FAIL |
| accuracy >= 0.80 (user goal) | FAIL |

### Paired component-clustered bootstrap (validation)

| metric | mean delta | 95% CI low | 95% CI high |
| --- | --- | --- | --- |
| delta_macro_f1 | -0.083681 | -0.173679 | -0.000113 |
| delta_accuracy | -0.082097 | -0.169811 | +0.000000 |
| delta_balanced_accuracy | -0.082939 | -0.171960 | -0.001139 |
| delta_group_balanced_error_rate | +0.102638 | -0.013893 | +0.220992 |
| delta_errors | +9.011700 | +0.000000 | +18.000000 |
| delta_false_positive | +4.004200 | -1.000000 | +11.000000 |
| delta_false_negative | +5.007500 | -2.000000 | +12.000000 |

## Conclusion

Frozen ResNet-50 features passed the OOF gate but did not meet the 80% clean-validation accuracy goal (or the confirmation requirements).

The locked test split was not selected, read, extracted, predicted, or scored.

## Integrity

- Protected artifacts unchanged: yes
- Test rows selected/read/extracted/predicted/scored: 0/0/0/0/0
- Cache files written: 673
- Finite features: yes

## Limitations

- ResNet-50 is still a frozen ImageNet backbone and may not remove source/scene identity.
- The clean validation subset is a restricted confirmation set, not a new independent test set.
- Source groups are filename-derived proxies and the dataset is small.
- The locked test result was not re-evaluated.

