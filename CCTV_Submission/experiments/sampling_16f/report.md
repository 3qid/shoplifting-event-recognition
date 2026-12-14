# 16-frame sampling experiment

Validation-only comparison. The test split was not selected, extracted, predicted, or scored.

## Single change

- Baseline: 8 evenly spaced frames, mean + standard deviation, StandardScaler + LinearSVC(C=0.0001).
- Experiment: 16 evenly spaced frames, same backbone, transforms, pooling, scaler, classifier, and threshold.
- No hyperparameter tuning.

## Validation metrics

| Metric | 8-frame baseline | 16-frame experiment | Delta |
|---|---:|---:|---:|
| Accuracy | 0.7807 | 0.7632 | -0.0175 |
| Balanced accuracy | 0.7844 | 0.7683 | -0.0161 |
| Macro precision | 0.7826 | 0.7676 | -0.0150 |
| Macro recall | 0.7844 | 0.7683 | -0.0161 |
| Macro F1 | 0.7805 | 0.7631 | -0.0174 |
| False positives | 9 | 9 | +0 |
| False negatives | 16 | 18 | +2 |
| FPR | 0.1731 | 0.1731 | +0.0000 |
| FNR | 0.2581 | 0.2903 | +0.0323 |

## Error transitions

- Baseline errors: **25**
- Experiment errors: **27**
- Baseline errors fixed: **1**
- New errors introduced: **3**

## Sampling coverage

- Median maximum gap, 8-frame baseline: **0.552 s**
- Median maximum gap, 16-frame experiment: **0.267 s**
- This does not prove that sampling caused any particular error; the dataset has no event timestamps.

## Integrity

- Frozen model SHA256 before: `cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8`
- Frozen model SHA256 after: `cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8`
- Model unchanged: **True**
- Test rows used: **0**

## Limitation

This is one validation-only experiment with a single sampling definition. No improvement is claimed unless the measured validation metrics support it.
