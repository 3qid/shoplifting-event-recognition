# Phase 7 experiment plan (pre-registered)

Pre-registered before running the experiment.

## Phase 6 finding addressed

Phase 6 found 25 validation errors (9 false positives, 16 false negatives), with
many errors close to the decision boundary. The saved representation is a static
mean + standard deviation aggregate over eight frames. False negatives often sit
on the Normal side of the feature space, and test errors had lower motion than
correctly classified videos. This is consistent with brief action evidence being
diluted by mean pooling, but the evidence is descriptive rather than causal.

## Hypothesis

Adding per-dimension temporal max pooling over the same eight ResNet-18 frame
embeddings will preserve brief high-activation evidence that mean + standard
deviation pooling can dilute. The expected benefit is higher Shoplifting recall
and macro F1 on validation. The expected trade-off is a possible increase in
false positives because max pooling can also amplify scene-specific activations.

## Single controlled change

- Reference: frozen Phase 4 `StandardScaler` + `LinearSVC(C=0.0001)` pipeline on
  the existing 1024-d mean + standard deviation features.
- Experiment: concatenate the existing 1024-d features with a 512-d
  per-dimension temporal maximum, giving 1536-d features.
- Classifier and preprocessing: unchanged `StandardScaler` +
  `LinearSVC(C=0.0001, class_weight=None)`, no threshold change.
- Frame sampling, backbone, weights, and transforms: unchanged.
- The scaler and classifier are fitted on training videos only.
- Validation videos are used only for comparison, not for tuning.
- No recording-group ID, dataset label, or other metadata is used as an input
  feature.

## Evaluation protocol

- Validation split only. No test predictions, labels, errors, or metrics will be
  computed or used.
- Report accuracy, balanced accuracy, macro F1, per-class precision/recall/F1,
  false-positive rate, false-negative rate, and confusion matrices for both
  models.
- Report paired changes and a group-clustered bootstrap interval for the
  validation difference, because validation has only 114 videos from 40 groups.
- Decision rule: do not claim improvement from accuracy alone. Require
  consistent direction in macro F1 and balanced accuracy, inspect the FP/FN
  trade-off, and treat differences whose uncertainty interval includes zero as
  inconclusive.

## Stop conditions

- Stop if any Phase 5 artifact or locked split has changed.
- Stop if the experiment would require test-set access for selection or tuning.
- Stop if temporal features cannot be extracted without changing the evaluation
  design.
- Do not retrain or overwrite the Phase 5 model, do not change the final test
  result, and do not deploy.
