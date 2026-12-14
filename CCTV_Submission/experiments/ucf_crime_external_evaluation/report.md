# UCF-Crime external evaluation of the frozen baseline

Generated: `2026-11-19T12:36:42+00:00`

## Protocol

- Model: untouched `models/baseline_pipeline.joblib` (StandardScaler + LinearSVC, C=0.0001).
- Features: existing 8-frame ResNet-18 mean+std pipeline, 1024-d, config hash `f87b4d5d2873e9c5d6a3b27eb01b9cf845eea23301476791621b7b7faa4438c6`.
- No retraining, scaler refit, threshold change, or use of the 29 unknown-split videos.
- All 42 selected videos are UCF-Crime test-split: 21 Shoplifting with temporal annotations + 21 Normal sampled with seed 42.
- Original dataset, splits, model, and original test metrics were hash-verified unchanged.

## Whole-video results (42 videos, 21 per class)

| Metric | Value |
|---|---:|
| Accuracy | 0.2619 |
| Balanced accuracy | 0.2619 |
| Macro F1 | 0.2408 |
| Macro precision | 0.2321 |
| Macro recall | 0.2619 |

Confusion matrix (labels ordered Normal, Shoplifting): TN=9, FP=12, FN=19, TP=2.

- Normal: precision 0.3214, recall 0.4286, F1 0.3673.
- Shoplifting: precision 0.1429, recall 0.0952, F1 0.1143.
- False positives: 12; false negatives: 19.
- Original internal held-out test accuracy for reference: 0.7373 (118 videos, different dataset).

## Temporal sampling coverage

- Videos with at least one of 8 sampled frames inside the annotated event: 14/21.
- Median annotated event duration: 5.033 s.
- Median sampling step between consecutive frames: 10.429 s; maximum 69.305 s.
- Event intervals missed entirely by sampling: 7/21.

## Separate event-window evaluation (21 annotated Shoplifting events)

- Event-window recall: 0.4762.
- Whole-video recall on the same 21 videos: 0.0952.
- Paired outcomes: {'both_correct': 2, 'event_only_correct': 8, 'whole_only_correct': 0, 'both_wrong': 11}.
- No accuracy, balanced accuracy, macro F1, or false-positive rate is reported here: normal videos have no annotated event windows (-1), so any normal window would be invented.
- This is a deliberate change of sampling interval for a separate diagnostic, not a change to the frozen whole-video preprocessing.

## Limitations

- 42 videos is a small, artificially balanced sample; it does not represent real-world shoplifting prevalence.
- All normal videos are UCF-Crime test-split clips, and shoplifting split membership is verified for only 21 videos.
- Recording-group IDs for UCF-Crime are unavailable; potential overlap between source recordings cannot be assessed.
- Scene, camera, resolution, duration, and label-construction differences from the original Zenodo dataset are substantial.
- The eight-frame aggregate ignores motion and temporal order; decision scores are uncalibrated margins, not probabilities.

## Conclusion

The frozen pipeline processes UCF-Crime videos without error. The metrics above describe performance on one small balanced external sample only. They are not sufficient to declare good or poor generalization: sampling coverage, scene/recording bias, and the 42-video sample size must be considered together with the metrics.

## Outputs

- `commands.txt`
- `event_vs_whole_paired.csv`
- `event_window_metrics.json`
- `event_window_predictions.csv`
- `report.md`
- `run_external_evaluation.py`
- `run_metadata.json`
- `selection_manifest.csv`
- `selection_manifest.json`
- `temporal_sampling_analysis.csv`
- `temporal_sampling_summary.json`
- `whole_video_confusion_matrix.csv`
- `whole_video_metrics.json`
- `whole_video_per_class.csv`
- `whole_video_predictions.csv`
