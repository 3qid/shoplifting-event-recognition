# Phase 9 viva preparation

Thirty likely questions with beginner-friendly answers. The answers use the frozen project results. Where a question asks for an interpretation, the answer separates what the artifacts show from what is only plausible.

## A. Dataset and labels

### 1. What dataset did you use, and what are the classes?

The project uses the Zenodo dataset “Development of Dataset for Detection of Various Events” (DOI `10.5281/zenodo.10149996`). The two classes are **Normal** and **Shoplifting**. The local workspace contains **794 videos**: **363 Normal** and **431 Shoplifting**.

### 2. Why do your counts differ from the published counts?

The Zenodo description says 790 videos (360 Normal and 460 Shoplifting), but the local inventory found 794 (363 and 431). The project treats the actual files as authoritative because those are the videos used in every experiment. The difference is documented in `reports/dataset_inventory.md`; the workspace does not explain why the published and local counts differ.

### 3. What exactly is a label in this project?

A label is a **video-level source-folder label**. A clip in the `Normal` folder is treated as Normal, and a clip in the `Shoplifting` folder is treated as Shoplifting. There are no timestamps, bounding boxes, or verified frame-level annotations. So the label tells us the folder, not exactly when an event starts or ends.

### 4. Why might the labels be noisy?

Because they are folder labels, not independently verified event annotations. A mixed-label recording group can contain similar activity under different labels, and trimmed clips may not contain the relevant action. The project documents this as a limitation rather than silently relabelling the test set.

### 5. What is a recording group, and why does it matter?

A recording group is derived from the `main<ID>` prefix in the filename. Clips beginning with `main282`, for example, are treated as coming from the same original recording. The dataset has **268 groups**, and **91 groups contain both labels**, covering 384 videos. If clips from one recording appear in both training and test, the model can memorise the scene and the evaluation becomes too optimistic. That is why the split keeps whole groups together.

## B. Features and preprocessing

### 6. How is one video converted into a feature vector?

The system selects **8 evenly spaced frames** from the decoded video. Each frame is converted to RGB, resized to 256, centre-cropped to 224 × 224, normalised with ImageNet statistics, and passed through a frozen ImageNet-pretrained ResNet-18. Each frame becomes a **512-dimensional** embedding. The eight embeddings are aggregated by mean and standard deviation and concatenated into a **1024-dimensional** video vector.

### 7. Why did you choose ResNet-18 and eight frames?

ResNet-18 is a relatively small, well-known CNN with pretrained ImageNet weights, so it works as a practical feature extractor on CPU. Eight frames give some coverage of a short clip without making extraction too expensive. These were baseline choices, not the result of an exhaustive search. The project does not claim they are optimal.

### 8. What information is lost by mean + standard deviation pooling?

Frame order is lost. The model sees the average appearance and the variability across frames, but not whether something happened early, late, or in a particular sequence. It also does not explicitly model motion direction, pose, or object interactions. This is a central limitation and the motivation for the Phase 7 temporal experiment.

## C. Model and model selection

### 9. What model did you select?

The selected model is a scikit-learn pipeline with `StandardScaler` followed by `LinearSVC(C=0.0001, class_weight=None)`. The positive class is Shoplifting, and the default decision threshold is zero. The model version is `baseline-linsvc_c0p0001-20261102T062122Z`.

### 10. Why use LinearSVC instead of a deep network?

The goal was a reproducible baseline, not a state-of-the-art model. With 562 training videos and 1024-dimensional features, a linear classifier is fast, stable, and easy to analyse. It also makes the comparison in Phase 7 clean: only the feature representation changed, while the classifier stayed the same. A deep model could perform better, but it would need more compute and a separate, carefully controlled evaluation.

### 11. How did you choose the model?

Sixteen candidates were fitted on the training split only: nine Logistic Regression variants and seven LinearSVC variants. Selection used the **validation split only**. The primary metric was macro F1. Tie-breakers were lower false-positive rate, higher balanced accuracy, then earlier candidate order. The selected model had validation accuracy 0.7807, balanced accuracy 0.7844, and macro F1 0.7805. No test metric was used in the choice.

### 12. Why macro F1 rather than accuracy?

Macro F1 gives both classes equal weight, so a model cannot look good just by favouring the larger class. It also combines precision and recall. Accuracy is still reported, but macro F1 was the main selection metric because both Normal and Shoplifting matter. The FPR tie-breaker reflects the operational cost of falsely flagging normal behaviour.

## D. Splitting and leakage

### 13. How did you split the data?

The split used `StratifiedGroupKFold` with seven folds, then an exhaustive search over validation/test fold pairs. The result was **562 training**, **114 validation**, and **118 test** videos, with **193 / 40 / 35** recording groups. Pairwise path overlap and group overlap are both zero, and every usable video is assigned exactly once.

### 14. What is data leakage, and how did you prevent it?

Data leakage is when information from the test set, or from the same recording, influences training or model selection. The project prevents it by keeping whole recording groups in one split, fitting the scaler only on the 562 training videos, selecting the model only on validation, and locking the test set. Test rows used for training or selection: **0**.

### 15. Why is a random video-level split a problem here?

Because clips from the same recording can share the same scene, lighting, camera angle, and people. A random split could put one clip from a recording in training and another in test, letting the model recognise the scene rather than the behaviour. The group-aware split makes the evaluation harder and more honest.

## E. Metrics and confusion matrix

### 16. Explain the confusion matrix.

Rows are true labels and columns are predicted labels. For the test set: **37 true negatives**, **17 false positives**, **14 false negatives**, and **50 true positives**. A false positive is a Normal clip predicted as Shoplifting. A false negative is a Shoplifting clip predicted as Normal.

### 17. What is precision?

Precision is `TP / (TP + FP)`: of all clips the model flagged as Shoplifting, how many really were Shoplifting. On test, Shoplifting precision was **0.7463**, so about 75% of flagged clips were Shoplifting.

### 18. What is recall?

Recall is `TP / (TP + FN)`: of all real Shoplifting clips, how many the model found. On test, Shoplifting recall was **0.7812**, so about 78% of Shoplifting clips were found. Normal recall was **0.6852**.

### 19. What is F1, and why use macro F1?

F1 is the harmonic mean of precision and recall: `2 × precision × recall / (precision + recall)`. Macro F1 averages the Normal F1 and Shoplifting F1 equally. On test, macro F1 was **0.7341**. It is useful when both classes matter and the classes are not perfectly balanced.

### 20. What is balanced accuracy?

Balanced accuracy is the unweighted mean of the two class recalls. On test it was **0.7332**, the average of Normal recall 0.6852 and Shoplifting recall 0.7812. It prevents the larger class from dominating the score.

### 21. What are FPR and FNR, and why do they matter?

FPR is `FP / (FP + TN)`: the fraction of Normal clips wrongly flagged. On test it was **0.3148**, meaning 17 of 54 Normal clips were flagged. FNR is `FN / (FN + TP)`: the fraction of Shoplifting clips missed. On test it was **0.2188**, or 14 of 64. FPR matters because false alarms harm innocent people; FNR matters because missed events undermine the purpose of the system.

## F. Results, errors, and the temporal experiment

### 22. What was the final test result?

Test accuracy **0.7373**, balanced accuracy **0.7332**, macro F1 **0.7341**, weighted F1 **0.7365**, FPR **0.3148**, and FNR **0.2188**. The confusion matrix was **37 TN, 17 FP, 14 FN, 50 TP**. These numbers come from the frozen Phase 5 artifact and were not recomputed in Phase 9.

### 23. Why is the test result lower than validation?

Validation accuracy was 0.7807; test accuracy was 0.7373, a drop of 0.0434. The validation set had 114 videos from 40 groups, and the test set had 118 videos from 35 different groups. The drop may reflect sampling variation, different scenes, label differences, or the small validation sample. It is a descriptive gap, not proof of one specific cause.

### 24. Where does the model make errors?

Errors cluster by recording group. The top three error groups account for 40.0% of validation errors and 38.7% of test errors. Mixed-label groups have much higher error rates: 40.9% vs 10.0% on validation and 40.6% vs 9.3% on test at the video level. Many errors are near the decision boundary, but some are confident mistakes. False negatives often sit on the Normal side of the feature space.

### 25. What was the Phase 7 experiment, and what did it show?

Phase 7 added a per-dimension temporal maximum to the existing mean and standard deviation features, producing 1536-dimensional `[mean, std, max]` features. Everything else stayed the same. On validation, macro F1 fell from 0.7805 to 0.7454, accuracy fell from 0.7807 to 0.7456, and the experiment introduced two false positives and two false negatives while fixing none. It was **not supported** and **not adopted**.

### 26. Why did temporal max pooling fail?

The result shows that this specific change did not help. A plausible interpretation is that max pooling amplifies scene-specific or background activations and still does not model order. It is not proof that all temporal modelling is useless. A sequence model, optical flow, or frame-level aggregation could behave differently, but those were not tested here.

## G. Claims, ethics, and future work

### 27. Is 73.7% test accuracy good?

It is a moderate baseline result, not a deployable result. The test set is small (118 videos from 35 groups), the dataset is from one source, and the FPR is high. The model also has no calibration, no external validation, and no fairness analysis. A single accuracy number cannot answer whether the system is useful or safe.

### 28. What does the decision-function score mean?

`decision_function` returns a signed margin. A positive value favours Shoplifting; a negative value favours Normal. The magnitude is distance from the model's decision boundary, not a probability, confidence estimate, or evidence of intent. The project did not calibrate the scores, so they must not be presented as probabilities.

### 29. What ethical problems does this project raise?

CCTV analysis can affect privacy, consent, and power. A false positive could lead to suspicion, stopping, or reputational harm. The dataset labels are not legal facts, and the model has no demographic metadata, so fairness cannot be measured. The project therefore forbids automated accusations, requires human review and legal/ethical approval for any real use, and keeps the demonstration local.

### 30. What would you do next, and what can you not claim?

Next steps would be group-aware cross-validation inside training, genuinely temporal models, score calibration, cost-sensitive threshold selection on validation, external validation on another store or camera, and a label audit of high-error mixed-label groups. I cannot claim that this system detects theft in general, proves intent, produces calibrated probabilities, is fair across groups, or is ready for deployment.
