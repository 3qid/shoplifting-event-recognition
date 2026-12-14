# CCTV-Based Shoplifting Pattern Recognition: A Reproducible Linear Baseline

**Final academic report (Phase 9 draft)**

Prepared: 3 November 2026

| Submission field | Value |
|---|---|
| Student | Confirm from module records |
| Module / programme | Confirm from module handbook |
| Supervisor | Confirm from module records |
| Citation style | APA 7th used provisionally; confirm required style |

> This report is based on the artifacts already produced in Phases 1–8. No model was retrained, no test-set experiment was added, and the locked test result was not changed. The draft uses author–date citations because no required citation style was found in the project files; see Appendix C.

## Evidence conventions

The report uses three labels to separate evidence from interpretation:

- **Verified result:** a number or fact read directly from a saved project artifact.
- **Interpretation:** a reasoned explanation that is consistent with the results but not proven by them.
- **Future work:** a proposal that has not been implemented or evaluated.

This distinction matters because the project is a small, single-dataset baseline. It does not establish real-world theft detection, criminal intent, or deployment readiness.

## 1. Abstract

This project develops and evaluates a reproducible baseline for binary video classification of short CCTV-like clips as **Normal** or **Shoplifting**. The workspace contains 794 videos (363 Normal and 431 Shoplifting) from the Zenodo dataset “Development of Dataset for Detection of Various Events.” Labels are source-folder, video-level labels; no frame-level timestamps, bounding boxes, or identities are available. Because clips from the same original recording can appear in both source folders, the project uses a recording-group-aware split to prevent group leakage. The final split contains 562 training, 114 validation, and 118 test videos, with zero path or group overlap between splits.

Each video is represented by eight evenly spaced frames passed through an ImageNet-pretrained ResNet-18. The 512-dimensional frame embeddings are aggregated by mean and standard deviation into a 1024-dimensional video feature. A `StandardScaler` and `LinearSVC(C=0.0001)` pipeline is fitted on the training split. Model selection used only the validation split and selected the LinearSVC on validation macro F1 (0.7805), balanced accuracy (0.7844), and accuracy (0.7807). The official held-out test evaluation, performed once in Phase 5, produced accuracy 0.7373, balanced accuracy 0.7332, and macro F1 0.7341. The confusion matrix was 37 true negatives, 17 false positives, 14 false negatives, and 50 true positives.

A validation-only Phase 7 experiment added temporal max pooling to produce 1536-dimensional `[mean, standard deviation, max]` features. It did not improve validation macro F1 (0.7454 versus 0.7805), introduced two false positives and two false negatives, and fixed no baseline errors. The experiment was therefore not adopted. Error analysis found that errors cluster by recording group and that mixed-label recording groups have much higher error rates than pure groups; these are descriptive associations, not proven causes. The final result is a transparent research baseline, not a calibrated probability model and not evidence of theft or criminal intent.

## 2. Introduction and problem statement

Retail CCTV systems produce large amounts of video that is difficult to review continuously. Automated triage could help staff identify clips that deserve human review, but a useful system must be evaluated carefully: it must separate training, validation, and test data; it must avoid leakage between clips from the same recording; and it must communicate uncertainty and limitations. The shoplifting literature includes both deep video models and anomaly-detection approaches, but reported performance is often difficult to compare because datasets, splits, and label definitions differ (Muneer et al., 2023; Sultani et al., 2018).

The problem addressed here is deliberately narrower than “detect theft.” The task is **binary clip classification**: given one short video, predict whether its dataset label is Normal or Shoplifting. The model receives no person identity, no tracking history, no store layout, and no timestamp annotation. The output is a dataset label and a raw classifier score. It is not a legal conclusion, a probability of guilt, or a measure of intent.

The project therefore asks:

1. How well does a simple, reproducible linear classifier perform on this dataset when evaluation leakage is controlled?
2. Where does it fail, and what do those failures suggest about the representation and the data?
3. Does a small temporal-pooling change improve validation performance?
4. What can and cannot be claimed from the resulting test result?
5. What ethical and practical safeguards are required before any real-world use?

## 3. Aim, objectives, and scope

### Aim

To build and evaluate a reproducible, leakage-aware baseline for Normal versus Shoplifting video classification, and to document its performance, errors, limitations, and ethical boundaries.

### Objectives

1. Verify the local dataset inventory and preserve source-folder labels without silently relabelling clips.
2. Create a recording-group-aware train/validation/test split with no group overlap.
3. Extract a fixed, cached ResNet-18 feature representation for every readable video.
4. Fit and select a linear classifier using the training split only, with validation-only model selection.
5. Evaluate the frozen selected model once on the locked test split.
6. Analyse validation and test errors descriptively without changing the model.
7. Test one pre-registered temporal-pooling change on validation only.
8. Add readiness checks and a local demonstration that do not retrain or expose the test set.

### Scope

In scope:

- 794 short videos from one public dataset.
- Binary clip-level classification.
- Static appearance features from eight sampled frames.
- A linear classifier baseline.
- Reproducibility, error analysis, a negative temporal experiment, and ethical discussion.

Out of scope:

- Frame-level temporal localisation of a theft event.
- Person identification, face recognition, or tracking.
- Real-time deployment, alerting, or store integration.
- Estimating intent, guilt, or legal responsibility.
- Claims of generalisation to other stores, cameras, countries, or populations.
- A new test-set experiment in Phase 9.

## 4. Related work

### 4.1 Video action recognition and temporal modelling

Early deep video recognition separated appearance and motion. Simonyan and Zisserman (2014) proposed a two-stream network in which a spatial stream sees still frames and a temporal stream sees dense optical flow. C3D showed that 3D convolutions can learn spatiotemporal features directly from video (Tran et al., 2015). Temporal Segment Networks sampled sparse segments across a video and aggregated their predictions, which is relevant when clips are short and compute is limited (Wang et al., 2016). I3D inflated 2D ImageNet filters into 3D filters and demonstrated strong transfer from large-scale video pretraining (Carreira & Zisserman, 2017).

These methods establish an important point: appearance features alone do not explicitly model motion or temporal order. The present project uses a static mean-plus-standard-deviation representation over eight frames. It is therefore closer to a frame-aggregation baseline than to a true action-recognition model.

### 4.2 CNN features and transfer learning

ResNet introduced residual connections that made very deep convolutional networks trainable (He et al., 2016). ImageNet pretraining provides a broad visual representation learned from a large still-image dataset (Deng et al., 2009). Using a frozen ImageNet-pretrained ResNet-18 as a feature extractor is a practical baseline when labelled video is limited and compute is constrained. It does not fine-tune the backbone on the target data, so it cannot adapt low-level filters specifically to shoplifting behaviour.

### 4.3 Surveillance anomaly detection

Hasan et al. (2016) learned temporal regularity in video and treated deviations as anomalies. Sultani et al. (2018) formulated real-world surveillance anomaly detection with weak video-level labels and multiple-instance learning. These approaches are relevant because surveillance data often has coarse labels, but they also show why evaluation is difficult: anomalous events may occupy only part of a clip, and labels may not localise them.

### 4.4 Shoplifting-specific work

Muneer et al. (2023) developed a shoplifting benchmark and proposed a hybrid Inception V3 and BiLSTM model, reporting 81% accuracy on their 900-video dataset with 2D and 3D CNN baselines. Their dataset description and split protocol differ from the present workspace. The Zenodo release used here describes 790 videos, while the local inventory contains 794; the associated paper describes 900 balanced clips. This project therefore uses the actual local files and does not treat the published 81% as a directly comparable result.

### 4.5 Gap addressed by this project

The project does not claim a new state-of-the-art model. Its contribution is a **reproducible, group-aware baseline with a frozen test result, a documented negative temporal experiment, and explicit ethical boundaries**. This is useful because a carefully evaluated simple baseline is a stronger foundation for later work than an unreproducible comparison.

## 5. Dataset description and limitations

### 5.1 Source and inventory

- **Dataset:** “Development of Dataset for Detection of Various Events”
- **DOI:** https://doi.org/10.5281/zenodo.10149996
- **Creators:** Muneer and Saddique (2023)
- **License:** CC BY 4.0, as stated on the Zenodo record
- **Capture:** mobile phones and IP cameras, according to the Zenodo description
- **Local classes:** `Normal` and `Shoplifting`

The local inventory is authoritative for this project because published counts do not match the files in the workspace.

| Class | Actual local videos | Published on Zenodo | Difference |
|---|---:|---:|---:|
| Normal | 363 | 360 | +3 |
| Shoplifting | 431 | 460 | -29 |
| **Total** | **794** | **790** | **+4** |

Six `Picture*.png` files in the shoplifting folder were excluded because they are not videos. All 794 videos opened successfully and decoded a first frame. All are 640 × 352 pixels. Durations range from 2.53 s to 21.05 s, with mean 3.85 s and median 3.90 s. No exact duplicate videos were found. One pair had the same byte size but different full hashes, so it was not treated as a duplicate.

### 5.2 Labels and recording groups

Labels come from the source folders. They are **video-level labels**, not independently verified frame-level annotations. There are no timestamps, bounding boxes, or person identities. A clip labelled Shoplifting is therefore assumed to contain a shoplifting event somewhere in the clip, but the exact event boundaries are unknown.

A recording group is derived from the `main<ID>` filename prefix. The dataset contains 268 recording groups. Ninety-one groups contain clips from both labels, covering 384 videos. This is why a naive video-level split would leak recording-specific appearance between train and test.

### 5.3 Dataset limitations

- Published and local counts differ; the reason is not documented in the workspace.
- Labels may contain noise or ambiguity, especially in mixed-label groups.
- The clips are short and may be trimmed in ways that exclude the relevant action.
- The dataset comes from one source collection and a limited set of scenes and cameras.
- No demographic or store metadata is available, so fairness across groups cannot be assessed.
- No frame-level annotation is available, so the model cannot be trained or evaluated for temporal localisation.

## 6. Methodology and system architecture

### 6.1 Overview

The system has eight stages:

```text
Raw MP4 clips
  -> read-only inventory and label verification
  -> recording-group-aware train / validation / test split
  -> 8 evenly spaced frames per video
  -> frozen ImageNet ResNet-18 -> 512-d per frame
  -> mean + standard deviation -> 1024-d video feature
  -> StandardScaler -> LinearSVC(C=0.0001)
  -> label + decision-function margin
  -> validation selection, one frozen test evaluation
  -> error analysis, validation-only temporal experiment, readiness checks
```

### 6.2 Frame sampling and feature extraction

For each video, OpenCV decoded the clip and selected **eight evenly spaced frame indices** over the decoded frame count. Each frame was converted from BGR to RGB, resized to 256 pixels on the shorter side with bilinear interpolation, centre-cropped to 224 × 224, converted to a tensor, and normalised with the ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.

The frames passed through torchvision ResNet-18 with `IMAGENET1K_V1` weights. The final fully connected layer was replaced with `Identity`, producing a 512-dimensional embedding per frame. The eight embeddings were aggregated by element-wise mean and element-wise standard deviation, concatenated into a 1024-dimensional vector. The implementation used PyTorch and torchvision for feature extraction (Paszke et al., 2019).

Important properties:

- The backbone was **frozen**; it was not fine-tuned on this dataset.
- The feature extraction did not use labels to choose frames or features.
- Mean and standard deviation discard frame order.
- Eight frames are a compute and coverage compromise, not a tuned temporal design.
- The feature cache is keyed by video path, sample hash, file size, and extraction configuration.

### 6.3 Model and score

The selected pipeline is implemented with scikit-learn (Pedregosa et al., 2011):

1. `StandardScaler`
2. `LinearSVC(C=0.0001, class_weight=None, max_iter=50000, tol=0.0001, dual="auto")`

The positive class is Shoplifting. The model's `decision_function` returns a signed margin. A positive score favours Shoplifting and a negative score favours Normal. The default threshold is zero. The score is **not a probability**, was not calibrated, and its magnitude is not a confidence estimate.

### 6.4 Evaluation metrics

With Shoplifting as the positive class:

- Accuracy = correct predictions / all predictions.
- Precision = TP / (TP + FP).
- Recall = TP / (TP + FN).
- F1 = harmonic mean of precision and recall.
- Macro F1 = unweighted mean of the two class F1 scores.
- Balanced accuracy = unweighted mean of the two class recalls.
- False-positive rate (FPR) = FP / (FP + TN): Normal clips flagged as Shoplifting.
- False-negative rate (FNR) = FN / (FN + TP): Shoplifting clips missed as Normal.

Macro metrics were used because both classes matter and the dataset is not perfectly balanced. Accuracy alone could obscure poor performance on one class.

## 7. Data splitting and leakage prevention

The split was built with `StratifiedGroupKFold` using seven folds, followed by an exhaustive search over validation/test fold pairs. The selected pair was validation fold 0 and test fold 3. The group key was `source_group`, derived from `main<ID>`.

Exact 70/15/15 is not possible when whole recordings must stay in one split. The selected split is the closest achievable result:

| Split | Videos | Share | Groups | Normal | Shoplifting |
|---|---:|---:|---:|---:|---:|
| Train | 562 | 70.8% | 193 | 257 | 305 |
| Validation | 114 | 14.4% | 40 | 52 | 62 |
| Test | 118 | 14.9% | 35 | 54 | 64 |

Leakage controls:

- Pairwise path overlap: **0**.
- Pairwise recording-group overlap: **0**.
- Every usable video assigned exactly once: **true**.
- Test set locked before model selection: **true**.
- Scaler fitted on the **562 training rows only**.
- Test rows used for training or selection: **0**.
- Model selection used the 114-video validation split only.
- Phase 7 used train and validation only; its temporal cache contains **0** test rows.
- Phase 8 performed no retraining and no test re-evaluation.

The test features were extracted and cached in Phase 3, but no test label or test performance was used for any modelling choice. The official test evaluation was performed once in Phase 5 after 48 integrity checks passed. Phase 6 recomputed the same predictions for error analysis and confirmed they matched the saved model; it did not change the model or threshold.

## 8. Experimental setup and model selection

### 8.1 Environment

- Operating system: Windows 11, 64-bit.
- Python: 3.13.13.
- CPU execution.
- PyTorch 2.12.0, torchvision 0.27.0.
- scikit-learn 1.8.0, NumPy 2.4.6, pandas 3.0.3.
- OpenCV 4.14.0.94.
- Matplotlib 3.10.9, joblib 1.5.3.
- Streamlit 1.66.1, pytest 9.2.0.
- Random seed: 42.

### 8.2 Feature extraction results

- Videos processed: **794**.
- Successfully cached: **794**.
- Failures: **0**.
- Combined matrix: **794 × 1024**, `float32`, all finite.
- Cold extraction time: **446.1 s** on CPU.
- Later validated warm-cache run: **1.03 s** with all 794 entries reused.
- Model file SHA256: `cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8`.

### 8.3 Candidate grid

Sixteen candidate pipelines were fitted on the training split only. Each was `StandardScaler` followed by one linear classifier:

- Logistic Regression, unweighted: C = 0.0001, 0.001, 0.01, 0.1, 1, 10.
- Logistic Regression, `class_weight=balanced`: C = 0.001, 0.01, 0.1.
- LinearSVC, unweighted: C = 0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10.

Selection used validation macro F1 as the primary metric. Tie-breakers were lower FPR, higher balanced accuracy, then earlier candidate order. No test metric was computed during selection.

### 8.4 Selected model and validation result

The selected candidate was `linsvc_c0.0001`:

- Validation accuracy: **0.7807**.
- Validation balanced accuracy: **0.7844**.
- Validation macro precision: **0.7826**.
- Validation macro recall: **0.7844**.
- Validation macro F1: **0.7805**.
- Validation weighted F1: **0.7811**.
- Validation FPR: **0.1731**.
- Validation FNR: **0.2581**.
- Validation confusion matrix: TN **43**, FP **9**, FN **16**, TP **46**.
- Model version: `baseline-linsvc_c0p0001-20261102T062122Z`.

A plausible alternative was `logreg_balanced_c0.001`: validation macro F1 0.7713, FNR 0.2419, FPR 0.2115. It missed fewer Shoplifting clips but produced more false alarms. The project retained the higher-macro-F1 LinearSVC because it was selected before test evaluation and the choice was not changed afterwards.

**Training-set metrics were not used for reporting or selection.** The training split was used to fit the scaler and classifier; model selection was validation-only. This is why the report does not quote a training accuracy.

## 9. Final held-out test results

The official held-out evaluation was performed once in Phase 5 after all 48 pre-evaluation integrity checks passed. The saved model, threshold, features, labels, and split were unchanged. Phase 6 later reproduced the same predictions for descriptive error analysis; Phase 9 did not recompute or alter the test result.

### 9.1 Test set

- Videos: **118**.
- Recording groups: **35**.
- Normal: **54**.
- Shoplifting: **64**.

### 9.2 Metrics

| Metric | Value |
|---|---:|
| Accuracy | **0.7373** |
| Balanced accuracy | **0.7332** |
| Macro precision | **0.7359** |
| Macro recall | **0.7332** |
| Macro F1 | **0.7341** |
| Weighted F1 | **0.7365** |
| FPR | **0.3148** |
| FNR | **0.2188** |

### 9.3 Confusion matrix

Rows are true labels; columns are predicted labels.

| True \ Predicted | Normal | Shoplifting |
|---|---:|---:|
| Normal | 37 | 17 |
| Shoplifting | 14 | 50 |

![Test confusion matrix](test_confusion_matrix.png)

The model made **31 errors** out of 118 clips: **17 false positives** and **14 false negatives**. It correctly classified **87** clips.

### 9.4 Per-class metrics

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.7255 | 0.6852 | 0.7048 | 54 |
| Shoplifting | 0.7463 | 0.7812 | 0.7634 | 64 |

### 9.5 Validation versus test

| Metric | Validation | Test | Delta (test − validation) |
|---|---:|---:|---:|
| Accuracy | 0.7807 | 0.7373 | -0.0434 |
| Balanced accuracy | 0.7844 | 0.7332 | -0.0512 |
| Macro precision | 0.7826 | 0.7359 | -0.0467 |
| Macro recall | 0.7844 | 0.7332 | -0.0512 |
| Macro F1 | 0.7805 | 0.7341 | -0.0465 |
| Weighted F1 | 0.7811 | 0.7365 | -0.0445 |
| FPR | 0.1731 | 0.3148 | +0.1417 |
| FNR | 0.2581 | 0.2188 | -0.0393 |

### 9.6 Interpretation

**Verified result:** test accuracy is 0.0434 lower than validation accuracy, and the FPR rises from 0.1731 to 0.3148. The test FNR is slightly lower than validation FNR.

**Interpretation:** the gap may reflect sampling variation across held-out recording groups, scene or label differences, and the small validation sample. The model was not changed after seeing the test metrics. No test confidence interval was computed, so the test result should be read as a point estimate from one small held-out split.

## 10. Error analysis

Phase 6 analysed 25 validation errors and 31 test errors. Overall error rates were **21.9%** on validation and **26.3%** on test. The analysis is descriptive; it does not establish causes.

### 10.1 Errors near the decision boundary

| Split | Errors | Errors with \|score\| ≤ 0.10 | Errors with \|score\| ≤ 0.20 |
|---|---:|---:|---:|
| Validation | 25 | 12 | 17 |
| Test | 31 | 15 | 22 |

Many errors are close to the boundary, but not all. Examples of confident mistakes:

- Validation false negative `main200_Trim5`: score **-0.3636**.
- Test false positive `main272_Trim3`: score **+0.4914**.
- Test false negative `main206_Trim3`: score **-0.2961**.

Some correct predictions are also close to the boundary, so score magnitude alone is not a reliable error detector.

### 10.2 Errors cluster by recording group

| Split | Groups | Groups with errors | Mixed-label groups | Error groups that are mixed-label |
|---|---:|---:|---:|---:|
| Validation | 40 | 15 | 13 | 10 |
| Test | 35 | 16 | 12 | 11 |

The top three error groups account for **10/25 = 40.0%** of validation errors and **12/31 = 38.7%** of test errors. Examples include validation group `main220` (4 false negatives in 6 videos), `main203` (3 false positives in 9 videos), and `main111` (3 errors in 5 videos). On test, `main282` produced 5 false positives in 11 videos, `main194` produced 4 false positives in 8 videos, and `main272` produced 3 false positives in 5 videos.

This clustering means the 56 validation/test errors are not 56 independent failures. Errors within a recording group are correlated, so the effective sample size is smaller than the video count suggests.

### 10.3 Mixed-label groups

| Split | Mixed groups | Videos in mixed groups | Errors in mixed groups | Video error rate: mixed vs pure | Group error rate: mixed vs pure |
|---|---:|---:|---:|---:|---:|
| Validation | 13/40 | 44/114 | 18/25 | 40.9% vs 10.0% | 76.9% vs 18.5% |
| Test | 12/35 | 64/118 | 26/31 | 40.6% vs 9.3% | 91.7% vs 21.7% |

**Verified result:** mixed-label groups have much higher error rates in both splits.

**Interpretation:** mixed-label groups tend to contain more clips and share a scene. A shared background, similar activity, label ambiguity, or trimmed clips could all contribute. This association is not evidence that the labels are wrong, and it must not be used to relabel the test set.

### 10.4 Feature-space behaviour

- The class-centroid margin points to the true class for only **1/16** validation false negatives and **4/14** test false negatives.
- It points to the true class for **4/9** validation false positives and **5/17** test false positives.
- Nearest-neighbour similarity is typically high (0.89–0.99), so nearest neighbours are not decisive evidence on their own.

**Interpretation:** false negatives often sit on the Normal side of the average-pooled feature space. This is consistent with the classifier missing the relevant action or with ambiguous or trimmed clips, but the analysis cannot distinguish these explanations.

### 10.5 Observable video metrics

Test errors had lower median motion (0.1003 vs 0.1226), lower brightness (102.78 vs 106.47), and higher blur (1900.54 vs 1750.30) than correct predictions in the descriptive frame analysis. The effects were modest and not consistent across both splits. No single quality metric separated errors well enough to justify a simple preprocessing filter.

### 10.6 What the error analysis supports

**Supported by the artifacts:**

- Errors are concentrated in a small number of recording groups.
- Mixed-label groups have much higher error rates.
- Many, but not all, errors are near the decision boundary.
- False negatives often look more like the Normal class in the frozen feature space.

**Not supported:**

- That the model has learned a general “shoplifting action.”
- That mixed-label groups are definitely mislabelled.
- That any single cause explains the errors.
- That threshold changes would remove errors rather than trade false positives for false negatives.

## 11. Phase 7 temporal max-pooling experiment

### 11.1 Motivation

Phase 6 found that false negatives often sat on the Normal side of the feature space and that test errors had lower motion. The baseline representation uses mean and standard deviation over eight frames, which can dilute a brief action. A pre-registered validation-only experiment tested whether temporal max pooling would preserve brief high-activation evidence.

### 11.2 Design

- **Baseline:** 1024-dimensional mean + standard deviation features.
- **Experiment:** 1536-dimensional `[mean, standard deviation, temporal maximum]` features.
- **Single change:** add a 512-dimensional per-dimension maximum over the same eight frame embeddings.
- **Unchanged:** classifier, regularisation, threshold, frame sampling, backbone, weights, transforms, and split.
- **Fit:** scaler and classifier on training videos only.
- **Evaluation:** validation split only. No test predictions or metrics.

The temporal cache contained 676 rows (562 train and 114 validation) and **0 test rows**. The experiment reused the same eight frame embeddings; it did not introduce new frames or temporal offsets.

### 11.3 Validation comparison

| Metric | Baseline | Temporal max | Delta |
|---|---:|---:|---:|
| Accuracy | 0.7807 | 0.7456 | -0.0351 |
| Balanced accuracy | 0.7844 | 0.7491 | -0.0354 |
| Macro precision | 0.7826 | 0.7475 | -0.0351 |
| Macro recall | 0.7844 | 0.7491 | -0.0354 |
| Macro F1 | 0.7805 | 0.7454 | -0.0351 |
| Weighted F1 | 0.7811 | 0.7460 | -0.0350 |
| FPR | 0.1731 | 0.2115 | +0.0385 |
| FNR | 0.2581 | 0.2903 | +0.0323 |

| Class | Model | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| Normal | Baseline | 0.7288 | 0.8269 | 0.7748 | 52 |
| Normal | Temporal max | 0.6949 | 0.7885 | 0.7387 | 52 |
| Shoplifting | Baseline | 0.8364 | 0.7419 | 0.7863 | 62 |
| Shoplifting | Temporal max | 0.8000 | 0.7097 | 0.7521 | 62 |

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Baseline | 43 | 9 | 16 | 46 |
| Temporal max | 41 | 11 | 18 | 44 |

![Validation confusion matrices](phase7_confusion_matrices.png)

### 11.4 Error changes and uncertainty

- False positives fixed: **0**; introduced: **2**.
- False negatives fixed: **0**; introduced: **2**.
- Correct-to-error changes: **4**.
- Error-to-correct changes: **0**.
- Net correct-video change: **-4**.

A paired group-clustered bootstrap resampled whole recording groups 2000 times. The accuracy difference had mean **-0.0349** and a 95% interval of **[-0.0775, 0.0000]**; the macro-F1 difference had mean **-0.0357** and interval **[-0.0806, 0.0000]**. No resampled group split showed an improvement. The intervals are descriptive and do not convert validation evidence into test evidence.

### 11.5 Decision

**Status: not supported. The experiment was not adopted.** Temporal max pooling lowered accuracy, balanced accuracy, and macro F1, and it introduced both false positives and false negatives without fixing any baseline error. The frozen baseline remains the reference model. This is a useful negative result: simply adding a more “temporal-looking” pooling operation did not make the representation meaningfully temporal, and it amplified scene-specific activations.

## 12. Discussion and limitations

### 12.1 Main findings

1. **A simple linear baseline is reproducible and non-trivial.** The frozen model achieved test accuracy 0.7373 and macro F1 0.7341. It is far from a deployable detector, but it is a clear baseline.
2. **Validation performance did not fully transfer to test.** Accuracy fell by 0.0434 and macro F1 by 0.0465. The test FPR was high: 17 of 54 Normal clips were flagged.
3. **Group effects are strong.** Errors cluster in a small number of recording groups, and mixed-label groups have much higher error rates. This suggests that scene and recording identity matter, but the evidence is descriptive.
4. **The representation is static.** Mean-plus-standard-deviation pooling discards frame order and can dilute brief events. The false negatives on the Normal side of feature space are consistent with this, but not proof.
5. **The temporal max experiment failed.** Adding max pooling increased feature dimension and changed errors in the wrong direction. It was not adopted.

### 12.2 Limitations

- **Small dataset:** 794 videos, 118 test videos, 35 test groups.
- **Single dataset and camera setup:** no external validation.
- **Coarse labels:** source-folder video-level labels; no timestamps or event boundaries.
- **Potential label noise:** especially in mixed-label groups.
- **Static features:** eight frames, mean + standard deviation, no explicit motion or order.
- **Frozen backbone:** ImageNet features were not fine-tuned for this task.
- **Linear classifier:** limited capacity; no non-linear or sequence model was trained.
- **No calibration:** decision scores are margins, not probabilities.
- **One split:** no repeated group-aware cross-validation estimate on training data.
- **No test confidence interval:** the test result is a point estimate from one held-out split.
- **No demographic or fairness analysis:** metadata is not available.
- **No deployment study:** no latency, throughput, drift, or human-factors evaluation.
- **No comparison to modern video models:** C3D, I3D, TSN, and transformer models were not trained here.

### 12.3 What can and cannot be claimed

**Can be claimed:**

- The pipeline and split are documented and reproducible.
- The selected model has the reported validation and test metrics under the stated protocol.
- Temporal max pooling did not improve validation performance in this experiment.
- Errors are associated with recording groups and mixed-label groups.

**Cannot be claimed:**

- That the system detects theft in general.
- That a positive prediction proves criminal intent.
- That the score is a calibrated probability.
- That the model is fair across demographic groups.
- That the result will generalise to another store or camera.
- That temporal max pooling is generally ineffective; only this specific implementation was tested.

## 13. Ethical considerations

CCTV-based inference about people is high-risk even when the technical task is narrow. The following safeguards apply to this project:

- **No accusation:** the output is an experimental dataset label, not evidence of theft or intent.
- **Human review:** any plausible real-world use would require trained human review and due process.
- **Privacy:** videos can contain identifiable people. The local demo processes files locally and does not upload them to an external service.
- **Data minimisation:** the model does not use faces, identities, or tracking histories, but the raw video may still contain them.
- **Label ethics:** source-folder labels are not verified ground truth; treating them as legal facts would be unjustified.
- **False-positive harm:** flagging a Normal clip as Shoplifting can lead to suspicion, stopping, or reputational harm. The test FPR of 0.3148 is too high for automated action.
- **False-negative harm:** missed events can create a false sense of security and may shift risk to staff.
- **Bias:** no demographic metadata is available, so fairness cannot be measured. A model trained on one dataset may perform differently across stores, lighting, clothing, bodies, and behaviours.
- **Power asymmetry:** surveillance subjects usually do not consent to algorithmic analysis. Deployment would require legal and ethical review.
- **Security:** saved model and feature artifacts should be access-controlled; the demonstration should remain local.
- **Attribution:** the dataset is CC BY 4.0 and should be cited; the associated paper and Zenodo record should be acknowledged.
- **No deployment:** this project is a research baseline. It is not a real-time alerting system and should not be integrated into store operations.

No ethics approval or data-protection review is documented in the repository. The student should confirm institutional requirements before presenting the work as anything more than a research exercise.

## 14. Conclusion and future work

The project produced a reproducible, group-aware baseline for Normal versus Shoplifting clip classification. The frozen LinearSVC achieved test accuracy 0.7373, balanced accuracy 0.7332, and macro F1 0.7341. The error analysis showed strong recording-group clustering and much higher error rates in mixed-label groups. A pre-registered temporal max-pooling experiment failed on validation and was not adopted. These results support a careful conclusion: the baseline is useful for research and teaching, but it is not a deployable theft detector and its scores are not probabilities.

Future work should be validation-only until a new model is selected and documented:

1. **Group-aware cross-validation inside training** to estimate stability across recording groups.
2. **Temporal aggregation and sequence models** over frame embeddings, including learned attention or recurrent aggregation.
3. **True video models** such as C3D, I3D, or TSN, subject to compute constraints.
4. **Frame-level or temporal labels** to evaluate localisation rather than clip-level classification.
5. **Calibration** of scores and explicit cost-sensitive threshold selection on validation data.
6. **External validation** on another store, camera, and time period.
7. **Label audit** of high-error mixed-label groups, confined to training data unless a new protocol is approved.
8. **Fairness and privacy review**, including demographic and environmental subgroup analysis where lawful and ethical.
9. **Human-factors study** of how staff interpret alerts and how false positives affect people.
10. **Deployment safeguards**: logging, audit trails, appeal processes, human override, and no automated accusations.

## 15. References and appendices

### References

Carreira, J., & Zisserman, A. (2017). Quo vadis, action recognition? A new model and the Kinetics dataset. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*. https://doi.org/10.1109/CVPR.2017.502

Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. In *2009 IEEE Conference on Computer Vision and Pattern Recognition*. https://doi.org/10.1109/CVPR.2009.5206848

Hasan, M., Choi, J., Neumann, J., Roy-Chowdhury, A. K., & Davis, L. S. (2016). Learning temporal regularity in video sequences. In *2016 IEEE Conference on Computer Vision and Pattern Recognition*. https://doi.org/10.1109/CVPR.2016.86

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *2016 IEEE Conference on Computer Vision and Pattern Recognition*. https://doi.org/10.1109/CVPR.2016.90

Muneer, I., & Saddique, M. (2023). *Development of Dataset for Detection of Various Events* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.10149996

Muneer, I., Saddique, M., Habib, Z., & Mohamed, H. G. (2023). Shoplifting detection using hybrid neural network CNN-BiLSMT and development of benchmark dataset. *Applied Sciences, 13*(14), 8341. https://doi.org/10.3390/app13148341

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Kopf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., Bai, J., & Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. In *Advances in Neural Information Processing Systems 32*. https://proceedings.neurips.cc/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html

Simonyan, K., & Zisserman, A. (2014). Two-stream convolutional networks for action recognition in videos. In *Advances in Neural Information Processing Systems 27*. https://proceedings.neurips.cc/paper_files/paper/2014/hash/ca007296a63f7d1721a2399d56363022-Abstract.html

Sultani, W., Chen, C., & Shah, M. (2018). Real-world anomaly detection in surveillance videos. In *2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition*. https://doi.org/10.1109/CVPR.2018.00678

Tran, D., Bourdev, L., Fergus, R., Torresani, L., & Paluri, M. (2015). Learning spatiotemporal features with 3D convolutional networks. In *2015 IEEE International Conference on Computer Vision*. https://doi.org/10.1109/ICCV.2015.510

Wang, L., Xiong, Y., Wang, Z., Qiao, Y., Lin, D., Tang, X., & Van Gool, L. (2016). Temporal segment networks: Towards good practices for deep action recognition. In *Computer Vision – ECCV 2016*. Springer. https://doi.org/10.1007/978-3-319-46484-8_2

### Appendix A: Metric provenance and artifact integrity

| Quantity | Reported value | Source artifact |
|---|---:|---|
| Dataset count | 794 (363 Normal, 431 Shoplifting) | `reports/dataset_inventory.md` |
| Split | 562 / 114 / 118 | `reports/split_report.md` |
| Validation accuracy | 0.7807 | `reports/validation_report.md` |
| Validation macro F1 | 0.7805 | `reports/validation_report.md` |
| Test accuracy | 0.7373 | `reports/test_evaluation_report.md` |
| Test macro F1 | 0.7341 | `reports/test_evaluation_report.md` |
| Phase 7 temporal max macro F1 | 0.7454 | `reports/phase7_experiment_report.md` |
| Phase 8 readiness | 61/61 checks passed | `reports/phase8_readiness_report.md` |
| Phase 8 test suite | 51 passed, 1 warning | `reports/phase8_pytest.txt` |

Artifact hashes:

- Features: `eae1f2cfa99b5a8276f25ff286af13a53e6269fc275095819c57ca2b7dab5753`
- Labels: `e61d4f036d0ecec9c8d421030d40a0b399a0d11ad9ff6ed9b14d2565e17449b4`
- Splits: `6e60d5400e0eed99a206acee90036fbc2a54790c79294986e7ffc92286cc7fbd`
- Feature configuration: `f87b4d5d2873e9c5d6a3b27eb01b9cf845eea23301476791621b7b7faa4438c6`
- Model: `cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8`

### Appendix B: Reproduction commands

From the project root:

```powershell
python -m pip install -r requirements.txt
python -m pytest tests/ -q
python src/phase8_readiness.py
python src/demo.py --video path\to\video.mp4
streamlit run src/demo_app.py
```

The Phase 5 test evaluation is frozen. Do not run `src/evaluate.py` again unless the protocol is intentionally being restarted and re-approved; doing so would create a new test evaluation and would violate the locked-test policy of this project.

### Appendix C: University requirements to confirm

No module handbook, assignment brief, marking rubric, report template, or presentation specification was found in the project files. The following must be confirmed by the student before submission:

- Module code, module title, programme, student name/ID, and supervisor.
- Required word count or page limit.
- Required report structure and template.
- Required citation style and reference format.
- Required font, spacing, margin, and file format.
- Presentation slide limit, duration, and whether speaker notes are assessed.
- Viva format, duration, and assessment criteria.
- Declaration, academic-integrity, and ethics forms.
- Submission deadline, file naming convention, and submission portal.
- Whether figures from the dataset or contact sheets may be shown in the presentation.

This report uses APA 7th author–date citations provisionally. If the module requires IEEE, Harvard, or another style, the references should be reformatted before submission.
