# Phase 9 presentation outline

**Working title:** CCTV-Based Shoplifting Pattern Recognition: A Reproducible Linear Baseline

**Suggested duration:** 15–18 minutes plus questions. No slide limit or viva duration was found in the project files, so confirm the module requirement before finalising.

**Design rule:** use aggregate tables, confusion matrices, and summary charts. Do not display identifiable people from the dataset. If a contact sheet is shown, crop or blur faces and state that it is a local review aid, not evidence of intent.

## Slide 1 — Title slide

**Key points**
- Project title.
- Student name, module, supervisor, date.
- One-line description: “A frozen ResNet-18 + LinearSVC baseline with group-aware evaluation.”
- Small footer: “Research baseline only — not a deployed theft detector.”

**Suggested figure/table**
- No figure; clean title layout.

**Speaker notes**
“This project asks how well a simple, reproducible video classifier can separate Normal and Shoplifting clips when recording-level leakage is controlled. I will focus on the pipeline, the held-out result, the error analysis, and a failed temporal experiment.”

## Slide 2 — Problem and research question

**Key points**
- CCTV produces more video than staff can review continuously.
- Shoplifting is a high-risk classification problem: false alarms affect real people.
- Task here: binary clip classification, Normal vs Shoplifting.
- Main question: how well does a simple baseline perform under a leakage-aware protocol?
- Secondary question: does temporal max pooling improve validation performance?

**Suggested figure/table**
- Simple two-box diagram: “Normal clip” vs “Shoplifting clip” → model → label + margin.
- Optional icon-free retail/CCTV schematic, not a dataset frame.

**Speaker notes**
“The task is deliberately narrow. The model sees one short clip and predicts a dataset label. It does not identify a person, localise an event, or prove intent. The research question is about a trustworthy baseline, not about claiming a deployable system.”

## Slide 3 — Aim, objectives, and scope

**Key points**
- Aim: build and evaluate a reproducible, group-aware baseline.
- Objectives: verify data, prevent leakage, extract features, select on validation, evaluate once on test, analyse errors, test one temporal change, document ethics.
- In scope: 794 clips, two classes, static features, linear classifier.
- Out of scope: real-time alerts, person tracking, legal proof, deployment.

**Suggested figure/table**
- Two-column “In scope / Out of scope” table.

**Speaker notes**
“The scope slide is important because it prevents overclaiming. We are testing a clip-level research baseline. Anything involving live alerts, identity, or accusations is outside the project.”

## Slide 4 — Dataset: source and actual inventory

**Key points**
- Zenodo “Development of Dataset for Detection of Various Events,” DOI `10.5281/zenodo.10149996`.
- Local data: **794 videos** — **363 Normal**, **431 Shoplifting**.
- Published Zenodo counts: 790 (360 / 460); local inventory differs by +3 / -29 / +4.
- All 794 videos readable; 640 × 352; 2.53–21.05 s; mean 3.85 s.
- Six non-video PNG files excluded.
- Labels are source-folder video-level labels.

**Suggested figure/table**
- Dataset count table from `reports/dataset_inventory.md`.
- Optional bar chart: 363 vs 431.

**Speaker notes**
“The actual local files are the authority, not the published counts. Every video opened successfully, but the labels are folder labels, not verified frame-level annotations. There are no timestamps or bounding boxes.”

## Slide 5 — Dataset limitations and recording groups

**Key points**
- **268 recording groups**, derived from `main<ID>`.
- **91 groups contain both labels**, covering **384 videos**.
- Clips from one recording can appear in both folders.
- A plain random split would leak scene and recording identity.
- Labels may be noisy, especially in mixed-label groups.
- No demographic metadata, so fairness cannot be measured.

**Suggested figure/table**
- Diagram: one recording group `main220` containing multiple clips across labels.
- Small table: 268 groups, 91 mixed groups, 384 videos in mixed groups.

**Speaker notes**
“This is the key dataset risk. If clips from the same recording land in both training and test, the model can memorise the scene. That is why the split is group-aware. Mixed-label groups also have much higher error rates later, but that is an association, not proof of mislabelling.”

## Slide 6 — Related work in one slide

**Key points**
- Two-stream networks: appearance + optical flow (Simonyan & Zisserman, 2014).
- C3D and I3D: 3D spatiotemporal features (Tran et al., 2015; Carreira & Zisserman, 2017).
- TSN: sparse temporal sampling and aggregation (Wang et al., 2016).
- ResNet and ImageNet transfer: strong still-image features (He et al., 2016; Deng et al., 2009).
- Surveillance anomaly detection: temporal regularity and weak labels (Hasan et al., 2016; Sultani et al., 2018).
- Shoplifting benchmark: CNN-BiLSTM reported 81% on a different 900-clip dataset (Muneer et al., 2023).

**Suggested figure/table**
- Timeline or four-quadrant map: “appearance / motion / anomaly / shoplifting.”

**Speaker notes**
“The literature shows that real video models explicitly model motion or sequence order. This project uses a frozen ImageNet feature extractor and a linear classifier, so it is a baseline rather than a state-of-the-art video model. The shoplifting paper reports 81%, but its dataset and protocol differ, so I do not compare the numbers directly.”

## Slide 7 — System architecture

**Key points**
- Read-only inventory and label verification.
- Group-aware split.
- Eight evenly spaced frames per video.
- Frozen ResNet-18 → 512-d per frame.
- Mean + standard deviation → 1024-d per video.
- StandardScaler → LinearSVC → label + raw margin.
- Validation selection, one frozen test evaluation, error analysis, readiness checks.

**Suggested figure/table**
- Architecture flow diagram from `reports/phase9_final_report.md` section 6.

**Speaker notes**
“The design is intentionally simple and inspectable. The only learned components are the scaler and the linear classifier; the backbone is frozen. That makes the baseline reproducible and keeps the training data requirement small.”

## Slide 8 — Data splitting and leakage prevention

**Key points**
- `StratifiedGroupKFold`, seven folds, exhaustive validation/test fold-pair search.
- Selected validation fold 0 and test fold 3.
- Split: **562 / 114 / 118** videos; **193 / 40 / 35** groups.
- Class counts: train 257 / 305; validation 52 / 62; test 54 / 64.
- Path overlap **0**; group overlap **0**; every video assigned once.
- Test locked; scaler fitted on 562 training rows only.
- Test rows used for training or selection: **0**.

**Suggested figure/table**
- Split table from `reports/split_report.md`.
- Simple three-block diagram: Train → Validation → Locked Test.

**Speaker notes**
“Exact 70/15/15 is impossible when whole recordings must stay together. This is the closest achievable split. The important point is zero group overlap and zero test rows used for selection.”

## Slide 9 — Preprocessing and ResNet-18 feature extraction

**Key points**
- Decode with OpenCV; convert BGR to RGB.
- Eight evenly spaced frames over the decoded frame count.
- Resize 256, centre crop 224, ImageNet mean/std.
- Frozen ResNet-18 `IMAGENET1K_V1`; final FC replaced with Identity.
- 512-d per frame; mean + standard deviation → **1024-d**.
- 794 videos cached; **0 failures**; cold extraction **446.1 s** on CPU.
- Mean/std pooling discards frame order.

**Suggested figure/table**
- Feature pipeline diagram: 8 frames → ResNet-18 → mean/std → 1024-d vector.
- Optional table of transforms.

**Speaker notes**
“This is not a temporal model. Each frame becomes a 512-dimensional appearance vector, and the eight vectors are averaged and summarised by standard deviation. The order is lost. That is a deliberate, documented limitation, and it motivates the Phase 7 experiment.”

## Slide 10 — LinearSVC model and why it was chosen

**Key points**
- Pipeline: `StandardScaler` + `LinearSVC(C=0.0001)`.
- Unweighted classes; `max_iter=50000`; default zero threshold.
- Score: `decision_function` margin, not a calibrated probability.
- Positive score favours Shoplifting; negative favours Normal.
- Why linear: small dataset, high-dimensional features, fast, interpretable baseline.
- Frozen model SHA256: `cb7439e8…50daeb8`.
- No fine-tuning, no calibration, no threshold tuning.

**Suggested figure/table**
- Pipeline diagram and a score-number line from negative to positive.
- Model metadata table.

**Speaker notes**
“LinearSVC is a sensible baseline for 562 training videos in 1024 dimensions. It is not automatically the best model. The important presentation point is that the output is a signed margin. I must not call it a probability or a confidence score.”

## Slide 11 — Model selection: validation only

**Key points**
- 16 candidates: 9 Logistic Regression variants, 7 LinearSVC variants.
- Primary metric: validation macro F1.
- Tie-breakers: lower FPR, higher balanced accuracy, earlier candidate order.
- Selected `linsvc_c0.0001`.
- Validation: accuracy **0.7807**, balanced accuracy **0.7844**, macro F1 **0.7805**.
- Validation confusion matrix: **43 TN, 9 FP, 16 FN, 46 TP**.
- No test metric was computed during selection.

**Suggested figure/table**
- Validation candidate table or top-three comparison.
- `reports/validation_confusion_matrices.png` cropped to the selected model.

**Speaker notes**
“Macro F1 was chosen because both classes matter, and FPR was the first tie-breaker because false alarms are costly. The balanced Logistic Regression alternative had slightly lower FNR but more false positives. Crucially, the test set was not touched during this choice.”

## Slide 12 — Evaluation methodology and metric definitions

**Key points**
- Confusion matrix: rows = true, columns = predicted.
- Accuracy: overall correct rate.
- Precision: of clips flagged Shoplifting, how many were Shoplifting.
- Recall: of Shoplifting clips, how many were found.
- F1: harmonic mean of precision and recall.
- Macro F1: equal weight to Normal and Shoplifting.
- FPR: Normal clips flagged as Shoplifting.
- FNR: Shoplifting clips missed as Normal.

**Suggested figure/table**
- Labelled 2 × 2 confusion matrix with TP, TN, FP, FN.
- Formula box for precision, recall, F1.

**Speaker notes**
“I will use these definitions consistently. For the shoplifting class, recall is the fraction of Shoplifting clips we find, while FPR is the fraction of Normal clips we wrongly flag. Those two error types have different human costs.”

## Slide 13 — Validation results

**Key points**
- 114 validation videos from 40 groups.
- Accuracy **0.7807**; balanced accuracy **0.7844**; macro F1 **0.7805**.
- FPR **0.1731**; FNR **0.2581**.
- Normal: precision 0.7288, recall 0.8269, F1 0.7748.
- Shoplifting: precision 0.8364, recall 0.7419, F1 0.7863.
- 25 validation errors: 9 FP, 16 FN.
- This is the model-selection result, not the final test result.

**Suggested figure/table**
- `reports/validation_confusion_matrices.png` with selected model highlighted.
- Per-class table.

**Speaker notes**
“On validation, the model finds about 74% of Shoplifting clips and correctly clears about 83% of Normal clips. That looks moderate. The next question is whether it survives a different set of recording groups.”

## Slide 14 — Final held-out test results

**Key points**
- Official evaluation performed once in Phase 5 after 48/48 integrity checks.
- 118 test videos from 35 groups: 54 Normal, 64 Shoplifting.
- Accuracy **0.7373**; balanced accuracy **0.7332**; macro F1 **0.7341**.
- Macro precision **0.7359**; weighted F1 **0.7365**.
- FPR **0.3148**; FNR **0.2188**.
- versus validation: accuracy **-0.0434**, macro F1 **-0.0465**, FPR **+0.1417**.
- No model or threshold change after test.

**Suggested figure/table**
- Validation vs test metric table.
- Simple bar chart for accuracy and macro F1.

**Speaker notes**
“The test result is lower than validation, especially on false positives. About 31% of Normal test clips were flagged. That is too high for automated action. The model was not changed after seeing this result.”

## Slide 15 — Test confusion matrix and per-class view

**Key points**
- Confusion matrix: **37 TN, 17 FP, 14 FN, 50 TP**.
- 87/118 correct; 31 errors.
- Normal: precision 0.7255, recall 0.6852, F1 0.7048.
- Shoplifting: precision 0.7463, recall 0.7812, F1 0.7634.
- The model is better at finding Shoplifting than at clearing Normal.
- High FPR is the main operational concern.

**Suggested figure/table**
- `reports/test_confusion_matrix.png` — make the axes and counts large.
- Per-class table.

**Speaker notes**
“The matrix shows the trade-off clearly. Shoplifting recall is 78%, but Normal recall is only 69%. In a store, that means many normal clips would be flagged. This is exactly why the project does not claim deployment readiness.”

## Slide 16 — Error analysis: where and why the model fails

**Key points**
- 31 test errors; 25 validation errors.
- Many errors near the boundary: 17/25 validation and 22/31 test have |score| ≤ 0.20.
- Some errors are confident: e.g. test false positive `main272_Trim3` at +0.4914.
- Errors cluster by recording group: top three groups = 40.0% of validation errors, 38.7% of test errors.
- Mixed-label groups: validation video error 40.9% vs 10.0%; test 40.6% vs 9.3%.
- False negatives often sit on the Normal side of feature space.
- Test errors had lower motion, but the effect is modest and not causal.

**Suggested figure/table**
- `reports/error_review/overview_test.jpg` (only if faces are obscured).
- Group error table from `reports/phase6_error_analysis.md`.

**Speaker notes**
“The strongest pattern is group clustering. Errors are not spread evenly across videos. Mixed-label groups are much worse. That could mean scene similarity, ambiguous labels, or trimmed clips. I can describe the association, but I cannot prove the cause from this analysis.”

## Slide 17 — Phase 7: the failed temporal max-pooling experiment

**Key points**
- Motivation: mean pooling can dilute brief actions.
- Single change: add 512-d temporal maximum → 1536-d features.
- Same classifier, C, threshold, frames, backbone, and split.
- Validation macro F1: **0.7454** vs baseline **0.7805**.
- Accuracy: **0.7456** vs **0.7807**.
- FPR: **0.2115** vs **0.1731**; FNR: **0.2903** vs **0.2581**.
- 0 errors fixed; 2 FP and 2 FN introduced; net **-4** correct.
- Status: **not supported**, not adopted.

**Suggested figure/table**
- `reports/phase7_confusion_matrices.png`.
- Small table: baseline vs temporal max.

**Speaker notes**
“This is a useful negative result. Adding a max-pooling statistic made the feature look more temporal, but it did not model order, and it made both error types worse. It may have amplified scene-specific activations. The baseline remains the reference model.”

## Slide 18 — Discussion and limitations

**Key points**
- Reproducible baseline with a frozen test result.
- Test performance is moderate, with a large validation-to-test gap.
- Group effects and static features are plausible explanations.
- Small test set: 118 videos from 35 groups.
- Single dataset and camera setup; no external validation.
- Coarse video-level labels; no event boundaries.
- No calibration; no fairness metadata; no deployment study.
- Negative temporal experiment does not prove temporal modelling is useless.

**Suggested figure/table**
- Two-column “What we can claim / What we cannot claim” table.

**Speaker notes**
“The honest conclusion is that this is a useful research baseline, not a detector. The main limitations are sample size, label quality, static features, and the lack of external validation. The failed temporal experiment is specific to this implementation.”

## Slide 19 — Ethics and responsible use

**Key points**
- CCTV inference about people is high-risk.
- A positive prediction is **not proof of theft or intent**.
- False positives can lead to suspicion, stopping, or reputational harm.
- The test FPR of **0.3148** is too high for automated action.
- No face recognition, identity, or tracking is used, but raw video may contain identifiable people.
- No demographic metadata, so fairness cannot be measured.
- Local processing only; no external upload in the demo.
- Human review, due process, and legal/ethical approval are required before any real use.
- This project is not deployed.

**Suggested figure/table**
- “Do / Do not” table for responsible use.
- No identifiable dataset images.

**Speaker notes**
“Ethics is not an afterthought here. A model that flags 31% of normal test clips would create real harm if used to accuse people. The correct use of this work is research, teaching, and a foundation for better-controlled experiments, not surveillance or automated accusations.”

## Slide 20 — Conclusion and future work

**Key points**
- Built a reproducible, group-aware baseline.
- Test accuracy **0.7373**, macro F1 **0.7341**.
- Errors cluster by recording group; mixed-label groups are much worse.
- Temporal max pooling failed on validation and was not adopted.
- Future work: group-aware cross-validation, sequence models, calibration, external validation, label audit, fairness review, human-factors study.
- Any new model must be selected on validation before a new locked test evaluation.
- Final message: useful baseline, not a deployable theft detector.

**Suggested figure/table**
- Three-box summary: “What we did / What we found / What comes next.”

**Speaker notes**
“The project delivers a transparent baseline and a documented negative result. The next step is not to tune on test; it is to improve validation methodology, add genuinely temporal models, and validate on new data. Thank you.”

## Slide 21 — Questions and backup slides

**Key points**
- Invite questions.
- Backup slides: metric definitions, full validation candidate table, Phase 7 bootstrap table, artifact hashes, reproducibility commands.
- Keep the ethics warning visible on the backup title slide.

**Suggested figure/table**
- Backup slide 1: confusion-matrix definitions.
- Backup slide 2: validation candidate table.
- Backup slide 3: Phase 7 bootstrap intervals.
- Backup slide 4: artifact hashes and commands.

**Speaker notes**
“I will use the backup slides only if asked for detail. The main result is the frozen test table and the failed temporal experiment. I will avoid claiming that the score is a probability or that the model proves theft.”

## Presentation preparation checklist

- Confirm the required slide count, time limit, and whether speaker notes are assessed.
- Confirm whether dataset frames may be shown; if not, use only tables and charts.
- Rehearse the 15–18 minute version; keep the main story to five points: problem, pipeline, split, test result, failure/limits.
- Prepare one sentence for each likely challenge: “Why not a deep model?”, “Why is test lower?”, “Why not tune the threshold?”, “What does the score mean?”, “Is this ethical?”
- Keep the frozen test numbers consistent with `reports/test_evaluation_report.md`.
- Do not describe the decision-function score as a calibrated probability.
- End with the limitations and ethical warning, not with an overclaim.
