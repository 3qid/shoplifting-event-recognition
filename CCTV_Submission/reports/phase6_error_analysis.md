# Phase 6 - Error Analysis: Validation and Held-Out Test

**Project:** CCTV-Based Shoplifting Detection Using Video Classification and Pattern Recognition  
**Model:** `linsvc_c0.0001` - `StandardScaler` + `LinearSVC(C=0.0001)`  
**Model version:** `baseline-linsvc_c0p0001-20261102T062122Z`  
**Scope:** descriptive error analysis only. No model was retrained, retuned, or replaced.

## 1. Guardrails and integrity

Phase 6 did not change the model, decision threshold, feature cache, labels, or split. The held-out test set was not used to choose a model, feature, or threshold.

- `verify_integrity()` passed **48/48 checks**.
- Recomputed validation/test predictions and decision scores match the saved model.
- Recomputed metrics match the saved Phase 4 validation metrics and Phase 5 test metrics.
- Model hash, feature hash, label hash, and split hash all match their saved values.
- Phase 5 reports were not overwritten.

## 2. Data analysed

| Split | Videos | Normal | Shoplifting | Macro F1 | Errors | False positives | False negatives | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 114 | 52 | 62 | 0.7805 | 25 | 9 | 16 | 0.1731 | 0.2581 |
| Test | 118 | 54 | 64 | 0.7341 | 31 | 17 | 14 | 0.3148 | 0.2188 |

Overall error rates are **21.9%** on validation and **26.3%** on test. The validation-to-test macro-F1 gap is **-0.0465**.

All 232 validation/test videos were processed for the supplementary frame metrics; all have decoded frames and finite metric values.

## 3. Method

The analysis:

1. Verified the saved Phase 4/5 artifacts before using them.
2. Built validation/test error tables with video path, source group, labels, decision score, duration, feature-space similarity, and observable frame metrics.
3. Compared errors with correct predictions by score proximity, recording group, feature-space position, and video appearance.
4. Generated a fully local contact-sheet and video gallery for human review.

The decision score is the LinearSVC `decision_function` output, not a calibrated probability. The sign determines the predicted class; `|score|` measures distance from the decision boundary.

Frame metrics were computed from **8 evenly spaced frames** per video: brightness, contrast, Laplacian blur, edge density, colorfulness, frame-difference motion, and duration.

## 4. Error counts and score proximity

| Split | Outcome | n | Median \|score\| | <= 0.10 | <= 0.20 | Min \|score\| | Max \|score\| |
|---|---|---:|---:|---:|---:|---:|---:|
| Validation | Correct | 89 | 0.2895 | 14 | 32 | 0.0044 | 1.0223 |
| Validation | False positive | 9 | 0.0791 | 5 | 8 | 0.0266 | 0.3307 |
| Validation | False negative | 16 | 0.1544 | 7 | 9 | 0.0005 | 0.3636 |
| Test | Correct | 87 | 0.3306 | 19 | 31 | 0.0036 | 1.2201 |
| Test | False positive | 17 | 0.1313 | 8 | 11 | 0.0003 | 0.4914 |
| Test | False negative | 14 | 0.1233 | 7 | 11 | 0.0126 | 0.2961 |

**Observations**

- **17/25 validation errors** and **22/31 test errors** have `|score| <= 0.20`; **12/25** and **15/31** are at or below **0.10**.
- Errors are therefore concentrated near the boundary, but the model also makes confident mistakes:
  - validation false negative: `main200_Trim5` at **-0.3636**;
  - test false positive: `main272_Trim3` at **+0.4914**;
  - test false negative: `main206_Trim3` at **-0.2961**.
- Some correct predictions are also very close to the boundary, so confidence alone is not a clean error detector.

## 5. Errors cluster by recording group

| Split | Groups | Groups with errors | Mixed-label groups | Error groups that are mixed-label |
|---|---:|---:|---:|---:|
| Validation | 40 | 15 | 13 | 10 |
| Test | 35 | 16 | 12 | 11 |

The **top three error groups** account for:

- Validation: **10/25 errors = 40.0%**
- Test: **12/31 errors = 38.7%**

### Highest-error groups

| Split | Group | Videos | Errors | FP | FN | Error rate |
|---|---|---:|---:|---:|---:|---:|
| Validation | `main220` | 6 | 4 | 0 | 4 | 0.667 |
| Validation | `main203` | 9 | 3 | 3 | 0 | 0.333 |
| Validation | `main111` | 5 | 3 | 1 | 2 | 0.600 |
| Validation | `main200` | 5 | 2 | 0 | 2 | 0.400 |
| Validation | `main211` | 8 | 2 | 2 | 0 | 0.250 |
| Validation | `main99` | 2 | 2 | 0 | 2 | 1.000 |
| Test | `main282` | 11 | 5 | 5 | 0 | 0.455 |
| Test | `main194` | 8 | 4 | 4 | 0 | 0.500 |
| Test | `main272` | 5 | 3 | 3 | 0 | 0.600 |
| Test | `main206` | 8 | 3 | 1 | 2 | 0.375 |
| Test | `main284` | 8 | 3 | 2 | 1 | 0.375 |
| Test | `main107` | 6 | 2 | 0 | 2 | 0.333 |
| Test | `main112` | 4 | 2 | 0 | 2 | 0.500 |

**Concentration by error type**

- Validation false positives: `main203` (3) and `main211` (2) supply **5/9 = 55.6%**.
- Validation false negatives: `main220` (4), `main111` (2), `main200` (2), and `main99` (2) supply **10/16 = 62.5%**.
- Test false positives: `main282` (5), `main194` (4), and `main272` (3) supply **12/17 = 70.6%**.
- Test false negatives: `main206` (2), `main107` (2), and `main112` (2) supply **6/14 = 42.9%**.

This clustering means the 56 errors are **not 56 independent failures**. Errors within a recording group are correlated, so the effective sample size is smaller and uncertainty is wider than a simple per-video count suggests.

## 6. Mixed-label groups have much higher error rates

A group is mixed-label when it contains both Normal and Shoplifting clips from the same `main<ID>` recording group.

| Split | Mixed groups | Videos in mixed groups | Errors in mixed groups | Video error rate: mixed vs pure | Group error rate: mixed vs pure |
|---|---:|---:|---:|---:|---:|
| Validation | 13/40 | 44/114 | 18/25 | 40.9% vs 10.0% | 76.9% vs 18.5% |
| Test | 12/35 | 64/118 | 26/31 | 40.6% vs 9.3% | 91.7% vs 21.7% |

This is a strong descriptive association. It does **not** establish the cause. Mixed-label groups tend to contain more videos, and a shared scene can make both classes look similar. The association is consistent with scene/background effects, label ambiguity, or both. It should not be used to relabel the test set.

## 7. Feature-space behaviour

| Split | Error type | n | Nearest train label = true | Centroid margin points to true class |
|---|---|---:|---:|---:|
| Validation | False positive | 9 | 3 | 4 |
| Validation | False negative | 16 | 8 | 1 |
| Test | False positive | 17 | 8 | 5 |
| Test | False negative | 14 | 7 | 4 |

**Observations**

- The class-centroid margin points to the **true** class for only **1/16** validation false negatives and **4/14** test false negatives.
- The same margin points to the true class for **4/9** validation false positives and **5/17** test false positives.
- Nearest-neighbour similarity is high, typically **0.89-0.99**, so the feature space is dense and the nearest neighbour is not decisive evidence by itself.
- Overall, false negatives in particular often sit on the Normal side of the average-pooled ResNet-18 feature space. This is consistent with the classifier not capturing the relevant action or with ambiguous/trimmed clips.

## 8. Observable video metrics

Median values for errors versus correct predictions:

| Metric | Validation correct | Validation errors | Test correct | Test errors | Test AUC (error higher) |
|---|---:|---:|---:|---:|---:|
| Brightness | 113.68 | 112.97 | 106.47 | 102.78 | 0.409 |
| Contrast | 56.13 | 56.76 | 56.52 | 57.84 | 0.605 |
| Blur (Laplacian variance) | 1647.79 | 1784.37 | 1750.30 | 1900.54 | 0.617 |
| Edge density | 0.1596 | 0.1691 | 0.1662 | 0.1646 | 0.547 |
| Colorfulness | 45.34 | 39.61 | 41.32 | 39.36 | 0.400 |
| Frame-difference motion | 0.1094 | 0.0941 | 0.1226 | 0.1003 | 0.307 |
| Duration | 3.87 s | 3.93 s | 3.87 s | 3.87 s | 0.517 |

**Observations**

- Test errors tend to have **lower motion**, **lower brightness**, and **higher blur/contrast**, but the effects are modest and not consistent across both splits.
- Validation differences are weak, and duration is essentially unchanged.
- No single observable quality metric separates errors well enough to justify a simple preprocessing filter or threshold.
- Lower motion is plausible for missed Shoplifting clips, but it is a hypothesis, not a proven cause. Sampled frames can also miss brief actions.

## 9. Local review artifacts

A fully local review gallery was generated:

- `reports/error_review/index.html`
- `reports/error_review/validation/` - 25 contact sheets
- `reports/error_review/test/` - 31 contact sheets
- `reports/error_review/overview_validation.jpg`
- `reports/error_review/overview_test.jpg`
- `reports/error_review/review_manifest.csv`
- `reports/error_review/README.md`

Each contact sheet shows eight sampled frames, the true/predicted labels, decision score, and source group. The HTML gallery also links to the original local MP4 files.

All 112 image/video references in the gallery resolve to local files. Nothing is uploaded, and the HTML contains no external URLs.

Open it with:

```powershell
start reports/error_review/index.html
```

The contact sheets are review aids, not proof of intent or a crime. A sampled frame can miss the relevant action; the video should be checked for context. The numerical findings above are automated measurements; visual confirmation of proposed causes remains a local human-review step.

## 10. Interpretation

1. **Scene/recording-group effects are the strongest pattern.** Errors are heavily concentrated in a small number of groups, and mixed-label groups have a much higher error rate. A model that memorises scene appearance can perform well on familiar scenes and fail when the camera, shop layout, lighting, or background changes.
2. **The representation may be too static.** Mean+std pooling of eight ResNet-18 embeddings discards temporal order. A short shoplifting action can be diluted by many normal-looking frames. This is consistent with false negatives that look Normal in feature space.
3. **Label and trim ambiguity is plausible in mixed groups.** The dataset provides video-level folder labels, not timestamps. Clips from the same recording group may contain similar activity with different labels. This must be checked manually before any cleaning; the test labels must not be changed.
4. **Many errors are near the boundary, but not all.** A different threshold would trade false positives for false negatives rather than remove errors. Test FPR is already high (0.3148), so lowering the threshold globally is not a free improvement.
5. **No simple quality filter is supported.** Brightness, blur, contrast, and motion differences are too weak and inconsistent to justify filtering videos by these metrics.

## 11. Recommended next step - validation only

Phase 7 should be a **new experiment**, not a continuation of tuning on the test set. The test set must remain locked until a new model is selected and documented.

Recommended priority:

1. **Measure scene generalisation with group-aware cross-validation inside the training data.** Report mean and spread across recording groups, not only pooled video accuracy. This directly tests the dominant error pattern.
2. **Add temporal information.** Compare the current mean+std representation with frame-level predictions aggregated by mean/max/percentile, or a small temporal model over frame embeddings. Evaluate on validation only.
3. **Review high-error mixed-label groups locally.** Check whether clips are mislabeled, duplicated, or trimmed so that the action is absent. Any cleaning must be confined to training data and documented; never relabel test data based on model errors.
4. **Consider scene-robust augmentation or normalisation** (brightness/contrast/crop changes, per-video standardisation) and test whether it reduces group-specific failures on validation.
5. **If a threshold is considered, select it on validation only** and report the full FPR/FNR trade-off. Do not tune on test.
6. **Use group-clustered confidence intervals** in future reports so correlated errors within a recording group are not treated as independent.

Do not proceed to Phase 7 until this report and the local gallery have been reviewed and the next experiment is approved.

## 12. Reproduce Phase 6

```powershell
python src/error_analysis.py
python src/review_errors.py --split all --error-type all --frames 8
python -m pytest tests/ -q
```

Current test result: **30 passed, 1 warning** (third-party anyio deprecation).

## 13. Phase 6 outputs

| Output | Purpose |
|---|---|
| `reports/validation_error_analysis.csv` | 25 validation errors with scores, groups, feature similarity, frame metrics |
| `reports/test_error_analysis.csv` | 31 test errors with the same fields |
| `reports/phase6_video_metrics.csv` | All 232 validation/test videos with observable metrics |
| `reports/phase6_group_summary.csv` | Per-group error counts and rates |
| `reports/phase6_analysis_data.json` | Machine-readable Phase 6 summaries and guardrails |
| `reports/phase6_analysis_console.txt` | Console log from the analysis run |
| `reports/error_review/` | Local contact sheets, overviews, HTML gallery, manifest |
