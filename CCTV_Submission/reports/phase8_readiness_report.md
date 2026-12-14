# Phase 8 readiness report

Generated: `2026-11-03T12:15:12+00:00`

## Status

**ready**. The frozen Phase 4/5 LinearSVC baseline remains the official reference model. No retraining, retuning, test re-evaluation, or deployment was performed.

All **61** Phase 8 readiness checks passed.

## Official reference model

- Model version: `baseline-linsvc_c0p0001-20261102T062122Z`
- Selected candidate: `linsvc_c0.0001`
- Pipeline SHA256: `cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8`
- Pipeline: `StandardScaler` + `LinearSVC(C=0.0001)`
- Score type: `decision_function` (raw margin, not probability)
- Validation accuracy / balanced accuracy / macro F1: **0.7807 / 0.7844 / 0.7805**
- Frozen test accuracy / balanced accuracy / macro F1: **0.7373 / 0.7332 / 0.7341**
- Test set locked: **True**

The test metrics are reproduced from the frozen Phase 5 artifact only. They were not recomputed or used for any Phase 8 decision.

## Phase 7 result

The temporal max-pooling experiment was **not adopted**.

- Phase 7 status: `not_supported`
- Baseline validation macro F1: **0.7805**
- Temporal max validation macro F1: **0.7454**
- Accuracy change: **-0.0351**
- Macro F1 change: **-0.0351**
- False positives fixed: **0**; introduced: **2**
- False negatives fixed: **0**; introduced: **2**
- Net correct-video change: **-4**
- Test data used in Phase 7: **False**

The experiment underperformed validation, added both false positives and false negatives, and did not fix any baseline validation error. The frozen baseline remains the reference. Details: `reports/phase7_experiment_report.md`.

## Verification

| Check | Result |
|---|---|
| Phase 4/5 integrity checks | 48/48 passed |
| Saved model loads | passed |
| Model hash matches metadata and Phase 5 | passed |
| Pipeline steps and classes | passed |
| Scaler fitted on 562 training rows only | passed |
| Feature manifest and preprocessing config hash | passed |
| Labels and split hashes | passed |
| Locked split and test lock | passed |
| Phase 4/5 artifacts unchanged | passed |
| Local demo smoke prediction | passed |

Key hashes:

- Features: `eae1f2cfa99b5a8276f25ff286af13a53e6269fc275095819c57ca2b7dab5753`
- Labels: `e61d4f036d0ecec9c8d421030d40a0b399a0d11ad9ff6ed9b14d2565e17449b4`
- Splits: `6e60d5400e0eed99a206acee90036fbc2a54790c79294986e7ffc92286cc7fbd`

## Local demonstration

The demonstration loads the saved model and runs one local video through the existing 8-frame ResNet-18 preprocessing. It does not retrain, modify the split, or read dataset labels for prediction.

Run the command-line version:

```powershell
python src/demo.py --video path\to\video.mp4
python src/demo.py --video path\to\video.mp4 --json
```

Run the local Streamlit interface:

```powershell
streamlit run src/demo_app.py
```

The interface displays the predicted dataset label, the raw LinearSVC decision-function score, a score explanation, and a safety warning. No video, frame, or dataset content is sent to an external service.

Smoke-test video: `normal/normal/main111_Trim1.mp4` (validation split, used only to verify the prediction path; its label was not used).

- Smoke predicted label: **Normal**
- Smoke decision score: **-0.336694**
- Score is a probability: **False**
- Labels used for prediction: **False**

> EXPERIMENTAL CLASSIFICATION ONLY. This output is not proof of theft, criminal intent, or any other wrongdoing. It is a research baseline on a small dataset and must not be used to accuse, monitor, or make decisions about people.

## Dependencies

| Package | Installed |
|---|---:|
| scikit-learn | 1.8.0 |
| numpy | 2.4.6 |
| pandas | 3.0.3 |
| joblib | 1.5.3 |
| matplotlib | 3.10.9 |
| torch | 2.12.0 |
| torchvision | 0.27.0 |
| streamlit | 1.66.1 |
| pytest | 9.2.0 |

No package-version mismatches were found for the packages recorded in `model_metadata.json`.

## Reproduce

```powershell
python -m pip install -r requirements.txt
python src/phase8_readiness.py
python src/demo.py --video path\to\video.mp4
streamlit run src/demo_app.py
python -m pytest tests/ -q
```

Full test-suite record: **52 passed, 1 warning in 32.10s**

Do not run the Phase 5 test evaluation again. The final test result is frozen and must not be used for tuning or demonstration decisions.

## Limitations

- Labels are source-folder video-level labels, not verified annotations.
- Features are static mean + standard deviation aggregates over eight frames; motion and temporal order are not modelled explicitly.
- The model is a small linear baseline on one dataset and camera setup.
- The decision score is not calibrated and must not be described as a probability or as proof of theft or intent.
- The demonstration is local and experimental; it is not a deployed surveillance or accusation system.

## Outputs

- Machine-readable readiness: `reports/phase8_readiness.json`
- This report: `reports/phase8_readiness_report.md`
- Local demo: `src/demo.py` and `src/demo_app.py`
- Tests: `tests/test_demo.py` and `tests/test_phase8_readiness.py`
