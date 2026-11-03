"""Phase 8: verify the frozen baseline, dependencies, and local demo readiness.

This script is read-only with respect to the Phase 4/5 artifacts. It does not
retrain, retune, re-evaluate the test set, or modify the locked split.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CLASS_NAMES,
    FEATURES_MANIFEST,
    FEATURES_NPZ,
    LABELS_CSV,
    MODEL_METADATA,
    MODEL_PIPELINE,
    PHASE7_BASELINE_ARTIFACTS_JSON,
    PHASE7_COMPARISON_JSON,
    PHASE7_REPORT_MD,
    PHASE8_PYTEST_TXT,
    PHASE8_READINESS_JSON,
    PHASE8_READINESS_REPORT_MD,
    SPLITS_JSON,
    TEST_EVALUATION_JSON,
    TEST_PREDICTIONS_CSV,
    relative_posix,
)
from src.demo import (  # noqa: E402
    DEMO_WARNING,
    SCORE_EXPLANATION,
    load_reference_model,
    predict_video,
    sha256_file,
)
from src.evaluate import verify_integrity  # noqa: E402
from src.preprocess import (  # noqa: E402
    config_hash as preprocessing_config_hash,
    extraction_config,
    load_extractor,
)
from src.train import json_default, read_json, utc_now  # noqa: E402

PACKAGE_NAMES = (
    "scikit-learn",
    "numpy",
    "pandas",
    "joblib",
    "matplotlib",
    "torch",
    "torchvision",
    "streamlit",
    "pytest",
)


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def add_check(checks: list[dict], name: str, expected, actual) -> None:
    checks.append(
        {
            "check": name,
            "expected": expected,
            "actual": actual,
            "passed": bool(expected == actual),
        }
    )


def package_versions() -> dict[str, str]:
    versions = {}
    for name in PACKAGE_NAMES:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def read_text_auto(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-16", "utf-8"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def pytest_summary() -> str:
    if not PHASE8_PYTEST_TXT.exists():
        return "not recorded yet"
    lines = [
        line.strip()
        for line in read_text_auto(PHASE8_PYTEST_TXT).splitlines()
        if line.strip()
    ]
    for line in reversed(lines):
        if re.search(r"\b\d+ passed\b", line):
            return line
    return lines[-1] if lines else "empty pytest output"


def baseline_artifact_checks() -> tuple[list[dict], dict]:
    snapshot = read_json(PHASE7_BASELINE_ARTIFACTS_JSON)
    checks: list[dict] = []
    hashes: dict[str, str] = {}
    for relative_path, record in snapshot["artifacts"].items():
        path = PROJECT_ROOT / Path(relative_path)
        actual = sha256_file(path)
        hashes[relative_path] = actual
        add_check(
            checks,
            f"unchanged Phase 4/5 artifact: {relative_path}",
            record["sha256"],
            actual,
        )
    return checks, hashes


def phase7_checks() -> tuple[list[dict], dict]:
    comparison = read_json(PHASE7_COMPARISON_JSON)
    baseline = comparison["baseline"]["metrics"]
    experiment = comparison["experiment"]["metrics"]
    changes = comparison["error_changes"]
    checks: list[dict] = []
    add_check(checks, "Phase 7 decision", "not_supported", comparison["decision"]["status"])
    add_check(checks, "Phase 7 used test data", False, comparison["decision"]["test_data_used"])
    add_check(
        checks,
        "Phase 7 accuracy was lower",
        True,
        experiment["accuracy"] < baseline["accuracy"],
    )
    add_check(
        checks,
        "Phase 7 balanced accuracy was lower",
        True,
        experiment["balanced_accuracy"] < baseline["balanced_accuracy"],
    )
    add_check(
        checks,
        "Phase 7 macro F1 was lower",
        True,
        experiment["f1_macro"] < baseline["f1_macro"],
    )
    add_check(checks, "Phase 7 fixed no false positives", 0, changes["false_positive_fixed"])
    add_check(checks, "Phase 7 fixed no false negatives", 0, changes["false_negative_fixed"])
    add_check(
        checks,
        "Phase 7 introduced two false positives",
        2,
        changes["false_positive_introduced"],
    )
    add_check(
        checks,
        "Phase 7 introduced two false negatives",
        2,
        changes["false_negative_introduced"],
    )
    add_check(
        checks,
        "Phase 7 net correct-video change",
        -4,
        changes["net_correct_change"],
    )
    summary = {
        "status": comparison["decision"]["status"],
        "baseline_accuracy": baseline["accuracy"],
        "baseline_balanced_accuracy": baseline["balanced_accuracy"],
        "baseline_macro_f1": baseline["f1_macro"],
        "experiment_accuracy": experiment["accuracy"],
        "experiment_balanced_accuracy": experiment["balanced_accuracy"],
        "experiment_macro_f1": experiment["f1_macro"],
        "false_positive_fixed": changes["false_positive_fixed"],
        "false_positive_introduced": changes["false_positive_introduced"],
        "false_negative_fixed": changes["false_negative_fixed"],
        "false_negative_introduced": changes["false_negative_introduced"],
        "net_correct_change": changes["net_correct_change"],
        "adopted": False,
        "test_data_used": comparison["decision"]["test_data_used"],
        "report": relative_posix(PHASE7_REPORT_MD),
    }
    return checks, summary


def verify() -> dict:
    context = verify_integrity()
    data = context["data"]
    metadata = context["metadata"]
    integrity = context["integrity"]
    feature_manifest = read_json(FEATURES_MANIFEST)
    test_evaluation = read_json(TEST_EVALUATION_JSON)
    checks: list[dict] = []

    add_check(checks, "Phase 4/5 integrity checks", 48, integrity["n_checks"])
    add_check(checks, "Phase 4/5 integrity all passed", True, integrity["all_passed"])
    add_check(checks, "official model", "linsvc_c0.0001", metadata["selected_candidate"])

    pipeline, loaded_metadata = load_reference_model()
    add_check(checks, "saved model loaded", True, pipeline is not None)
    add_check(checks, "loaded metadata model version", metadata["model_version"], loaded_metadata["model_version"])
    add_check(checks, "model hash", metadata["pipeline_sha256"], sha256_file(MODEL_PIPELINE))
    add_check(checks, "Phase 5 model hash", metadata["pipeline_sha256"], test_evaluation["integrity"]["model_pipeline_sha256"])
    add_check(checks, "model steps", ["scaler", "classifier"], list(pipeline.named_steps))
    add_check(checks, "model classes", list(CLASS_NAMES), [str(value) for value in pipeline.classes_])
    add_check(checks, "scaler fitted rows", 562, int(pipeline.named_steps["scaler"].n_samples_seen_))
    add_check(checks, "scaler feature dimension", 1024, int(pipeline.named_steps["scaler"].mean_.shape[0]))
    add_check(checks, "classifier C", 0.0001, float(pipeline.named_steps["classifier"].C))
    add_check(checks, "classifier class weight", None, pipeline.named_steps["classifier"].class_weight)
    add_check(checks, "score type", "decision_function", metadata["score_type"])
    add_check(checks, "test set locked", True, metadata["test_set_locked"])
    add_check(checks, "test used for selection", False, metadata["test_set_used_for_selection"])
    add_check(checks, "test metrics computed in Phase 4", False, metadata["test_metrics_computed"])
    add_check(checks, "Phase 5 did not retrain", False, test_evaluation["model_retrained"])
    add_check(checks, "Phase 5 did not tune on test", False, test_evaluation["hyperparameters_tuned_on_test"])
    add_check(checks, "Phase 5 test rows used", 0, test_evaluation["test_set_used_for_training_or_selection"])

    current_config_hash = preprocessing_config_hash(extraction_config())
    add_check(checks, "feature manifest config hash", feature_manifest["config_hash"], metadata["feature"]["feature_config_hash"])
    add_check(checks, "preprocessing config hash current", metadata["feature"]["feature_config_hash"], current_config_hash)
    add_check(checks, "feature dimension", 1024, int(metadata["feature"]["feature_dim"]))
    add_check(checks, "feature shape", [794, 1024], feature_manifest["feature_validation"]["shape"])
    add_check(checks, "feature test lock", True, feature_manifest["test_set_locked"])
    add_check(checks, "features hash", metadata["feature"]["features_sha256"], sha256_file(FEATURES_NPZ))
    add_check(checks, "labels hash", metadata["labels_sha256"], sha256_file(LABELS_CSV))
    add_check(checks, "splits hash", integrity["splits_sha256"], sha256_file(SPLITS_JSON))
    add_check(checks, "labels hash in feature manifest", metadata["labels_sha256"], feature_manifest["dataset"]["labels_sha256"])
    add_check(checks, "splits test lock", True, read_json(SPLITS_JSON)["test_set"]["locked"])
    add_check(checks, "split counts", {"train": 562, "validation": 114, "test": 118}, data["check"]["split_counts"])

    artifact_checks, artifact_hashes = baseline_artifact_checks()
    checks.extend(artifact_checks)
    phase7_checks_list, phase7_summary = phase7_checks()
    checks.extend(phase7_checks_list)

    versions = package_versions()
    expected_versions = metadata.get("package_versions", {})
    version_mismatches = {
        name: {"expected": expected_versions.get(name), "actual": versions.get(name)}
        for name in PACKAGE_NAMES
        if name in expected_versions and expected_versions.get(name) != versions.get(name)
    }
    add_check(checks, "streamlit available", True, versions.get("streamlit") != "not installed")
    add_check(checks, "demo_app exists", True, (PROJECT_ROOT / "src" / "demo_app.py").exists())

    extractor = load_extractor(torch.device("cpu"))
    sample_path = PROJECT_ROOT / data["validation"]["paths"][0]
    smoke = predict_video(
        sample_path,
        pipeline=pipeline,
        metadata=loaded_metadata,
        extractor=extractor,
    )
    add_check(checks, "smoke prediction label valid", True, smoke["predicted_label"] in CLASS_NAMES)
    add_check(checks, "smoke score finite", True, bool(np.isfinite(smoke["decision_score"])))
    add_check(checks, "smoke score is not probability", False, smoke["score_is_probability"])
    add_check(checks, "smoke labels used for prediction", False, smoke["labels_used_for_prediction"])
    add_check(checks, "smoke did not retrain", False, smoke["retrained"])
    add_check(checks, "smoke split not modified", False, smoke["split_modified"])

    failed = [item for item in checks if not item["passed"]]
    if failed:
        raise RuntimeError(
            "Phase 8 readiness checks failed:\n"
            + json.dumps(failed, indent=2, default=json_default)
        )

    return {
        "phase": 8,
        "generated_utc": utc_now(),
        "status": "ready",
        "official_model": {
            "model_version": metadata["model_version"],
            "selected_candidate": metadata["selected_candidate"],
            "pipeline_sha256": metadata["pipeline_sha256"],
            "score_type": metadata["score_type"],
            "hyperparameters": metadata["hyperparameters"],
            "validation_metrics": metadata["validation_metrics"],
            "test_metrics_frozen": test_evaluation["test_metrics"],
            "test_evaluated_once": True,
            "test_set_locked": True,
        },
        "checks": checks,
        "n_checks": len(checks),
        "all_passed": True,
        "artifact_hashes": artifact_hashes,
        "phase7": phase7_summary,
        "package_versions": versions,
        "package_version_mismatches": version_mismatches,
        "demo": {
            "warning": DEMO_WARNING,
            "score_explanation": SCORE_EXPLANATION,
            "smoke_video": relative_posix(sample_path),
            "smoke_predicted_label": smoke["predicted_label"],
            "smoke_decision_score": smoke["decision_score"],
            "smoke_frames_used": smoke["frames_used"],
            "smoke_is_probability": smoke["score_is_probability"],
            "smoke_labels_used": smoke["labels_used_for_prediction"],
        },
        "pytest_summary": pytest_summary(),
        "outputs": {
            "readiness_report": relative_posix(PHASE8_READINESS_REPORT_MD),
            "readiness_json": relative_posix(PHASE8_READINESS_JSON),
        },
    }


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_report(payload: dict) -> None:
    model = payload["official_model"]
    phase7 = payload["phase7"]
    validation = model["validation_metrics"]
    test = model["test_metrics_frozen"]
    lines = [
        "# Phase 8 readiness report",
        "",
        f"Generated: `{payload['generated_utc']}`",
        "",
        "## Status",
        "",
        f"**{payload['status']}**. The frozen Phase 4/5 LinearSVC baseline remains the "
        "official reference model. No retraining, retuning, test re-evaluation, or "
        "deployment was performed.",
        "",
        "All **"
        f"{payload['n_checks']}** Phase 8 readiness checks passed.",
        "",
        "## Official reference model",
        "",
        f"- Model version: `{model['model_version']}`",
        f"- Selected candidate: `{model['selected_candidate']}`",
        f"- Pipeline SHA256: `{model['pipeline_sha256']}`",
        f"- Pipeline: `StandardScaler` + `LinearSVC(C=0.0001)`",
        f"- Score type: `{model['score_type']}` (raw margin, not probability)",
        f"- Validation accuracy / balanced accuracy / macro F1: "
        f"**{validation['accuracy']:.4f} / {validation['balanced_accuracy']:.4f} / "
        f"{validation['f1_macro']:.4f}**",
        f"- Frozen test accuracy / balanced accuracy / macro F1: "
        f"**{test['accuracy']:.4f} / {test['balanced_accuracy']:.4f} / "
        f"{test['f1_macro']:.4f}**",
        f"- Test set locked: **{model['test_set_locked']}**",
        "",
        "The test metrics are reproduced from the frozen Phase 5 artifact only. "
        "They were not recomputed or used for any Phase 8 decision.",
        "",
        "## Phase 7 result",
        "",
        "The temporal max-pooling experiment was **not adopted**.",
        "",
        f"- Phase 7 status: `{phase7['status']}`",
        f"- Baseline validation macro F1: **{phase7['baseline_macro_f1']:.4f}**",
        f"- Temporal max validation macro F1: **{phase7['experiment_macro_f1']:.4f}**",
        f"- Accuracy change: **{phase7['experiment_accuracy'] - phase7['baseline_accuracy']:+.4f}**",
        f"- Macro F1 change: **{phase7['experiment_macro_f1'] - phase7['baseline_macro_f1']:+.4f}**",
        f"- False positives fixed: **{phase7['false_positive_fixed']}**; "
        f"introduced: **{phase7['false_positive_introduced']}**",
        f"- False negatives fixed: **{phase7['false_negative_fixed']}**; "
        f"introduced: **{phase7['false_negative_introduced']}**",
        f"- Net correct-video change: **{phase7['net_correct_change']:+d}**",
        f"- Test data used in Phase 7: **{phase7['test_data_used']}**",
        "",
        "The experiment underperformed validation, added both false positives and "
        "false negatives, and did not fix any baseline validation error. The frozen "
        "baseline remains the reference. Details: `reports/phase7_experiment_report.md`.",
        "",
        "## Verification",
        "",
        "| Check | Result |",
        "|---|---|",
        "| Phase 4/5 integrity checks | 48/48 passed |",
        "| Saved model loads | passed |",
        "| Model hash matches metadata and Phase 5 | passed |",
        "| Pipeline steps and classes | passed |",
        "| Scaler fitted on 562 training rows only | passed |",
        "| Feature manifest and preprocessing config hash | passed |",
        "| Labels and split hashes | passed |",
        "| Locked split and test lock | passed |",
        "| Phase 4/5 artifacts unchanged | passed |",
        "| Local demo smoke prediction | passed |",
        "",
        "Key hashes:",
        "",
        f"- Features: `{payload['artifact_hashes'].get('data/processed/features.npz')}`",
        f"- Labels: `{payload['artifact_hashes'].get('data/annotations/labels.csv')}`",
        f"- Splits: `{payload['artifact_hashes'].get('data/processed/splits.json')}`",
        "",
        "## Local demonstration",
        "",
        "The demonstration loads the saved model and runs one local video through "
        "the existing 8-frame ResNet-18 preprocessing. It does not retrain, modify "
        "the split, or read dataset labels for prediction.",
        "",
        "Run the command-line version:",
        "",
        "```powershell",
        "python src/demo.py --video path\\to\\video.mp4",
        "python src/demo.py --video path\\to\\video.mp4 --json",
        "```",
        "",
        "Run the local Streamlit interface:",
        "",
        "```powershell",
        "streamlit run src/demo_app.py",
        "```",
        "",
        "The interface displays the predicted dataset label, the raw LinearSVC "
        "decision-function score, a score explanation, and a safety warning. No "
        "video, frame, or dataset content is sent to an external service.",
        "",
        f"Smoke-test video: `{payload['demo']['smoke_video']}` (validation split, "
        "used only to verify the prediction path; its label was not used).",
        "",
        f"- Smoke predicted label: **{payload['demo']['smoke_predicted_label']}**",
        f"- Smoke decision score: **{payload['demo']['smoke_decision_score']:+.6f}**",
        f"- Score is a probability: **{payload['demo']['smoke_is_probability']}**",
        f"- Labels used for prediction: **{payload['demo']['smoke_labels_used']}**",
        "",
        f"> {payload['demo']['warning']}",
        "",
        "## Dependencies",
        "",
        "| Package | Installed |",
        "|---|---:|",
    ]
    for name, version in payload["package_versions"].items():
        lines.append(f"| {name} | {version} |")
    if payload["package_version_mismatches"]:
        lines.extend(
            [
                "",
                "**Version mismatches from `model_metadata.json`:**",
                "",
                "```json",
                json.dumps(payload["package_version_mismatches"], indent=2),
                "```",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "No package-version mismatches were found for the packages recorded "
                "in `model_metadata.json`.",
            ]
        )

    lines.extend(
        [
            "",
            "## Reproduce",
            "",
            "```powershell",
            "python -m pip install -r requirements.txt",
            "python src/phase8_readiness.py",
            "python src/demo.py --video path\\to\\video.mp4",
            "streamlit run src/demo_app.py",
            "python -m pytest tests/ -q",
            "```",
            "",
            f"Full test-suite record: **{payload['pytest_summary']}**",
            "",
            "Do not run the Phase 5 test evaluation again. The final test result is "
            "frozen and must not be used for tuning or demonstration decisions.",
            "",
            "## Limitations",
            "",
            "- Labels are source-folder video-level labels, not verified annotations.",
            "- Features are static mean + standard deviation aggregates over eight "
            "frames; motion and temporal order are not modelled explicitly.",
            "- The model is a small linear baseline on one dataset and camera setup.",
            "- The decision score is not calibrated and must not be described as a "
            "probability or as proof of theft or intent.",
            "- The demonstration is local and experimental; it is not a deployed "
            "surveillance or accusation system.",
            "",
            "## Outputs",
            "",
            f"- Machine-readable readiness: `{payload['outputs']['readiness_json']}`",
            f"- This report: `{payload['outputs']['readiness_report']}`",
            "- Local demo: `src/demo.py` and `src/demo_app.py`",
            "- Tests: `tests/test_demo.py` and `tests/test_phase8_readiness.py`",
        ]
    )
    PHASE8_READINESS_REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    payload = verify()
    write_json(PHASE8_READINESS_JSON, payload)
    write_report(payload)
    print(json.dumps({"status": payload["status"], "checks": payload["n_checks"]}, indent=2))
    print(f"Report: {PHASE8_READINESS_REPORT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
