"""Phase 5: final held-out test evaluation of the saved baseline pipeline.

The script verifies the model, feature cache, labels, and split manifests
before any test metric is computed. It never fits or tunes a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CLASS_NAMES,
    FEATURE_DIM,
    FEATURES_MANIFEST,
    FEATURES_NPZ,
    LABELS_CSV,
    MODEL_METADATA,
    MODEL_PIPELINE,
    SPLITS_JSON,
    TEST_CONFUSION_PNG,
    TEST_EVALUATION_JSON,
    TEST_EVALUATION_SUMMARY_CSV,
    TEST_PER_CLASS_CSV,
    TEST_PREDICTIONS_CSV,
    TEST_REPORT_MD,
    TRAINING_DATA_CHECK_JSON,
    VALIDATION_RESULTS_JSON,
    relative_posix,
)
from src.train import (  # noqa: E402
    compute_metrics,
    load_authoritative_data,
    package_versions,
    read_json,
    sha256_file,
    utc_now,
)

TEST_CAVEATS = [
    "The model was not retrained, retuned, or threshold-adjusted during test evaluation.",
    "Test labels come from source-folder video-level annotations and were not independently verified.",
    "Features are mean/std aggregates of eight frames and do not explicitly model motion or temporal order.",
    "The test set contains 118 videos from 35 recording groups, a small sample from one dataset.",
    "The model is a linear baseline on ImageNet features, not a validated real-world theft detector.",
    "No claim of deployment readiness or reliable real-world shoplifting detection is supported.",
]


class IntegrityError(RuntimeError):
    pass


def utc_stamp() -> str:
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


def verify_integrity() -> dict:
    required_paths = [
        MODEL_PIPELINE,
        MODEL_METADATA,
        FEATURES_NPZ,
        FEATURES_MANIFEST,
        LABELS_CSV,
        SPLITS_JSON,
        VALIDATION_RESULTS_JSON,
        TRAINING_DATA_CHECK_JSON,
    ]
    missing = [relative_posix(path) for path in required_paths if not path.exists()]
    if missing:
        raise IntegrityError(f"Missing required authoritative files: {missing}")

    try:
        data = load_authoritative_data()
    except Exception as exc:
        raise IntegrityError(f"Authoritative data verification failed: {exc}") from exc

    metadata = read_json(MODEL_METADATA)
    validation_results = read_json(VALIDATION_RESULTS_JSON)
    training_check = read_json(TRAINING_DATA_CHECK_JSON)
    split_manifest = read_json(SPLITS_JSON)
    feature_manifest = read_json(FEATURES_MANIFEST)
    pipeline = joblib.load(MODEL_PIPELINE)

    checks: list[dict] = []
    check = data["check"]
    test_indices = data["indices"]["test"]
    test_paths = set(data["paths"][test_indices])
    test_groups = set(data["groups"][test_indices])
    train_paths = set(data["paths"][data["indices"]["train"]])
    validation_paths = set(data["paths"][data["indices"]["validation"]])
    train_groups = set(data["groups"][data["indices"]["train"]])
    validation_groups = set(data["groups"][data["indices"]["validation"]])

    add_check(checks, "features.npz exists", True, FEATURES_NPZ.exists())
    add_check(checks, "features SHA256 matches metadata", metadata["feature"]["features_sha256"], check["features_sha256"])
    add_check(checks, "labels SHA256 matches metadata", metadata["labels_sha256"], check["labels_sha256"])
    add_check(checks, "labels SHA256 matches splits manifest", split_manifest["dataset"]["labels_sha256"], check["labels_sha256"])
    add_check(checks, "labels SHA256 matches feature manifest", feature_manifest["dataset"]["labels_sha256"], check["labels_sha256"])
    add_check(checks, "feature config hash matches metadata", metadata["feature"]["feature_config_hash"], check["feature_config_hash"])
    add_check(checks, "feature config hash matches feature manifest", feature_manifest["config_hash"], check["feature_config_hash"])
    add_check(checks, "feature dimension matches metadata", int(metadata["feature"]["feature_dim"]), FEATURE_DIM)
    add_check(checks, "model file SHA256 matches metadata", metadata["pipeline_sha256"], sha256_file(MODEL_PIPELINE))
    add_check(checks, "selected candidate", "linsvc_c0.0001", metadata["selected_candidate"])
    add_check(checks, "selected family", True, metadata["pipeline_steps"][1] == "classifier:linear_svm" and metadata["score_type"] == "decision_function")
    add_check(checks, "selected C", 0.0001, float(metadata["hyperparameters"]["C"]))
    add_check(checks, "selected class weight", None, metadata["hyperparameters"].get("class_weight"))
    add_check(checks, "selection used validation only", True, metadata["selection_used_validation_only"])
    add_check(checks, "test set locked in model metadata", True, metadata["test_set_locked"])
    add_check(checks, "test used for selection in model metadata", False, metadata["test_set_used_for_selection"])
    add_check(checks, "test metrics already computed in model metadata", False, metadata["test_metrics_computed"])
    add_check(checks, "test set locked in validation results", True, validation_results["test_set_locked"])
    add_check(checks, "test metrics computed in validation results", False, validation_results["test_metrics_computed"])
    add_check(checks, "validation selection candidate", metadata["selected_candidate"], validation_results["selection"]["selected_candidate"])
    add_check(checks, "test set locked in split manifest", True, split_manifest["test_set"]["locked"])
    add_check(checks, "zero group overlap in split manifest", True, split_manifest["integrity"]["zero_group_overlap"])
    add_check(checks, "test set locked in feature manifest", True, feature_manifest["test_set_locked"])
    add_check(checks, "feature manifest shape", [794, FEATURE_DIM], feature_manifest["feature_validation"]["shape"])
    add_check(checks, "test rows used before evaluation", 0, check["test_rows_used_for_training_or_selection"])
    add_check(checks, "training check test rows used", 0, training_check["test_rows_used_for_training_or_selection"])
    add_check(checks, "metadata training count", 562, metadata["training"]["n_train"])
    add_check(checks, "metadata validation count", 114, metadata["training"]["n_validation"])
    add_check(checks, "metadata test count", 118, metadata["training"]["n_test_not_used"])
    add_check(checks, "test video count", 118, len(test_indices))
    add_check(checks, "test Normal count", 54, int(np.sum(data["y"][test_indices] == "Normal")))
    add_check(checks, "test Shoplifting count", 64, int(np.sum(data["y"][test_indices] == "Shoplifting")))
    add_check(checks, "test count in split manifest", 118, split_manifest["splits"]["test"]["n_videos"])
    add_check(checks, "test Normal count in split manifest", 54, split_manifest["splits"]["test"]["class_counts"]["Normal"])
    add_check(checks, "test Shoplifting count in split manifest", 64, split_manifest["splits"]["test"]["class_counts"]["Shoplifting"])
    add_check(checks, "test paths match split manifest", set(split_manifest["splits"]["test"]["videos"]), test_paths)
    add_check(checks, "test paths disjoint from train", 0, len(test_paths & train_paths))
    add_check(checks, "test paths disjoint from validation", 0, len(test_paths & validation_paths))
    add_check(checks, "test groups disjoint from train", 0, len(test_groups & train_groups))
    add_check(checks, "test groups disjoint from validation", 0, len(test_groups & validation_groups))
    add_check(checks, "pipeline steps", ["scaler", "classifier"], list(pipeline.named_steps))
    add_check(checks, "pipeline classes", list(CLASS_NAMES), [str(value) for value in pipeline.classes_])
    add_check(checks, "scaler fitted on training rows", 562, int(pipeline.named_steps["scaler"].n_samples_seen_))
    add_check(checks, "scaler feature dimension", FEATURE_DIM, int(pipeline.named_steps["scaler"].mean_.shape[0]))
    add_check(checks, "classifier type", LinearSVC, type(pipeline.named_steps["classifier"]))
    add_check(checks, "classifier C", 0.0001, float(pipeline.named_steps["classifier"].C))
    add_check(checks, "classifier class weight", None, pipeline.named_steps["classifier"].class_weight)
    add_check(checks, "model metadata test count", metadata["training"]["n_test_not_used"], len(test_indices))

    failed = [item for item in checks if not item["passed"]]
    if failed:
        formatted = json.dumps(failed, indent=2, default=str)
        raise IntegrityError(f"{len(failed)} integrity check(s) failed:\n{formatted}")

    integrity = {
        "all_passed": True,
        "n_checks": len(checks),
        "checks": checks,
        "splits_json": relative_posix(SPLITS_JSON),
        "splits_sha256": sha256_file(SPLITS_JSON),
        "feature_manifest_sha256": sha256_file(FEATURES_MANIFEST),
        "model_metadata_sha256": sha256_file(MODEL_METADATA),
        "model_pipeline_sha256": sha256_file(MODEL_PIPELINE),
        "verified_utc": utc_stamp(),
    }

    return {
        "data": data,
        "pipeline": pipeline,
        "metadata": metadata,
        "validation_results": validation_results,
        "integrity": integrity,
        "test_groups": test_groups,
    }


def comparison_rows(validation: dict, test: dict, validation_n: int, test_n: int) -> list[dict]:
    rows = []
    for split_name, metrics, n in (
        ("validation", validation, validation_n),
        ("test", test, test_n),
    ):
        rows.append(
            {
                "split": split_name,
                "n": n,
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
                "precision_weighted": metrics["precision_weighted"],
                "recall_weighted": metrics["recall_weighted"],
                "f1_weighted": metrics["f1_weighted"],
                "false_positive_rate": metrics["false_positive_rate"],
                "false_negative_rate": metrics["false_negative_rate"],
                "true_negative": metrics["true_negative"],
                "false_positive": metrics["false_positive"],
                "false_negative": metrics["false_negative"],
                "true_positive": metrics["true_positive"],
            }
        )
    return rows


def generalization_gap(validation: dict, test: dict) -> dict:
    keys = [
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "false_positive_rate",
        "false_negative_rate",
    ]
    deltas = {key: float(test[key] - validation[key]) for key in keys}
    accuracy_delta = deltas["accuracy"]
    if accuracy_delta < 0:
        interpretation = (
            f"Test accuracy is {abs(accuracy_delta):.4f} lower than validation accuracy. "
            "The saved model and threshold were not changed. The gap is descriptive and "
            "may reflect sampling variation across held-out recording groups, scene or "
            "label differences, and the limited validation sample."
        )
    elif accuracy_delta > 0:
        interpretation = (
            f"Test accuracy is {accuracy_delta:.4f} higher than validation accuracy. "
            "The saved model and threshold were not changed. This does not establish "
            "generalisation; the test set is small and comes from the same dataset."
        )
    else:
        interpretation = (
            "Test and validation accuracy are identical after rounding. The saved model "
            "and threshold were not changed."
        )
    return {
        "deltas_test_minus_validation": deltas,
        "accuracy_gap": accuracy_delta,
        "interpretation": interpretation,
        "model_changed_after_comparison": False,
    }


def save_confusion_matrix(metrics: dict, path: Path) -> None:
    matrix = np.asarray(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, matrix.max()))
    threshold = matrix.max() / 2.0
    for row in range(2):
        for column in range(2):
            value = matrix[row, column]
            ax.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                fontsize=15,
                color="white" if value > threshold else "black",
            )
    ax.set_xticks([0, 1], labels=CLASS_NAMES)
    ax.set_yticks([0, 1], labels=CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(
        f"Held-out test confusion matrix\nAccuracy={metrics['accuracy']:.4f}, "
        f"macro F1={metrics['f1_macro']:.4f}"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def metric_rows(metrics: dict) -> list[dict]:
    rows = []
    for class_name in CLASS_NAMES:
        values = metrics["per_class"][class_name]
        rows.append(
            {
                "class": class_name,
                "precision": values["precision"],
                "recall": values["recall"],
                "f1": values["f1"],
                "support": values["support"],
            }
        )
    return rows


def write_report(
    context: dict,
    test_metrics: dict,
    validation_metrics: dict,
    gap: dict,
    test_group_count: int,
    path: Path,
) -> None:
    metadata = context["metadata"]
    check = context["data"]["check"]
    integrity = context["integrity"]
    normal = test_metrics["per_class"]["Normal"]
    shoplifting = test_metrics["per_class"]["Shoplifting"]
    test_n = check["split_counts"]["test"]
    validation_n = check["split_counts"]["validation"]

    def delta(key: str) -> float:
        return gap["deltas_test_minus_validation"][key]

    lines = [
        "# Phase 5 final test evaluation",
        "",
        f"Generated: `{utc_now()}`",
        "",
        "## Integrity",
        "",
        f"All **{integrity['n_checks']}** pre-evaluation checks passed.",
        "",
        f"- Model version: `{metadata['model_version']}`",
        f"- Selected candidate: `{metadata['selected_candidate']}`",
        f"- Model SHA256: `{integrity['model_pipeline_sha256']}`",
        f"- Feature SHA256: `{check['features_sha256']}`",
        f"- Labels SHA256: `{check['labels_sha256']}`",
        f"- Splits SHA256: `{integrity['splits_sha256']}`",
        f"- Feature config hash: `{check['feature_config_hash']}`",
        f"- Scaler fitted on **{metadata['training']['n_train']}** training rows",
        "- Test set locked: **True**; test rows used for training or selection: **0**",
        "- No retraining, retuning, or threshold change was performed.",
        "",
        "## Held-out test set",
        "",
        f"- Videos: **{test_n}**",
        f"- Recording groups: **{test_group_count}**",
        f"- Normal: **{check['split_class_counts']['test']['Normal']}**",
        f"- Shoplifting: **{check['split_class_counts']['test']['Shoplifting']}**",
        "",
        "## Test metrics",
        "",
        f"- Accuracy: **{test_metrics['accuracy']:.4f}**",
        f"- Balanced accuracy: **{test_metrics['balanced_accuracy']:.4f}**",
        f"- Macro precision: **{test_metrics['precision_macro']:.4f}**",
        f"- Macro recall: **{test_metrics['recall_macro']:.4f}**",
        f"- Macro F1: **{test_metrics['f1_macro']:.4f}**",
        f"- Weighted F1: **{test_metrics['f1_weighted']:.4f}**",
        f"- False-positive rate (Normal predicted Shoplifting): **{test_metrics['false_positive_rate']:.4f}**",
        f"- False-negative rate (Shoplifting predicted Normal): **{test_metrics['false_negative_rate']:.4f}**",
        "",
        "### Confusion matrix",
        "",
        "| True \\ Predicted | Normal | Shoplifting |",
        "|---|---:|---:|",
        f"| Normal | {test_metrics['true_negative']} | {test_metrics['false_positive']} |",
        f"| Shoplifting | {test_metrics['false_negative']} | {test_metrics['true_positive']} |",
        "",
        "### Per-class metrics",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
        f"| Normal | {normal['precision']:.4f} | {normal['recall']:.4f} | {normal['f1']:.4f} | {normal['support']} |",
        f"| Shoplifting | {shoplifting['precision']:.4f} | {shoplifting['recall']:.4f} | {shoplifting['f1']:.4f} | {shoplifting['support']} |",
        "",
        f"![Test confusion matrix]({TEST_CONFUSION_PNG.name})",
        "",
        "## Validation vs test",
        "",
        "| Metric | Validation | Test | Delta (test - validation) |",
        "|---|---:|---:|---:|",
        f"| Videos | {validation_n} | {test_n} | n/a |",
        f"| Accuracy | {validation_metrics['accuracy']:.4f} | {test_metrics['accuracy']:.4f} | {delta('accuracy'):+.4f} |",
        f"| Balanced accuracy | {validation_metrics['balanced_accuracy']:.4f} | {test_metrics['balanced_accuracy']:.4f} | {delta('balanced_accuracy'):+.4f} |",
        f"| Macro precision | {validation_metrics['precision_macro']:.4f} | {test_metrics['precision_macro']:.4f} | {delta('precision_macro'):+.4f} |",
        f"| Macro recall | {validation_metrics['recall_macro']:.4f} | {test_metrics['recall_macro']:.4f} | {delta('recall_macro'):+.4f} |",
        f"| Macro F1 | {validation_metrics['f1_macro']:.4f} | {test_metrics['f1_macro']:.4f} | {delta('f1_macro'):+.4f} |",
        f"| Weighted F1 | {validation_metrics['f1_weighted']:.4f} | {test_metrics['f1_weighted']:.4f} | {delta('f1_weighted'):+.4f} |",
        f"| FPR | {validation_metrics['false_positive_rate']:.4f} | {test_metrics['false_positive_rate']:.4f} | {delta('false_positive_rate'):+.4f} |",
        f"| FNR | {validation_metrics['false_negative_rate']:.4f} | {test_metrics['false_negative_rate']:.4f} | {delta('false_negative_rate'):+.4f} |",
        "",
        "## Generalization gap",
        "",
        gap["interpretation"],
        "",
        "The validation estimate was based on 114 videos and the test estimate on 118 "
        "videos from different recording groups. No model or threshold adjustment was "
        "made after seeing the test metrics.",
        "",
        "## Limitations",
        "",
        "- Dataset labels are source-folder video-level labels; they are not verified "
        "frame-level annotations and may contain label noise.",
        "- Features are mean/std aggregates of eight sampled frames; motion, pose, "
        "object interactions, and temporal order are not modelled explicitly.",
        "- The test set is small and comes from one dataset and camera setup; this is "
        "not evidence of generalisation to other stores or cameras.",
        "- The model is not calibrated and was not validated for real-time or "
        "high-stakes deployment.",
        "- **This baseline must not be treated as a reliable real-world theft "
        "detection system or used to accuse individuals.**",
        "",
        "## Reproducibility",
        "",
        f"- Random seed: **{metadata['random_seed']}**",
        f"- Package versions: `{json.dumps(package_versions(), sort_keys=True)}`",
        "- Test metric computed after all integrity checks passed.",
        "- Saved predictions use the pipeline's default LinearSVC decision threshold.",
        "",
        "## Generated files",
        "",
        f"- `{relative_posix(TEST_PREDICTIONS_CSV)}`",
        f"- `{relative_posix(TEST_EVALUATION_JSON)}`",
        f"- `{relative_posix(TEST_EVALUATION_SUMMARY_CSV)}`",
        f"- `{relative_posix(TEST_PER_CLASS_CSV)}`",
        f"- `{relative_posix(TEST_CONFUSION_PNG)}`",
        f"- `{relative_posix(TEST_REPORT_MD)}`",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_evaluation(context: dict) -> dict:
    data = context["data"]
    pipeline = context["pipeline"]
    metadata = context["metadata"]
    validation_metrics = metadata["validation_metrics"]
    test_indices = data["indices"]["test"]

    X_test = data["X"][test_indices]
    y_test = data["y"][test_indices]
    test_paths = data["paths"][test_indices]
    test_groups = data["groups"][test_indices]

    y_pred = pipeline.predict(X_test)
    scores = np.asarray(pipeline.decision_function(X_test), dtype=float)
    test_metrics = compute_metrics(y_test, y_pred)
    gap = generalization_gap(validation_metrics, test_metrics)

    predictions = pd.DataFrame(
        {
            "video_path": test_paths,
            "source_group": test_groups,
            "true_label": y_test,
            "predicted_label": y_pred,
            "decision_score": scores,
            "correct": y_test == y_pred,
        }
    )
    predictions.to_csv(TEST_PREDICTIONS_CSV, index=False)

    comparison = pd.DataFrame(
        comparison_rows(
            validation_metrics,
            test_metrics,
            len(data["indices"]["validation"]),
            len(test_indices),
        )
    )
    comparison.to_csv(TEST_EVALUATION_SUMMARY_CSV, index=False)
    pd.DataFrame(metric_rows(test_metrics)).to_csv(TEST_PER_CLASS_CSV, index=False)
    save_confusion_matrix(test_metrics, TEST_CONFUSION_PNG)

    evaluation = {
        "phase": 5,
        "created_utc": utc_stamp(),
        "evaluation_type": "final held-out test",
        "model_version": metadata["model_version"],
        "selected_candidate": metadata["selected_candidate"],
        "hyperparameters": metadata["hyperparameters"],
        "test_set": {
            "n_videos": int(len(test_indices)),
            "n_groups": int(len(set(test_groups))),
            "class_counts": data["check"]["split_class_counts"]["test"],
            "predictions_file": relative_posix(TEST_PREDICTIONS_CSV),
            "splits_sha256": context["integrity"]["splits_sha256"],
        },
        "integrity": context["integrity"],
        "test_metrics": test_metrics,
        "validation_metrics": validation_metrics,
        "generalization_gap": gap,
        "test_set_used_for_training_or_selection": False,
        "model_retrained": False,
        "hyperparameters_tuned_on_test": False,
        "decision_threshold_changed": False,
        "test_metrics_computed": True,
        "package_versions": package_versions(),
        "caveats": TEST_CAVEATS,
        "outputs": {
            "predictions_csv": relative_posix(TEST_PREDICTIONS_CSV),
            "summary_csv": relative_posix(TEST_EVALUATION_SUMMARY_CSV),
            "per_class_csv": relative_posix(TEST_PER_CLASS_CSV),
            "confusion_png": relative_posix(TEST_CONFUSION_PNG),
            "report_md": relative_posix(TEST_REPORT_MD),
        },
    }
    with TEST_EVALUATION_JSON.open("w", encoding="utf-8") as handle:
        json.dump(evaluation, handle, indent=2, default=str)

    write_report(
        context,
        test_metrics,
        validation_metrics,
        gap,
        len(set(test_groups)),
        TEST_REPORT_MD,
    )
    return evaluation


def print_integrity_summary(context: dict) -> None:
    integrity = context["integrity"]
    data = context["data"]
    metadata = context["metadata"]
    print(f"Integrity checks passed: {integrity['n_checks']}/{integrity['n_checks']}")
    print(f"  Model version: {metadata['model_version']}")
    print(f"  Model SHA256: {integrity['model_pipeline_sha256']}")
    print(f"  Feature config hash: {data['check']['feature_config_hash']}")
    print(f"  Test videos: {data['check']['split_counts']['test']} "
          f"({data['check']['split_class_counts']['test']['Normal']} Normal, "
          f"{data['check']['split_class_counts']['test']['Shoplifting']} Shoplifting)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="verify model and data integrity without computing test metrics",
    )
    args = parser.parse_args()

    try:
        context = verify_integrity()
    except IntegrityError as exc:
        print("INTEGRITY CHECK FAILED", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        return 2

    print_integrity_summary(context)
    if args.check_only:
        print("Check-only mode: test metrics were not computed.")
        return 0

    evaluation = run_evaluation(context)
    metrics = evaluation["test_metrics"]
    gap = evaluation["generalization_gap"]

    print("\nFinal test results")
    print(f"  Test videos: {evaluation['test_set']['n_videos']}")
    print(f"  Test groups: {evaluation['test_set']['n_groups']}")
    print(f"  Class counts: {evaluation['test_set']['class_counts']}")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Balanced accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"  Macro precision: {metrics['precision_macro']:.4f}")
    print(f"  Macro recall: {metrics['recall_macro']:.4f}")
    print(f"  Macro F1: {metrics['f1_macro']:.4f}")
    print(f"  FPR: {metrics['false_positive_rate']:.4f}")
    print(f"  FNR: {metrics['false_negative_rate']:.4f}")
    print(f"  Confusion matrix: {metrics['confusion_matrix']}")
    print(f"  Validation accuracy: {evaluation['validation_metrics']['accuracy']:.4f}")
    print(f"  Test - validation accuracy: {gap['accuracy_gap']:+.4f}")
    print(f"  Predictions: {TEST_PREDICTIONS_CSV}")
    print(f"  Report: {TEST_REPORT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
