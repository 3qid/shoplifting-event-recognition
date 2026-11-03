"""Phase 4: train and compare linear baselines on cached video features.

This script deliberately reads only the training and validation splits. The
test split is checked for integrity but is never passed to a classifier, a
scaler, a metric, or a selection rule.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
import warnings
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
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
    RANDOM_SEED,
    SPLIT_NAMES,
    SPLITS_JSON,
    TRAINING_DATA_CHECK_JSON,
    VALIDATION_CONFUSION_PNG,
    VALIDATION_PER_CLASS_CSV,
    VALIDATION_PREDICTIONS_CSV,
    VALIDATION_REPORT_MD,
    VALIDATION_RESULTS_CSV,
    VALIDATION_RESULTS_JSON,
    relative_posix,
)

CAVEATS = [
    "Model selection uses the validation split only; test performance is not computed in this phase.",
    "The validation split has only 114 videos, so small metric differences may not be stable.",
    "Features are frame-based aggregates; motion and temporal order are not modelled explicitly.",
    "Labels are source-folder video-level labels, not independently verified annotations.",
    "The linear probability/margin scores are not calibrated.",
    "Default classification thresholds are used (0.5 for Logistic Regression, 0 for LinearSVC).",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def package_versions() -> dict[str, str]:
    names = [
        "scikit-learn",
        "numpy",
        "pandas",
        "joblib",
        "matplotlib",
        "torch",
        "torchvision",
        "pytest",
    ]
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def load_authoritative_data() -> dict:
    if not FEATURES_NPZ.exists():
        raise FileNotFoundError(f"Missing features file: {FEATURES_NPZ}")
    if not FEATURES_MANIFEST.exists():
        raise FileNotFoundError(f"Missing features manifest: {FEATURES_MANIFEST}")
    if not LABELS_CSV.exists():
        raise FileNotFoundError(f"Missing labels file: {LABELS_CSV}")
    if not SPLITS_JSON.exists():
        raise FileNotFoundError(f"Missing splits manifest: {SPLITS_JSON}")

    features = np.load(FEATURES_NPZ, allow_pickle=False)
    required = {"X", "y", "video_paths", "splits", "groups", "config_hash", "feature_dim"}
    missing = sorted(required.difference(features.files))
    if missing:
        raise ValueError(f"features.npz is missing arrays: {missing}")

    X = np.asarray(features["X"], dtype=np.float32)
    y = np.asarray(features["y"]).astype(str)
    paths = np.asarray(features["video_paths"]).astype(str)
    splits = np.asarray(features["splits"]).astype(str)
    groups = np.asarray(features["groups"]).astype(str)
    feature_config_hash = str(features["config_hash"].item())
    feature_dim = int(features["feature_dim"].item())

    labels = pd.read_csv(LABELS_CSV)
    split_manifest = read_json(SPLITS_JSON)
    feature_manifest = read_json(FEATURES_MANIFEST)

    labels_sha = sha256_file(LABELS_CSV)
    expected_labels_sha = split_manifest["dataset"]["labels_sha256"]
    if labels_sha != expected_labels_sha:
        raise ValueError(
            f"labels.csv SHA256 mismatch: {labels_sha} != {expected_labels_sha}"
        )

    if feature_config_hash != feature_manifest["config_hash"]:
        raise ValueError("features.npz config_hash does not match the features manifest")
    if feature_dim != FEATURE_DIM:
        raise ValueError(f"features.npz feature_dim is {feature_dim}, expected {FEATURE_DIM}")
    if list(X.shape) != [len(labels), FEATURE_DIM]:
        raise ValueError(f"Unexpected feature matrix shape: {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains non-finite values")
    if not labels["video_path"].is_unique:
        raise ValueError("labels.csv contains duplicate video_path values")
    if len(set(paths)) != len(paths):
        raise ValueError("features.npz contains duplicate video paths")
    if set(paths) != set(labels["video_path"]):
        raise ValueError("Feature paths do not match labels.csv paths")
    if set(splits) != set(SPLIT_NAMES):
        raise ValueError(f"Unexpected split labels: {sorted(set(splits))}")
    if set(y) != set(CLASS_NAMES):
        raise ValueError(f"Unexpected class labels: {sorted(set(y))}")

    label_map = dict(zip(labels["video_path"], labels["label"]))
    group_map = dict(zip(labels["video_path"], labels["source_group"]))
    for path, label, group in zip(paths, y, groups):
        if label_map[path] != label:
            raise ValueError(f"Label mismatch for {path}")
        if str(group_map[path]).lower() != group.lower():
            raise ValueError(f"Group mismatch for {path}")

    split_map = {}
    for split_name in SPLIT_NAMES:
        for path in split_manifest["splits"][split_name]["videos"]:
            if path in split_map:
                raise ValueError(f"Video assigned to multiple splits: {path}")
            split_map[path] = split_name
    if set(split_map) != set(paths):
        raise ValueError("Splits manifest videos do not match features.npz paths")
    for path, split_name in zip(paths, splits):
        if split_map[path] != split_name:
            raise ValueError(f"Split mismatch for {path}")

    if not split_manifest["integrity"]["zero_group_overlap"]:
        raise ValueError("splits.json reports group overlap")
    if not split_manifest["integrity"]["all_videos_assigned_exactly_once"]:
        raise ValueError("splits.json reports incomplete video assignment")
    if not split_manifest["test_set"]["locked"]:
        raise ValueError("Test set is not locked in splits.json")
    if not feature_manifest["test_set_locked"]:
        raise ValueError("Feature manifest does not mark the test set as locked")
    if feature_manifest["feature_validation"]["shape"] != list(X.shape):
        raise ValueError("Feature manifest shape does not match features.npz")

    indices = {name: np.where(splits == name)[0] for name in SPLIT_NAMES}
    path_sets = {name: set(paths[indices[name]]) for name in SPLIT_NAMES}
    group_sets = {name: set(groups[indices[name]]) for name in SPLIT_NAMES}
    overlap = {
        "train_vs_validation": len(path_sets["train"] & path_sets["validation"]),
        "train_vs_test": len(path_sets["train"] & path_sets["test"]),
        "validation_vs_test": len(path_sets["validation"] & path_sets["test"]),
    }
    group_overlap = {
        "train_vs_validation": len(group_sets["train"] & group_sets["validation"]),
        "train_vs_test": len(group_sets["train"] & group_sets["test"]),
        "validation_vs_test": len(group_sets["validation"] & group_sets["test"]),
    }
    if any(overlap.values()) or any(group_overlap.values()):
        raise ValueError(f"Split isolation failed: paths={overlap}, groups={group_overlap}")

    split_class_counts = {}
    for split_name in SPLIT_NAMES:
        split_class_counts[split_name] = {
            cls: int(np.sum(y[indices[split_name]] == cls)) for cls in CLASS_NAMES
        }

    data = {
        "X": X,
        "y": y,
        "paths": paths,
        "splits": splits,
        "groups": groups,
        "indices": indices,
        "train": {
            "indices": indices["train"],
            "X": X[indices["train"]],
            "y": y[indices["train"]],
            "paths": paths[indices["train"]],
        },
        "validation": {
            "indices": indices["validation"],
            "X": X[indices["validation"]],
            "y": y[indices["validation"]],
            "paths": paths[indices["validation"]],
        },
        "test": {
            "indices": indices["test"],
            "X": X[indices["test"]],
            "y": y[indices["test"]],
            "paths": paths[indices["test"]],
        },
    }

    check = {
        "features_npz": relative_posix(FEATURES_NPZ),
        "features_sha256": sha256_file(FEATURES_NPZ),
        "feature_config_hash": feature_config_hash,
        "labels_csv": relative_posix(LABELS_CSV),
        "labels_sha256": labels_sha,
        "splits_json": relative_posix(SPLITS_JSON),
        "n_videos": int(len(y)),
        "n_features": int(X.shape[1]),
        "all_features_finite": bool(np.isfinite(X).all()),
        "paths_unique": bool(len(set(paths)) == len(paths)),
        "labels_match_labels_csv": True,
        "splits_match_splits_json": True,
        "groups_match_labels_csv": True,
        "class_counts": {cls: int(np.sum(y == cls)) for cls in CLASS_NAMES},
        "split_counts": {name: int(len(indices[name])) for name in SPLIT_NAMES},
        "split_class_counts": split_class_counts,
        "path_overlap": overlap,
        "group_overlap": group_overlap,
        "test_set_locked": True,
        "test_rows_used_for_training_or_selection": 0,
        "verified_utc": utc_now(),
    }
    data["check"] = check
    return data


def build_candidates(seed: int) -> list[dict]:
    specs = []
    for c in (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0):
        specs.append(
            {
                "name": f"logreg_c{c:g}",
                "family": "logistic_regression",
                "C": c,
                "class_weight": None,
                "solver": "lbfgs",
                "max_iter": 5000,
            }
        )
    for c in (0.001, 0.01, 0.1):
        specs.append(
            {
                "name": f"logreg_balanced_c{c:g}",
                "family": "logistic_regression",
                "C": c,
                "class_weight": "balanced",
                "solver": "lbfgs",
                "max_iter": 5000,
            }
        )
    for c in (0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0):
        specs.append(
            {
                "name": f"linsvc_c{c:g}",
                "family": "linear_svm",
                "C": c,
                "class_weight": None,
                "dual": "auto",
                "tol": 0.0001,
                "max_iter": 50000,
            }
        )

    candidates = []
    for order, spec in enumerate(specs):
        if spec["family"] == "logistic_regression":
            estimator = LogisticRegression(
                C=spec["C"],
                class_weight=spec["class_weight"],
                solver=spec["solver"],
                max_iter=spec["max_iter"],
                random_state=seed,
            )
            score_type = "predict_proba"
        else:
            estimator = LinearSVC(
                C=spec["C"],
                class_weight=spec["class_weight"],
                dual=spec["dual"],
                tol=spec["tol"],
                max_iter=spec["max_iter"],
                random_state=seed,
            )
            score_type = "decision_function"

        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", estimator),
            ]
        )
        candidate = dict(spec)
        candidate["order"] = order
        candidate["score_type"] = score_type
        candidate["pipeline"] = pipeline
        candidates.append(candidate)
    return candidates


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = list(CLASS_NAMES)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    tn, fp, fn, tp = (int(value) for value in cm.ravel())

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    p_class, r_class, f_class, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    per_class = {}
    for index, cls in enumerate(labels):
        per_class[cls] = {
            "precision": float(p_class[index]),
            "recall": float(r_class[index]),
            "f1": float(f_class[index]),
            "support": int(support[index]),
            "classification_report": {
                key: report[cls][key]
                for key in ("precision", "recall", "f1-score", "support")
            },
        }

    false_positive_rate = fp / (fp + tn) if (fp + tn) else 0.0
    false_negative_rate = fn / (fn + tp) if (fn + tp) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "confusion_matrix": cm.tolist(),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "false_positive_rate": float(false_positive_rate),
        "false_negative_rate": float(false_negative_rate),
        "specificity": float(specificity),
        "per_class": per_class,
    }


def candidate_scores(pipeline: Pipeline, X: np.ndarray, score_type: str) -> np.ndarray:
    if score_type == "predict_proba":
        return np.asarray(pipeline.predict_proba(X)[:, 1], dtype=float)
    return np.asarray(pipeline.decision_function(X), dtype=float)


def fit_and_evaluate(candidate: dict, data: dict) -> tuple[dict, Pipeline, np.ndarray, np.ndarray]:
    train = data["train"]
    validation = data["validation"]
    pipeline = candidate["pipeline"]

    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.fit(train["X"], train["y"])
        fit_seconds = time.perf_counter() - start
        y_pred = pipeline.predict(validation["X"])
        scores = candidate_scores(pipeline, validation["X"], candidate["score_type"])

    warning_messages = sorted({str(item.message) for item in caught})
    metrics = compute_metrics(validation["y"], y_pred)
    result = {
        "name": candidate["name"],
        "order": candidate["order"],
        "family": candidate["family"],
        "score_type": candidate["score_type"],
        "params": {
            key: candidate[key]
            for key in (
                "C",
                "class_weight",
                "solver",
                "max_iter",
                "dual",
                "tol",
            )
            if key in candidate
        },
        "fit_seconds": round(float(fit_seconds), 4),
        "warnings": warning_messages,
        "metrics": metrics,
    }
    return result, pipeline, np.asarray(y_pred), scores


def selection_key(result: dict) -> tuple[float, float, float, int]:
    metrics = result["metrics"]
    return (
        round(metrics["f1_macro"], 12),
        -round(metrics["false_positive_rate"], 12),
        round(metrics["balanced_accuracy"], 12),
        -result["order"],
    )


def select_best(results: list[dict]) -> tuple[dict, dict]:
    best = max(results, key=selection_key)
    for result in results:
        result["selected"] = result["name"] == best["name"]
    selection = {
        "primary_metric": "validation macro F1",
        "tie_breakers": [
            "lower false-positive rate (Normal predicted as Shoplifting)",
            "higher balanced accuracy",
            "earlier candidate order",
        ],
        "selected_candidate": best["name"],
        "selected_order": best["order"],
        "selected_metrics": best["metrics"],
        "test_set_used": False,
        "rationale": (
            "Macro F1 balances precision and recall across both classes. The "
            "false-positive rate tie-breaker reflects the operational cost of "
            "flagging normal behaviour as shoplifting. Selection used only the "
            "114-video validation split; no test metric was computed."
        ),
    }
    return best, selection


def flatten_result(result: dict) -> dict:
    metrics = result["metrics"]
    return {
        "candidate": result["name"],
        "family": result["family"],
        "score_type": result["score_type"],
        "C": result["params"].get("C"),
        "class_weight": result["params"].get("class_weight"),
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
        "fit_seconds": result["fit_seconds"],
        "selected": result["selected"],
    }


def per_class_rows(results: list[dict]) -> list[dict]:
    rows = []
    for result in results:
        for cls in CLASS_NAMES:
            metrics = result["metrics"]["per_class"][cls]
            rows.append(
                {
                    "candidate": result["name"],
                    "class": cls,
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "support": metrics["support"],
                    "selected": result["selected"],
                }
            )
    return rows


def save_confusion_grid(results: list[dict], path: Path) -> None:
    columns = 3
    rows = math.ceil(len(results) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(13.5, 4.0 * rows))
    axes = np.asarray(axes).reshape(-1)

    for ax, result in zip(axes, results):
        matrix = np.asarray(result["metrics"]["confusion_matrix"])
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
                    fontsize=12,
                    color="white" if value > threshold else "black",
                )
        ax.set_xticks([0, 1], labels=CLASS_NAMES, rotation=20)
        ax.set_yticks([0, 1], labels=CLASS_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(
            f"{result['name']}\nmacro F1={result['metrics']['f1_macro']:.4f}",
            fontsize=9,
        )

    for ax in axes[len(results) :]:
        ax.axis("off")

    fig.suptitle("Validation confusion matrices (test set locked)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown_metric_table(results: list[dict]) -> str:
    lines = [
        "| Candidate | Family | C | Class weight | Accuracy | Balanced acc. | Macro P | Macro R | Macro F1 | FPR | FNR |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        metrics = result["metrics"]
        class_weight = result["params"].get("class_weight") or "none"
        marker = " **selected**" if result["selected"] else ""
        lines.append(
            "| "
            f"`{result['name']}`{marker} | {result['family']} | {result['params'].get('C')} | "
            f"{class_weight} | {metrics['accuracy']:.4f} | {metrics['balanced_accuracy']:.4f} | "
            f"{metrics['precision_macro']:.4f} | {metrics['recall_macro']:.4f} | "
            f"{metrics['f1_macro']:.4f} | {metrics['false_positive_rate']:.4f} | "
            f"{metrics['false_negative_rate']:.4f} |"
        )
    return "\n".join(lines)


def markdown_per_class_table(results: list[dict]) -> str:
    lines = [
        "| Candidate | Normal P | Normal R | Normal F1 | Shoplifting P | Shoplifting R | Shoplifting F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        normal = result["metrics"]["per_class"]["Normal"]
        shoplifting = result["metrics"]["per_class"]["Shoplifting"]
        marker = " **selected**" if result["selected"] else ""
        lines.append(
            "| "
            f"`{result['name']}`{marker} | {normal['precision']:.4f} | {normal['recall']:.4f} | "
            f"{normal['f1']:.4f} | {shoplifting['precision']:.4f} | "
            f"{shoplifting['recall']:.4f} | {shoplifting['f1']:.4f} |"
        )
    return "\n".join(lines)


def markdown_confusion_table(results: list[dict]) -> str:
    lines = [
        "| Candidate | TN | FP | FN | TP |",
        "|---|---:|---:|---:|---:|",
    ]
    for result in results:
        metrics = result["metrics"]
        lines.append(
            "| "
            f"`{result['name']}` | {metrics['true_negative']} | {metrics['false_positive']} | "
            f"{metrics['false_negative']} | {metrics['true_positive']} |"
        )
    return "\n".join(lines)


def write_validation_report(
    data: dict,
    results: list[dict],
    selection: dict,
    best: dict,
    model_version: str,
    versions: dict,
    path: Path,
) -> None:
    check = data["check"]
    selected_metrics = best["metrics"]
    normal = selected_metrics["per_class"]["Normal"]
    shoplifting = selected_metrics["per_class"]["Shoplifting"]
    balanced_results = [
        result for result in results if result["params"].get("class_weight") == "balanced"
    ]
    balanced_alternative = (
        max(balanced_results, key=selection_key) if balanced_results else best
    )
    alternative_metrics = balanced_alternative["metrics"]

    lines = [
        "# Phase 4 validation report",
        "",
        f"Generated: `{utc_now()}`",
        "",
        "## Scope",
        "",
        "This report contains **validation-only** results. The test split was "
        "loaded only for integrity checks and was not passed to any scaler, "
        "classifier, metric, or selection rule.",
        "",
        "## Candidate grid",
        "",
        "Every candidate is a scikit-learn `Pipeline` with `StandardScaler` "
        "fitted on the training split only, followed by one linear classifier.",
        "",
        "- Logistic Regression (L2, lbfgs, unweighted): C = 0.0001, 0.001, 0.01, 0.1, 1, 10",
        "- Logistic Regression (L2, lbfgs, `class_weight=balanced`): C = 0.001, 0.01, 0.1",
        "- LinearSVC (L2, unweighted): C = 0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10",
        "",
        "The grid spans strong to weak regularisation. All other estimator "
        "settings are recorded in `validation_results.json`.",
        "",
        "## Training data checks",
        "",
        f"- Videos: **{check['n_videos']}**; features: **{check['n_features']}**",
        f"- Class counts: Normal **{check['class_counts']['Normal']}**, Shoplifting **{check['class_counts']['Shoplifting']}**",
        f"- Train / validation / test: **{check['split_counts']['train']} / {check['split_counts']['validation']} / {check['split_counts']['test']}**",
        f"- Features finite: **{check['all_features_finite']}**",
        f"- Paths unique: **{check['paths_unique']}**",
        f"- Path overlap: `{check['path_overlap']}`",
        f"- Group overlap: `{check['group_overlap']}`",
        f"- Feature config hash: `{check['feature_config_hash']}`",
        f"- labels.csv SHA256: `{check['labels_sha256']}`",
        f"- features.npz SHA256: `{check['features_sha256']}`",
        "- Test set locked: **True**; test rows used for training or selection: **0**",
        "",
        "## Candidate comparison",
        "",
        markdown_metric_table(results),
        "",
        "FPR is `FP / (FP + TN)` with Shoplifting as the positive class; FNR is "
        "`FN / (FN + TP)`.",
        "",
        "## Class-specific metrics",
        "",
        markdown_per_class_table(results),
        "",
        "## Confusion matrices",
        "",
        markdown_confusion_table(results),
        "",
        f"![Validation confusion matrices]({VALIDATION_CONFUSION_PNG.name})",
        "",
        "## Selected model",
        "",
        f"- **Candidate:** `{best['name']}`",
        f"- **Model version:** `{model_version}`",
        f"- **Family:** {best['family']}",
        f"- **Score type:** `{best['score_type']}`",
        f"- **Hyperparameters:** `{json.dumps(best['params'], sort_keys=True)}`",
        f"- **Validation accuracy:** {selected_metrics['accuracy']:.4f}",
        f"- **Validation balanced accuracy:** {selected_metrics['balanced_accuracy']:.4f}",
        f"- **Validation macro precision:** {selected_metrics['precision_macro']:.4f}",
        f"- **Validation macro recall:** {selected_metrics['recall_macro']:.4f}",
        f"- **Validation macro F1:** {selected_metrics['f1_macro']:.4f}",
        f"- **Validation weighted F1:** {selected_metrics['f1_weighted']:.4f}",
        f"- **Confusion matrix (TN, FP, FN, TP):** "
        f"{selected_metrics['true_negative']}, {selected_metrics['false_positive']}, "
        f"{selected_metrics['false_negative']}, {selected_metrics['true_positive']}",
        f"- **Normal:** precision {normal['precision']:.4f}, recall {normal['recall']:.4f}, F1 {normal['f1']:.4f}, support {normal['support']}",
        f"- **Shoplifting:** precision {shoplifting['precision']:.4f}, recall {shoplifting['recall']:.4f}, F1 {shoplifting['f1']:.4f}, support {shoplifting['support']}",
        "",
        "## Selection rationale",
        "",
        selection["rationale"],
        "",
        "The ranking key was `(macro F1, -FPR, balanced accuracy, -candidate order)`, "
        "evaluated on the validation split only.",
        "",
        "## Trade-offs",
        "",
        "- Macro F1 treats both classes equally, so a model cannot win merely by favouring the majority class.",
        "- The FPR tie-breaker penalises false alarms on normal clips, which matter for a shoplifting alerting system.",
        "- The `balanced` Logistic Regression variants reweight classes; they can raise Normal recall but may lower Normal precision.",
        "- Strong regularisation (small `C`) can underfit; weak regularisation (large `C`) can exploit noise in the 1024-d features.",
        "- Logistic Regression produces probability-like scores; LinearSVC produces margins. Neither is calibrated here.",
        "",
        "### Selected-model trade-off",
        "",
        f"`{best['name']}` has the best validation macro F1 "
        f"({selected_metrics['f1_macro']:.4f}) and a relatively low FPR "
        f"({selected_metrics['false_positive_rate']:.4f}), but it misses "
        f"{selected_metrics['false_negative']} of "
        f"{selected_metrics['false_negative'] + selected_metrics['true_positive']} "
        f"Shoplifting clips (FNR {selected_metrics['false_negative_rate']:.4f}). "
        f"`{balanced_alternative['name']}` is a plausible alternative when "
        "missed Shoplifting is weighted more heavily: it has FNR "
        f"{alternative_metrics['false_negative_rate']:.4f}, FPR "
        f"{alternative_metrics['false_positive_rate']:.4f}, and macro F1 "
        f"{alternative_metrics['f1_macro']:.4f}. This trade-off should be "
        "decided with stakeholder costs, not by the test set.",
        "",
        "## Reproducibility",
        "",
        f"- Random seed: **{RANDOM_SEED}**",
        f"- Package versions: `{json.dumps(versions, sort_keys=True)}`",
        f"- Feature config hash: `{check['feature_config_hash']}`",
        "- Pipeline: `StandardScaler` followed by the selected classifier; the scaler was fitted on the training split only.",
        "",
        "## Caveats",
        "",
    ]
    lines.extend(f"- {caveat}" for caveat in CAVEATS)
    lines.extend(
        [
            "",
            "## Generated files",
            "",
            f"- `{relative_posix(MODEL_PIPELINE)}`",
            f"- `{relative_posix(MODEL_METADATA)}`",
            f"- `{relative_posix(TRAINING_DATA_CHECK_JSON)}`",
            f"- `{relative_posix(VALIDATION_RESULTS_JSON)}`",
            f"- `{relative_posix(VALIDATION_RESULTS_CSV)}`",
            f"- `{relative_posix(VALIDATION_PER_CLASS_CSV)}`",
            f"- `{relative_posix(VALIDATION_PREDICTIONS_CSV)}`",
            f"- `{relative_posix(VALIDATION_CONFUSION_PNG)}`",
            f"- `{relative_posix(VALIDATION_REPORT_MD)}`",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    started = time.perf_counter()
    data = load_authoritative_data()
    check = data["check"]

    print("Training data verification")
    print(f"  Videos: {check['n_videos']}")
    print(f"  Train/validation/test: {check['split_counts']}")
    print(f"  Feature config hash: {check['feature_config_hash']}")
    print(f"  Path/group overlap: {check['path_overlap']} / {check['group_overlap']}")
    print("  Test set locked; no test rows used")

    candidates = build_candidates(RANDOM_SEED)
    results = []
    pipelines = {}
    predictions = {}
    scores = {}

    print(f"\nFitting {len(candidates)} candidates on the training split only")
    for candidate in candidates:
        result, pipeline, y_pred, y_score = fit_and_evaluate(candidate, data)
        results.append(result)
        pipelines[result["name"]] = pipeline
        predictions[result["name"]] = y_pred
        scores[result["name"]] = y_score
        metrics = result["metrics"]
        print(
            f"  {result['name']:<24} "
            f"acc={metrics['accuracy']:.4f} "
            f"macroF1={metrics['f1_macro']:.4f} "
            f"FPR={metrics['false_positive_rate']:.4f} "
            f"FNR={metrics['false_negative_rate']:.4f}"
        )
        for message in result["warnings"]:
            print(f"    warning: {message}")

    best, selection = select_best(results)
    best_pipeline = pipelines[best["name"]]
    best_predictions = predictions[best["name"]]
    best_scores = scores[best["name"]]
    versions = package_versions()
    model_version = (
        f"baseline-{best['name'].replace('.', 'p')}-"
        f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )

    MODEL_PIPELINE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PIPELINE)
    model_sha = sha256_file(MODEL_PIPELINE)

    metadata = {
        "phase": 4,
        "model_version": model_version,
        "created_utc": utc_now(),
        "selected_candidate": best["name"],
        "selection": selection,
        "pipeline_file": relative_posix(MODEL_PIPELINE),
        "pipeline_sha256": model_sha,
        "pipeline_steps": ["scaler:StandardScaler", f"classifier:{best['family']}"],
        "pipeline_classes": [str(value) for value in best_pipeline.classes_],
        "hyperparameters": best["params"],
        "score_type": best["score_type"],
        "validation_metrics": best["metrics"],
        "training": {
            "n_train": int(len(data["train"]["indices"])),
            "n_validation": int(len(data["validation"]["indices"])),
            "n_test_not_used": int(len(data["test"]["indices"])),
            "train_class_counts": check["split_class_counts"]["train"],
            "validation_class_counts": check["split_class_counts"]["validation"],
        },
        "feature": {
            "features_npz": check["features_npz"],
            "features_sha256": check["features_sha256"],
            "feature_config_hash": check["feature_config_hash"],
            "feature_dim": check["n_features"],
        },
        "labels_sha256": check["labels_sha256"],
        "random_seed": RANDOM_SEED,
        "package_versions": versions,
        "test_set_locked": True,
        "test_set_used_for_selection": False,
        "test_metrics_computed": False,
        "selection_used_validation_only": True,
        "warnings": CAVEATS,
    }

    with MODEL_METADATA.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, default=json_default)

    with TRAINING_DATA_CHECK_JSON.open("w", encoding="utf-8") as handle:
        json.dump(check, handle, indent=2, default=json_default)

    validation_payload = {
        "phase": 4,
        "created_utc": utc_now(),
        "model_version": model_version,
        "selection": selection,
        "data_check": check,
        "candidate_count": len(results),
        "random_seed": RANDOM_SEED,
        "package_versions": versions,
        "test_set_locked": True,
        "test_metrics_computed": False,
        "candidates": results,
        "caveats": CAVEATS,
    }
    with VALIDATION_RESULTS_JSON.open("w", encoding="utf-8") as handle:
        json.dump(validation_payload, handle, indent=2, default=json_default)

    results_frame = pd.DataFrame([flatten_result(result) for result in results])
    results_frame.to_csv(VALIDATION_RESULTS_CSV, index=False)
    pd.DataFrame(per_class_rows(results)).to_csv(VALIDATION_PER_CLASS_CSV, index=False)

    selected_predictions = pd.DataFrame(
        {
            "video_path": data["validation"]["paths"],
            "true_label": data["validation"]["y"],
            "predicted_label": best_predictions,
            "score": best_scores,
        }
    )
    selected_predictions.to_csv(VALIDATION_PREDICTIONS_CSV, index=False)

    save_confusion_grid(results, VALIDATION_CONFUSION_PNG)
    write_validation_report(
        data,
        results,
        selection,
        best,
        model_version,
        versions,
        VALIDATION_REPORT_MD,
    )

    print("\nSelected candidate")
    print(f"  Name: {best['name']}")
    print(f"  Model version: {model_version}")
    print(f"  Accuracy: {best['metrics']['accuracy']:.4f}")
    print(f"  Balanced accuracy: {best['metrics']['balanced_accuracy']:.4f}")
    print(f"  Macro F1: {best['metrics']['f1_macro']:.4f}")
    print(f"  Confusion matrix: {best['metrics']['confusion_matrix']}")
    print(f"  Model file: {MODEL_PIPELINE}")
    print(f"  Metadata: {MODEL_METADATA}")
    print(f"  Validation report: {VALIDATION_REPORT_MD}")
    print(f"Elapsed: {time.perf_counter() - started:.1f} seconds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
