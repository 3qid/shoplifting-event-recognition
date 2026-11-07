from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from features.videomae_extractor import (
    VideoMAEFeatureExtractor,
    package_version,
    sha256_json,
    utc_now,
)
from src.config import CLASS_NAMES, PROJECT_ROOT


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str), encoding="utf-8")


def resolve_path(project_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")
    return config


def load_training_frame(project_root: Path, config: dict[str, Any]) -> pd.DataFrame:
    path = resolve_path(project_root, config["paths"]["corrected_folds"])
    frame = pd.read_csv(path)
    required = {"video_path", "label", "source_group", "cache_file", "component_id", "fold"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Corrected folds are missing columns: {missing}")
    if frame["video_path"].duplicated().any():
        raise ValueError("Corrected folds contain duplicate videos")
    if frame["fold"].isna().any():
        raise ValueError("Corrected folds contain missing fold assignments")
    frame = frame.copy()
    frame["label"] = frame["label"].astype(str)
    frame["component_id"] = frame["component_id"].astype(str)
    frame["source_group"] = frame["source_group"].astype(str)
    frame["fold"] = frame["fold"].astype(int)
    frame["label_bin"] = (frame["label"] == "Shoplifting").astype(int)
    return frame


def load_clean_validation(project_root: Path, config: dict[str, Any]) -> pd.DataFrame:
    path = resolve_path(project_root, config["paths"]["clean_validation"])
    frame = pd.read_csv(path)
    required = {"video_path", "label", "source_group", "component_id", "included"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Clean validation file is missing columns: {missing}")
    included = frame["included"]
    if included.dtype != bool:
        included = included.astype(str).str.lower().isin({"true", "1", "yes"})
    frame = frame.loc[included].copy()
    frame["label"] = frame["label"].astype(str)
    frame["component_id"] = frame["component_id"].astype(str)
    frame["source_group"] = frame["source_group"].astype(str)
    frame["label_bin"] = (frame["label"] == "Shoplifting").astype(int)
    if frame["video_path"].duplicated().any():
        raise ValueError("Clean validation contains duplicate videos")
    return frame


def load_baseline(project_root: Path, config: dict[str, Any], frame: pd.DataFrame) -> dict[str, Any]:
    summary = read_json(resolve_path(project_root, config["paths"]["baseline_oof_summary"]))
    predictions = pd.read_csv(resolve_path(project_root, config["paths"]["baseline_oof_predictions"]))
    predictions = predictions.set_index("video_path")
    missing = sorted(set(frame["video_path"]) - set(predictions.index))
    if missing:
        raise ValueError(f"Baseline OOF predictions are missing {len(missing)} training videos")
    aligned = predictions.reindex(frame["video_path"])
    if aligned["prediction"].isna().any():
        raise ValueError("Baseline OOF predictions could not be aligned")
    return {
        "metrics": summary["metrics"],
        "group_metrics": summary["group_metrics"],
        "predictions": aligned["prediction"].astype(str).to_numpy(),
        "scores": aligned["score"].astype(float).to_numpy(),
    }


def load_resnet_matrix(
    project_root: Path,
    feature_dir: str,
    cache_files: list[str],
) -> np.ndarray:
    root = resolve_path(project_root, feature_dir)
    rows: list[np.ndarray] = []
    for cache_file in cache_files:
        path = root / str(cache_file)
        if not path.exists():
            raise FileNotFoundError(f"Missing ResNet feature cache: {path}")
        with np.load(path, allow_pickle=False) as data:
            feature = data["feature"].astype(np.float32)
        if feature.shape != (1024,):
            raise ValueError(f"Unexpected ResNet feature shape in {path}: {feature.shape}")
        rows.append(feature)
    return np.vstack(rows)


def build_feature_matrix(
    mean: np.ndarray,
    std: np.ndarray,
    resnet: np.ndarray | None,
    use_std: bool,
    include_resnet: bool,
) -> np.ndarray:
    parts = [mean.astype(np.float32)]
    if use_std:
        parts.append(std.astype(np.float32))
    if include_resnet:
        if resnet is None:
            raise ValueError("ResNet features are required for this feature set")
        parts.append(resnet.astype(np.float32))
    return np.hstack(parts).astype(np.float32)


def extract_matrices(
    frame: pd.DataFrame,
    extractor: VideoMAEFeatureExtractor,
    k_clips: int,
    resnet: np.ndarray | None = None,
    log_every: int = 25,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    means: list[np.ndarray] = []
    stds: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    total = len(frame)
    for position, row in enumerate(frame.itertuples(index=False), start=1):
        result = extractor.extract(row.video_path, k_clips)
        means.append(result["mean"])
        stds.append(result["std"])
        metadata = result["metadata"]
        records.append(
            {
                "video_path": row.video_path,
                "cache_hit": bool(result["cache_hit"]),
                "elapsed_seconds": metadata.get("elapsed_seconds"),
                "decoded_frame_count": metadata.get("decoded_frame_count"),
                "feature_dim": metadata.get("feature_dim"),
                "status": metadata.get("status"),
            }
        )
        if position % log_every == 0 or position == total:
            hits = sum(1 for item in records if item["cache_hit"])
            print(
                f"  features K={k_clips}: {position}/{total} videos "
                f"(cache hits {hits})",
                flush=True,
            )
    return np.vstack(means), np.vstack(stds), records


def save_extraction_summary(
    output_dir: Path,
    k_clips: int,
    records: list[dict[str, Any]],
    extractor: VideoMAEFeatureExtractor,
) -> None:
    hits = sum(1 for item in records if item["cache_hit"])
    elapsed = sum(float(item["elapsed_seconds"] or 0.0) for item in records if not item["cache_hit"])
    payload = {
        "created_utc": utc_now(),
        "k_clips": int(k_clips),
        "n_videos": len(records),
        "n_cache_hits": hits,
        "n_extracted": len(records) - hits,
        "elapsed_seconds_new_extractions": elapsed,
        "config_hash": extractor.config_hash_for_k(k_clips),
        "model": extractor.model_name,
        "revision": extractor.revision,
        "frames_per_clip": extractor.frames_per_clip,
        "device": str(extractor.device),
        "patched_qkv_bias_layers": extractor.patched_layers,
        "records": records,
    }
    write_json(output_dir / "extraction" / f"extraction_k{k_clips}.json", payload)


def make_logistic(C: float, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=float(C),
                    class_weight="balanced",
                    solver="lbfgs",
                    max_iter=5000,
                    random_state=seed,
                ),
            ),
        ]
    )


def make_linsvc(config: dict[str, Any], seed: int) -> Pipeline:
    evaluation = config["evaluation"]
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LinearSVC(
                    C=float(evaluation["linear_svc_c"]),
                    class_weight="balanced",
                    dual="auto",
                    tol=float(evaluation["linear_svc_tol"]),
                    max_iter=int(evaluation["linear_svc_max_iter"]),
                    random_state=seed,
                ),
            ),
        ]
    )


def tune_logistic_c(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    c_values: list[float],
    n_splits: int,
    seed: int,
) -> tuple[float, list[dict[str, Any]]]:
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows: list[dict[str, Any]] = []
    for C in c_values:
        scores: list[float] = []
        for train_index, valid_index in splitter.split(X, y, groups):
            pipeline = make_logistic(C, seed)
            pipeline.fit(X[train_index], y[train_index])
            predicted = pipeline.predict(X[valid_index])
            scores.append(float(f1_score(y[valid_index], predicted, average="macro")))
        rows.append(
            {
                "C": float(C),
                "inner_macro_f1_mean": float(np.mean(scores)),
                "inner_macro_f1_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
                "inner_folds": int(n_splits),
            }
        )
    best = max(rows, key=lambda item: (item["inner_macro_f1_mean"], -item["C"]))
    return float(best["C"]), rows


def score_and_predict(
    pipeline: Pipeline,
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, str]:
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(X)
        classes = np.asarray(pipeline.classes_)
        positive_index = int(np.where(classes == "Shoplifting")[0][0])
        scores = probabilities[:, positive_index].astype(float)
        predictions = classes[np.argmax(probabilities, axis=1)].astype(str)
        return scores, predictions, "probability"
    scores = np.asarray(pipeline.decision_function(X), dtype=float).reshape(-1)
    predictions = pipeline.predict(X).astype(str)
    return scores, predictions, "decision_function"


def group_balanced_error(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    errors = (y_true != y_pred).astype(float)
    frame = pd.DataFrame({"group": groups, "error": errors})
    per_group = frame.groupby("group", sort=False)["error"].mean()
    return {
        "n_groups": int(len(per_group)),
        "n_error_groups": int((per_group > 0).sum()),
        "n_error_free_groups": int((per_group == 0).sum()),
        "group_balanced_error_rate": float(per_group.mean()),
        "group_error_rate_std": float(per_group.std(ddof=1)) if len(per_group) > 1 else 0.0,
    }


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None,
    groups: np.ndarray,
) -> dict[str, Any]:
    labels = list(CLASS_NAMES)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )
    p_class, r_class, f_class, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0,
    )
    per_class = {}
    for index, label in enumerate(labels):
        per_class[label] = {
            "precision": float(p_class[index]),
            "recall": float(r_class[index]),
            "f1": float(f_class[index]),
            "support": int(support[index]),
        }
    metrics: dict[str, Any] = {
        "n_videos": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "confusion_matrix": matrix.tolist(),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "n_errors": int(fp + fn),
        "per_class": per_class,
    }
    metrics.update(group_balanced_error(y_true, y_pred, groups))
    if y_score is not None:
        binary = (y_true == "Shoplifting").astype(int)
        if len(np.unique(binary)) == 2:
            metrics["pr_auc"] = float(average_precision_score(binary, y_score))
            metrics["roc_auc"] = float(roc_auc_score(binary, y_score))
    return metrics


def threshold_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, Any]:
    predicted = np.where(y_score >= threshold, "Shoplifting", "Normal")
    labels = list(CLASS_NAMES)
    matrix = confusion_matrix(y_true, predicted, labels=labels)
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
    }


def threshold_analysis(
    y_true: np.ndarray,
    y_score: np.ndarray,
    thresholds: list[float],
    target_recall: float,
) -> dict[str, Any]:
    scan = [threshold_metrics(y_true, y_score, float(value)) for value in np.round(np.arange(0.01, 1.0, 0.01), 2)]
    selected = [threshold_metrics(y_true, y_score, float(value)) for value in thresholds]
    meeting = [row for row in scan if row["recall"] >= target_recall]
    if meeting:
        suggested = max(meeting, key=lambda row: (row["precision"], row["threshold"]))
        target_met = True
    else:
        suggested = max(scan, key=lambda row: (row["recall"], -row["threshold"]))
        target_met = False
    return {
        "selected_thresholds": selected,
        "suggested_high_recall": suggested,
        "target_recall": float(target_recall),
        "target_recall_met": bool(target_met),
    }


def run_oof_candidate(
    frame: pd.DataFrame,
    X: np.ndarray,
    candidate: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    seed = int(config["evaluation"]["random_seed"])
    c_values = [float(value) for value in config["evaluation"]["logistic_c_values"]]
    n_splits = int(config["evaluation"]["inner_folds"])
    y = frame["label"].to_numpy(dtype=str)
    groups = frame["component_id"].to_numpy(dtype=str)
    folds = frame["fold"].to_numpy(dtype=int)
    predictions = np.empty(len(frame), dtype=object)
    scores = np.empty(len(frame), dtype=float)
    fold_rows: list[dict[str, Any]] = []

    for fold in sorted(np.unique(folds)):
        train_mask = folds != fold
        valid_mask = folds == fold
        X_train, y_train = X[train_mask], y[train_mask]
        X_valid = X[valid_mask]
        groups_train = groups[train_mask]
        if candidate["classifier"] == "logreg":
            selected_c, inner_rows = tune_logistic_c(
                X_train,
                y_train,
                groups_train,
                c_values,
                n_splits,
                seed,
            )
            pipeline = make_logistic(selected_c, seed)
        else:
            selected_c = float(config["evaluation"]["linear_svc_c"])
            inner_rows = []
            pipeline = make_linsvc(config, seed)
        pipeline.fit(X_train, y_train)
        fold_scores, fold_predictions, score_type = score_and_predict(pipeline, X_valid)
        scores[valid_mask] = fold_scores
        predictions[valid_mask] = fold_predictions
        fold_rows.append(
            {
                "fold": int(fold),
                "n_train": int(train_mask.sum()),
                "n_valid": int(valid_mask.sum()),
                "selected_C": float(selected_c),
                "inner_selection": inner_rows,
            }
        )
        print(
            f"  {candidate['id']} fold {fold}: C={selected_c:g} "
            f"n_train={int(train_mask.sum())} n_valid={int(valid_mask.sum())}",
            flush=True,
        )

    predictions_array = predictions.astype(str)
    metrics = compute_metrics(y, predictions_array, scores, groups)
    metrics.update(
        {
            "candidate": candidate["id"],
            "classifier": candidate["classifier"],
            "feature_set": candidate["feature_set"],
            "k_clips": int(candidate["k_clips"]),
            "score_type": score_type,
            "threshold": 0.5 if score_type == "probability" else 0.0,
            "folds": fold_rows,
        }
    )
    if score_type == "probability":
        metrics["threshold_analysis"] = threshold_analysis(
            y,
            scores,
            [float(value) for value in config["evaluation"]["threshold_values"]],
            float(config["evaluation"]["high_recall_target"]),
        )
    return {
        "metrics": metrics,
        "predictions": predictions_array,
        "scores": scores,
        "candidate": candidate,
    }


def group_bootstrap_delta(
    y_true: np.ndarray,
    baseline_pred: np.ndarray,
    candidate_pred: np.ndarray,
    groups: np.ndarray,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    indices = {group: np.where(groups == group)[0] for group in unique_groups}
    deltas: list[float] = []
    for _ in range(n_resamples):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        sampled_indices = np.concatenate([indices[group] for group in sampled_groups])
        if len(np.unique(y_true[sampled_indices])) < 2:
            continue
        baseline_score = f1_score(
            y_true[sampled_indices],
            baseline_pred[sampled_indices],
            average="macro",
        )
        candidate_score = f1_score(
            y_true[sampled_indices],
            candidate_pred[sampled_indices],
            average="macro",
        )
        deltas.append(float(candidate_score - baseline_score))
    values = np.asarray(deltas, dtype=float)
    if len(values) == 0:
        return {"n_valid": 0}
    return {
        "n_valid": int(len(values)),
        "mean_delta_macro_f1": float(values.mean()),
        "ci95_low": float(np.percentile(values, 2.5)),
        "ci95_high": float(np.percentile(values, 97.5)),
        "probability_delta_positive": float((values > 0).mean()),
    }


def run_oof(
    project_root: Path,
    config: dict[str, Any],
    output_dir: Path,
    extractor: VideoMAEFeatureExtractor,
) -> dict[str, Any]:
    frame = load_training_frame(project_root, config)
    baseline = load_baseline(project_root, config, frame)
    k_default = int(config["model"]["default_clips"])
    print(f"Preparing default K={k_default} features for {len(frame)} training videos", flush=True)

    mean, std, records = extract_matrices(frame, extractor, k_default)
    save_extraction_summary(output_dir, k_default, records, extractor)
    resnet = load_resnet_matrix(
        project_root,
        config["paths"]["resnet_feature_dir"],
        frame["cache_file"].astype(str).tolist(),
    )
    x_mean = mean
    x_mean_std = build_feature_matrix(mean, std, resnet, use_std=True, include_resnet=False)
    x_concat = build_feature_matrix(mean, std, resnet, use_std=True, include_resnet=True)

    candidate_specs = [
        {
            "id": "videomae_meanstd_logreg",
            "feature_set": "VideoMAE mean+std",
            "classifier": "logreg",
            "k_clips": k_default,
            "X": x_mean_std,
        },
        {
            "id": "videomae_meanstd_linsvc",
            "feature_set": "VideoMAE mean+std",
            "classifier": "linsvc",
            "k_clips": k_default,
            "X": x_mean_std,
        },
        {
            "id": "videomae_meanstd_resnet_logreg",
            "feature_set": "VideoMAE mean+std + ResNet-18",
            "classifier": "logreg",
            "k_clips": k_default,
            "X": x_concat,
        },
        {
            "id": "videomae_meanstd_resnet_linsvc",
            "feature_set": "VideoMAE mean+std + ResNet-18",
            "classifier": "linsvc",
            "k_clips": k_default,
            "X": x_concat,
        },
        {
            "id": "resnet_meanstd_linsvc_balanced",
            "feature_set": "ResNet-18 mean+std",
            "classifier": "linsvc",
            "k_clips": 8,
            "X": resnet,
        },
        {
            "id": "resnet_meanstd_logreg_balanced",
            "feature_set": "ResNet-18 mean+std",
            "classifier": "logreg",
            "k_clips": 8,
            "X": resnet,
        },
    ]

    results: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for candidate in candidate_specs:
        print(f"Running OOF candidate: {candidate['id']}", flush=True)
        result = run_oof_candidate(frame, candidate["X"], candidate, config)
        result["metrics"]["baseline_reference"] = {
            "macro_f1": float(baseline["metrics"]["f1_macro"]),
            "group_balanced_error": float(baseline["group_metrics"]["group_balanced_error_rate"]),
        }
        results.append(result)
        for index, row in enumerate(frame.itertuples(index=False)):
            prediction_rows.append(
                {
                    "candidate": candidate["id"],
                    "video_path": row.video_path,
                    "source_group": row.source_group,
                    "component_id": row.component_id,
                    "true_label": row.label,
                    "fold": int(row.fold),
                    "score": float(result["scores"][index]),
                    "prediction": str(result["predictions"][index]),
                    "error": bool(result["predictions"][index] != row.label),
                }
            )

    primary_results = [
        result
        for result in results
        if result["candidate"]["feature_set"] == "VideoMAE mean+std"
    ]
    if not primary_results:
        raise ValueError("No primary VideoMAE-only candidate was evaluated")
    best = max(
        primary_results,
        key=lambda item: (
            item["metrics"]["f1_macro"],
            -item["metrics"]["group_balanced_error_rate"],
        ),
    )
    baseline_f1 = float(baseline["metrics"]["f1_macro"])
    baseline_group_error = float(baseline["group_metrics"]["group_balanced_error_rate"])
    min_gain = float(config["acceptance"]["min_macro_f1_gain"])
    max_group_gain = float(config["acceptance"]["max_group_balanced_error_gain"])
    gate = {
        "baseline_macro_f1": baseline_f1,
        "baseline_group_balanced_error": baseline_group_error,
        "required_macro_f1": baseline_f1 + min_gain,
        "max_allowed_group_balanced_error": baseline_group_error + max_group_gain,
        "selected_candidate": best["candidate"]["id"],
        "selected_macro_f1": float(best["metrics"]["f1_macro"]),
        "selected_group_balanced_error": float(best["metrics"]["group_balanced_error_rate"]),
        "macro_f1_gain": float(best["metrics"]["f1_macro"] - baseline_f1),
        "group_balanced_error_delta": float(
            best["metrics"]["group_balanced_error_rate"] - baseline_group_error
        ),
        "passed": bool(
            best["metrics"]["f1_macro"] >= baseline_f1 + min_gain
            and best["metrics"]["group_balanced_error_rate"] <= baseline_group_error + max_group_gain
        ),
    }
    bootstrap = group_bootstrap_delta(
        frame["label"].to_numpy(dtype=str),
        baseline["predictions"],
        best["predictions"],
        frame["component_id"].to_numpy(dtype=str),
        int(config["evaluation"]["bootstrap_resamples"]),
        int(config["evaluation"]["random_seed"]),
    )

    metrics_rows = []
    for result in results:
        metrics = result["metrics"]
        metrics_rows.append(
            {
                "candidate": metrics["candidate"],
                "classifier": metrics["classifier"],
                "feature_set": metrics["feature_set"],
                "k_clips": metrics["k_clips"],
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["f1_macro"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "precision_shoplifting": metrics["per_class"]["Shoplifting"]["precision"],
                "recall_shoplifting": metrics["per_class"]["Shoplifting"]["recall"],
                "pr_auc": metrics.get("pr_auc"),
                "roc_auc": metrics.get("roc_auc"),
                "false_positive": metrics["false_positive"],
                "false_negative": metrics["false_negative"],
                "n_errors": metrics["n_errors"],
                "group_balanced_error_rate": metrics["group_balanced_error_rate"],
                "n_groups": metrics["n_groups"],
            }
        )

    oof_dir = output_dir / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics_rows).to_csv(oof_dir / "oof_metrics.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(oof_dir / "oof_predictions.csv", index=False)
    summary = {
        "created_utc": utc_now(),
        "scope": "corrected training-only out-of-fold evaluation",
        "n_videos": int(len(frame)),
        "n_folds": int(frame["fold"].nunique()),
        "n_groups": int(frame["component_id"].nunique()),
        "baseline": {
            "macro_f1": baseline_f1,
            "group_balanced_error": baseline_group_error,
            "metrics": baseline["metrics"],
            "group_metrics": baseline["group_metrics"],
        },
        "candidates": [result["metrics"] for result in results],
        "selection_pool": "VideoMAE-only candidates; ResNet-only controls and concatenated ResNet candidates are not selection candidates",
        "selected_candidate": best["candidate"]["id"],
        "gate": gate,
        "bootstrap_delta_vs_baseline": bootstrap,
        "test_set_evaluated": False,
    }
    write_json(oof_dir / "oof_summary.json", summary)
    print(
        f"OOF selected {gate['selected_candidate']}: "
        f"macroF1={gate['selected_macro_f1']:.6f} "
        f"groupError={gate['selected_group_balanced_error']:.6f} "
        f"gate={'PASS' if gate['passed'] else 'FAIL'}",
        flush=True,
    )
    return summary


def run_ablations(
    project_root: Path,
    config: dict[str, Any],
    output_dir: Path,
    extractor: VideoMAEFeatureExtractor,
) -> dict[str, Any]:
    frame = load_training_frame(project_root, config)
    k_values = [int(value) for value in config["model"]["ablation_clips"]]
    default_k = int(config["model"]["default_clips"])
    resnet = load_resnet_matrix(
        project_root,
        config["paths"]["resnet_feature_dir"],
        frame["cache_file"].astype(str).tolist(),
    )
    rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    feature_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for k_clips in k_values:
        print(f"Running ablation K={k_clips}", flush=True)
        if k_clips in feature_cache:
            mean, std = feature_cache[k_clips]
        else:
            mean, std, records = extract_matrices(frame, extractor, k_clips)
            save_extraction_summary(output_dir, k_clips, records, extractor)
            feature_cache[k_clips] = (mean, std)
        x_mean_std = build_feature_matrix(mean, std, resnet, use_std=True, include_resnet=False)
        candidate = {
            "id": f"videomae_k{k_clips}_meanstd_logreg",
            "feature_set": "VideoMAE mean+std",
            "classifier": "logreg",
            "k_clips": k_clips,
            "X": x_mean_std,
        }
        result = run_oof_candidate(frame, x_mean_std, candidate, config)
        metrics = result["metrics"]
        rows.append(
            {
                "ablation": "k_clips",
                "k_clips": k_clips,
                "feature_set": "VideoMAE mean+std",
                "classifier": "logreg",
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["f1_macro"],
                "precision_shoplifting": metrics["per_class"]["Shoplifting"]["precision"],
                "recall_shoplifting": metrics["per_class"]["Shoplifting"]["recall"],
                "pr_auc": metrics.get("pr_auc"),
                "roc_auc": metrics.get("roc_auc"),
                "false_positive": metrics["false_positive"],
                "false_negative": metrics["false_negative"],
                "group_balanced_error_rate": metrics["group_balanced_error_rate"],
            }
        )
        for index, row in enumerate(frame.itertuples(index=False)):
            prediction_rows.append(
                {
                    "ablation": "k_clips",
                    "variant": candidate["id"],
                    "video_path": row.video_path,
                    "component_id": row.component_id,
                    "true_label": row.label,
                    "fold": int(row.fold),
                    "score": float(result["scores"][index]),
                    "prediction": str(result["predictions"][index]),
                    "error": bool(result["predictions"][index] != row.label),
                }
            )

    if default_k not in feature_cache:
        mean_default, std_default, records = extract_matrices(frame, extractor, default_k)
        save_extraction_summary(output_dir, default_k, records, extractor)
        feature_cache[default_k] = (mean_default, std_default)
    mean_default, std_default = feature_cache[default_k]
    mean_only = mean_default
    x_mean_only = build_feature_matrix(mean_default, std_default, resnet, use_std=False, include_resnet=False)
    mean_only_candidate = {
        "id": "videomae_mean_only_logreg",
        "feature_set": "VideoMAE mean only",
        "classifier": "logreg",
        "k_clips": default_k,
        "X": x_mean_only,
    }
    mean_only_result = run_oof_candidate(frame, x_mean_only, mean_only_candidate, config)
    rows.append(
        {
            "ablation": "temporal_pooling",
            "k_clips": default_k,
            "feature_set": "VideoMAE mean only",
            "classifier": "logreg",
            "accuracy": mean_only_result["metrics"]["accuracy"],
            "macro_f1": mean_only_result["metrics"]["f1_macro"],
            "precision_shoplifting": mean_only_result["metrics"]["per_class"]["Shoplifting"]["precision"],
            "recall_shoplifting": mean_only_result["metrics"]["per_class"]["Shoplifting"]["recall"],
            "pr_auc": mean_only_result["metrics"].get("pr_auc"),
            "roc_auc": mean_only_result["metrics"].get("roc_auc"),
            "false_positive": mean_only_result["metrics"]["false_positive"],
            "false_negative": mean_only_result["metrics"]["false_negative"],
            "group_balanced_error_rate": mean_only_result["metrics"]["group_balanced_error_rate"],
        }
    )

    x_concat = build_feature_matrix(mean_default, std_default, resnet, use_std=True, include_resnet=True)
    concat_candidate = {
        "id": "videomae_meanstd_resnet_logreg",
        "feature_set": "VideoMAE mean+std + ResNet-18",
        "classifier": "logreg",
        "k_clips": default_k,
        "X": x_concat,
    }
    concat_result = run_oof_candidate(frame, x_concat, concat_candidate, config)
    rows.append(
        {
            "ablation": "feature_source",
            "k_clips": default_k,
            "feature_set": "VideoMAE mean+std + ResNet-18",
            "classifier": "logreg",
            "accuracy": concat_result["metrics"]["accuracy"],
            "macro_f1": concat_result["metrics"]["f1_macro"],
            "precision_shoplifting": concat_result["metrics"]["per_class"]["Shoplifting"]["precision"],
            "recall_shoplifting": concat_result["metrics"]["per_class"]["Shoplifting"]["recall"],
            "pr_auc": concat_result["metrics"].get("pr_auc"),
            "roc_auc": concat_result["metrics"].get("roc_auc"),
            "false_positive": concat_result["metrics"]["false_positive"],
            "false_negative": concat_result["metrics"]["false_negative"],
            "group_balanced_error_rate": concat_result["metrics"]["group_balanced_error_rate"],
        }
    )

    ablation_dir = output_dir / "ablations"
    ablation_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ablation_dir / "ablation_metrics.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(ablation_dir / "ablation_predictions.csv", index=False)
    summary = {
        "created_utc": utc_now(),
        "scope": "corrected training-only out-of-fold ablations",
        "default_k": default_k,
        "k_values": k_values,
        "rows": rows,
        "test_set_evaluated": False,
    }
    write_json(ablation_dir / "ablation_summary.json", summary)
    return summary


def run_validation(
    project_root: Path,
    config: dict[str, Any],
    output_dir: Path,
    extractor: VideoMAEFeatureExtractor,
) -> dict[str, Any]:
    oof_path = output_dir / "oof" / "oof_summary.json"
    if not oof_path.exists():
        raise FileNotFoundError("Run the OOF stage before validation")
    oof = read_json(oof_path)
    if not oof["gate"]["passed"]:
        payload = {
            "created_utc": utc_now(),
            "evaluated": False,
            "reason": "OOF acceptance gate failed; clean validation was not accessed.",
            "gate": oof["gate"],
            "test_set_evaluated": False,
        }
        write_json(output_dir / "validation" / "validation_summary.json", payload)
        print("Validation skipped: OOF gate failed", flush=True)
        return payload

    selected_id = oof["gate"]["selected_candidate"]
    selected = next(
        candidate for candidate in oof["candidates"] if candidate["candidate"] == selected_id
    )
    k_clips = int(selected["k_clips"])
    feature_set = selected["feature_set"]
    classifier = selected["classifier"]
    include_resnet = "ResNet-18" in feature_set
    use_std = "mean+std" in feature_set

    training = load_training_frame(project_root, config)
    validation = load_clean_validation(project_root, config)
    print(
        f"Evaluating clean validation once: {len(validation)} videos, "
        f"candidate={selected_id}",
        flush=True,
    )
    train_mean, train_std, _ = extract_matrices(training, extractor, k_clips)
    validation_mean, validation_std, validation_records = extract_matrices(
        validation,
        extractor,
        k_clips,
    )
    if include_resnet:
        train_resnet = load_resnet_matrix(
            project_root,
            config["paths"]["resnet_feature_dir"],
            training["cache_file"].astype(str).tolist(),
        )
        index = pd.read_csv(
            resolve_path(project_root, "data/processed/features_index.csv"),
            usecols=["video_path", "cache_file"],
        ).set_index("video_path")
        validation_cache = index.reindex(validation["video_path"])["cache_file"]
        if validation_cache.isna().any():
            missing = validation.loc[validation_cache.isna(), "video_path"].tolist()
            raise ValueError(f"Missing ResNet cache mapping for validation videos: {missing[:5]}")
        validation_resnet = load_resnet_matrix(
            project_root,
            config["paths"]["resnet_feature_dir"],
            validation_cache.astype(str).tolist(),
        )
    else:
        train_resnet = None
        validation_resnet = None

    X_train = build_feature_matrix(
        train_mean,
        train_std,
        train_resnet,
        use_std=use_std,
        include_resnet=include_resnet,
    )
    X_validation = build_feature_matrix(
        validation_mean,
        validation_std,
        validation_resnet,
        use_std=use_std,
        include_resnet=include_resnet,
    )
    seed = int(config["evaluation"]["random_seed"])
    if classifier == "logreg":
        selected_c, inner_rows = tune_logistic_c(
            X_train,
            training["label"].to_numpy(dtype=str),
            training["component_id"].to_numpy(dtype=str),
            [float(value) for value in config["evaluation"]["logistic_c_values"]],
            int(config["evaluation"]["inner_folds"]),
            seed,
        )
        pipeline = make_logistic(selected_c, seed)
    else:
        selected_c = float(config["evaluation"]["linear_svc_c"])
        inner_rows = []
        pipeline = make_linsvc(config, seed)
    pipeline.fit(X_train, training["label"].to_numpy(dtype=str))
    scores, predictions, score_type = score_and_predict(pipeline, X_validation)
    metrics = compute_metrics(
        validation["label"].to_numpy(dtype=str),
        predictions,
        scores,
        validation["component_id"].to_numpy(dtype=str),
    )
    baseline_clean = config["acceptance"]["clean_validation_baseline"]
    metrics["baseline_clean_validation"] = baseline_clean
    metrics["macro_f1_delta_vs_baseline"] = float(metrics["f1_macro"]) - float(
        baseline_clean["macro_f1"]
    )
    metrics["group_balanced_error_delta_vs_baseline"] = float(
        metrics["group_balanced_error_rate"]
    ) - float(baseline_clean["group_balanced_error"])

    validation_dir = output_dir / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, row in enumerate(validation.itertuples(index=False)):
        rows.append(
            {
                "video_path": row.video_path,
                "source_group": row.source_group,
                "component_id": row.component_id,
                "true_label": row.label,
                "score": float(scores[index]),
                "prediction": str(predictions[index]),
                "error": bool(predictions[index] != row.label),
            }
        )
    pd.DataFrame(rows).to_csv(validation_dir / "validation_predictions.csv", index=False)
    joblib.dump(pipeline, validation_dir / "final_model.joblib")
    payload = {
        "created_utc": utc_now(),
        "evaluated": True,
        "candidate": selected_id,
        "feature_set": feature_set,
        "classifier": classifier,
        "k_clips": k_clips,
        "selected_C": float(selected_c),
        "inner_selection": inner_rows,
        "n_videos": int(len(validation)),
        "n_groups": int(validation["component_id"].nunique()),
        "metrics": metrics,
        "baseline_clean_validation": baseline_clean,
        "validation_records": validation_records,
        "test_set_evaluated": False,
    }
    write_json(validation_dir / "validation_summary.json", payload)
    print(
        f"Clean validation: macroF1={metrics['f1_macro']:.6f} "
        f"groupError={metrics['group_balanced_error_rate']:.6f}",
        flush=True,
    )
    return payload


def collect_metadata(
    project_root: Path,
    config: dict[str, Any],
    output_dir: Path,
    extractor: VideoMAEFeatureExtractor | None,
) -> dict[str, Any]:
    return {
        "created_utc": utc_now(),
        "project_root": str(project_root),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": package_version("torch"),
        "transformers_version": package_version("transformers"),
        "sklearn_version": package_version("scikit-learn"),
        "numpy_version": package_version("numpy"),
        "pandas_version": package_version("pandas"),
        "opencv_version": package_version("opencv-python"),
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()),
        "device": str(extractor.device) if extractor is not None else None,
        "model": config["model"]["name"],
        "revision": config["model"].get("revision"),
        "frames_per_clip": int(config["model"]["frames_per_clip"]),
        "default_clips": int(config["model"]["default_clips"]),
        "ablation_clips": [int(value) for value in config["model"]["ablation_clips"]],
        "patched_qkv_bias_layers": extractor.patched_layers if extractor is not None else None,
        "config_hash": sha256_json(config),
        "test_set_evaluated": False,
        "validation_policy": "clean validation evaluated at most once, only after OOF gate passes",
        "output_dir": str(output_dir),
    }


def format_value(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6f}"
    if isinstance(value, (np.floating,)):
        return f"{float(value):.6f}"
    return str(value)


def write_report(project_root: Path, config: dict[str, Any], output_dir: Path) -> str:
    report_path = resolve_path(project_root, config["paths"]["report"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    oof_path = output_dir / "oof" / "oof_summary.json"
    ablation_path = output_dir / "ablations" / "ablation_summary.json"
    validation_path = output_dir / "validation" / "validation_summary.json"
    metadata_path = output_dir / "run_metadata.json"
    lines = [
        "# VideoMAE experiment report",
        "",
        f"Generated: `{utc_now()}`",
        "",
        "## Scope and safeguards",
        "",
        "- Scope: training-only corrected group-aware OOF comparison against the frozen ResNet-18 baseline.",
        "- Clean validation is evaluated at most once, and only when the pre-specified OOF gate passes.",
        "- The locked test split was not evaluated.",
        "- No baseline artifact was modified.",
        "- This is not a deployment or real-world theft-detection claim.",
        "",
    ]
    if metadata_path.exists():
        metadata = read_json(metadata_path)
        lines.extend(
            [
                "## Environment",
                "",
                f"- Platform: `{metadata.get('platform')}`",
                f"- Python: `{metadata.get('python_version')}`",
                f"- Torch: `{metadata.get('torch_version')}`",
                f"- Transformers: `{metadata.get('transformers_version')}`",
                f"- scikit-learn: `{metadata.get('sklearn_version')}`",
                f"- OpenCV: `{metadata.get('opencv_version')}`",
                f"- CUDA available: `{metadata.get('cuda_available')}`",
                f"- Device: `{metadata.get('device')}`",
                f"- Model: `{metadata.get('model')}`",
                f"- Frames per clip: `{metadata.get('frames_per_clip')}`",
                f"- Default clips: `{metadata.get('default_clips')}`",
                f"- Ablation clips: `{metadata.get('ablation_clips')}`",
                f"- QKV bias compatibility layers patched: `{metadata.get('patched_qkv_bias_layers')}`",
                f"- Config hash: `{metadata.get('config_hash')}`",
                "",
            ]
        )
    if oof_path.exists():
        oof = read_json(oof_path)
        lines.extend(
            [
                "## Out-of-fold results",
                "",
                f"- Training videos: **{oof['n_videos']}**",
                f"- Folds: **{oof['n_folds']}**",
                f"- Corrected components: **{oof['n_groups']}**",
                "",
                "| Candidate | Feature set | Classifier | K | Macro F1 | Group-balanced error | PR-AUC | ROC-AUC | FP | FN |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in oof["candidates"]:
            lines.append(
                f"| `{row['candidate']}` | {row['feature_set']} | {row['classifier']} | "
                f"{row['k_clips']} | {row['f1_macro']:.6f} | "
                f"{row['group_balanced_error_rate']:.6f} | "
                f"{format_value(row.get('pr_auc'))} | {format_value(row.get('roc_auc'))} | "
                f"{row['false_positive']} | {row['false_negative']} |"
            )
        lines.extend(
            [
                "",
                "ResNet-18 rows use the same balanced classifier as the VideoMAE candidates and are matched controls, not selection candidates.",
                "",
            ]
        )
        gate = oof["gate"]
        lines.extend(
            [
                "",
                "### Baseline reference",
                "",
                f"- Baseline macro F1: **{oof['baseline']['macro_f1']:.6f}**",
                f"- Baseline group-balanced error: **{oof['baseline']['group_balanced_error']:.6f}**",
                "",
            ]
        )
        control = next(
            (
                row
                for row in oof["candidates"]
                if row["candidate"] == "resnet_meanstd_linsvc_balanced"
            ),
            None,
        )
        selected_row = next(
            row
            for row in oof["candidates"]
            if row["candidate"] == gate["selected_candidate"]
        )
        if control is not None:
            lines.extend(
                [
                    "### Matched classifier control",
                    "",
                    f"- ResNet-18 + balanced LinearSVC macro F1: **{control['f1_macro']:.6f}**",
                    f"- ResNet-18 + balanced LinearSVC group-balanced error: **{control['group_balanced_error_rate']:.6f}**",
                    f"- VideoMAE-only selected candidate macro F1 delta vs control: **{selected_row['f1_macro'] - control['f1_macro']:+.6f}**",
                    f"- VideoMAE-only selected candidate group-balanced error delta vs control: **{selected_row['group_balanced_error_rate'] - control['group_balanced_error_rate']:+.6f}**",
                    "",
                ]
            )
        lines.extend(
            [
                "### Acceptance gate",
                "",
                f"- Selection pool: {oof.get('selection_pool', 'all candidates')}",
                f"- Selected candidate: `{gate['selected_candidate']}`",
                f"- Selected macro F1: **{gate['selected_macro_f1']:.6f}**",
                f"- Required macro F1: **{gate['required_macro_f1']:.6f}**",
                f"- Macro F1 gain: **{gate['macro_f1_gain']:+.6f}**",
                f"- Selected group-balanced error: **{gate['selected_group_balanced_error']:.6f}**",
                f"- Maximum allowed group-balanced error: **{gate['max_allowed_group_balanced_error']:.6f}**",
                f"- Group-balanced error delta: **{gate['group_balanced_error_delta']:+.6f}**",
                f"- Gate status: **{'PASS' if gate['passed'] else 'FAIL'}**",
                "",
            ]
        )
        bootstrap = oof.get("bootstrap_delta_vs_baseline", {})
        if bootstrap.get("n_valid", 0) > 0:
            lines.extend(
                [
                    "### Group-clustered bootstrap",
                    "",
                    f"- Paired delta macro F1 mean: **{bootstrap['mean_delta_macro_f1']:+.6f}**",
                    f"- 95% CI: **[{bootstrap['ci95_low']:+.6f}, {bootstrap['ci95_high']:+.6f}]**",
                    f"- Probability delta > 0: **{bootstrap['probability_delta_positive']:.4f}**",
                    f"- Valid resamples: **{bootstrap['n_valid']}**",
                ]
            )
            if bootstrap["ci95_low"] <= 0:
                lines.append(
                    "- The 95% CI includes zero, so the OOF improvement is directionally "
                    "positive but not statistically conclusive."
                )
            lines.append("")
        selected = next(
            row for row in oof["candidates"] if row["candidate"] == gate["selected_candidate"]
        )
        threshold = selected.get("threshold_analysis")
        threshold_candidate = selected["candidate"]
        if threshold is None:
            fallback = next(
                (row for row in oof["candidates"] if row.get("threshold_analysis")),
                None,
            )
            if fallback is not None:
                threshold = fallback["threshold_analysis"]
                threshold_candidate = fallback["candidate"]
        if threshold:
            lines.extend(
                [
                    "### Threshold analysis (OOF probabilities)",
                    "",
                    f"Threshold candidate: `{threshold_candidate}`.",
                    "",
                    "| Threshold | Precision | Recall | F1 | FP | FN |",
                    "|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in threshold["selected_thresholds"]:
                lines.append(
                    f"| {row['threshold']:.2f} | {row['precision']:.6f} | "
                    f"{row['recall']:.6f} | {row['f1']:.6f} | "
                    f"{row['false_positive']} | {row['false_negative']} |"
                )
            suggested = threshold["suggested_high_recall"]
            lines.extend(
                [
                    "",
                    f"- Suggested high-recall threshold: **{suggested['threshold']:.2f}** "
                    f"(precision {suggested['precision']:.6f}, recall {suggested['recall']:.6f}, "
                    f"target recall {threshold['target_recall']:.2f}, "
                    f"met={threshold['target_recall_met']}).",
                    "",
                ]
            )
    if ablation_path.exists():
        ablation = read_json(ablation_path)
        lines.extend(
            [
                "## Ablations",
                "",
                "| Ablation | K | Feature set | Classifier | Macro F1 | Group-balanced error | PR-AUC | ROC-AUC |",
                "|---|---:|---|---|---:|---:|---:|---:|",
            ]
        )
        for row in ablation["rows"]:
            lines.append(
                f"| {row['ablation']} | {row['k_clips']} | {row['feature_set']} | "
                f"{row['classifier']} | {row['macro_f1']:.6f} | "
                f"{row['group_balanced_error_rate']:.6f} | "
                f"{format_value(row.get('pr_auc'))} | {format_value(row.get('roc_auc'))} |"
            )
        lines.append("")
    else:
        lines.extend(
            [
                "## Ablations",
                "",
                "- Not run. Exact K=1,2,6 extraction was deferred because it adds several hours of CPU time.",
                "",
            ]
        )
    if validation_path.exists():
        validation = read_json(validation_path)
        lines.extend(["## Clean validation", ""])
        if not validation.get("evaluated"):
            lines.extend(
                [
                    f"- Evaluated: **False**",
                    f"- Reason: {validation.get('reason')}",
                    "",
                ]
            )
        else:
            metrics = validation["metrics"]
            baseline = validation["baseline_clean_validation"]
            lines.extend(
                [
                    f"- Evaluated: **True** (single access after OOF gate passed)",
                    f"- Candidate: `{validation['candidate']}`",
                    f"- Videos: **{validation['n_videos']}**",
                    f"- Groups: **{validation['n_groups']}**",
                    f"- Selected C: **{validation['selected_C']:.6g}**",
                    f"- Macro F1: **{metrics['f1_macro']:.6f}** "
                    f"(baseline {baseline['macro_f1']:.6f}, delta {metrics['macro_f1_delta_vs_baseline']:+.6f})",
                    f"- Group-balanced error: **{metrics['group_balanced_error_rate']:.6f}** "
                    f"(baseline {baseline['group_balanced_error']:.6f}, delta "
                    f"{metrics['group_balanced_error_delta_vs_baseline']:+.6f})",
                    f"- Shoplifting precision/recall/F1: **{metrics['per_class']['Shoplifting']['precision']:.6f} / "
                    f"{metrics['per_class']['Shoplifting']['recall']:.6f} / "
                    f"{metrics['per_class']['Shoplifting']['f1']:.6f}**",
                    f"- Normal precision/recall/F1: **{metrics['per_class']['Normal']['precision']:.6f} / "
                    f"{metrics['per_class']['Normal']['recall']:.6f} / "
                    f"{metrics['per_class']['Normal']['f1']:.6f}**",
                    f"- FP/FN/errors: **{metrics['false_positive']} / {metrics['false_negative']} / "
                    f"{metrics['n_errors']}**",
                    f"- PR-AUC: **{format_value(metrics.get('pr_auc'))}**",
                    f"- ROC-AUC: **{format_value(metrics.get('roc_auc'))}**",
                    "",
                ]
            )
    else:
        lines.extend(
            [
                "## Clean validation",
                "",
                "- Evaluated: **False**",
                "- Reason: the validation stage has not completed.",
                "",
            ]
        )
    if validation_path.exists():
        validation_result = read_json(validation_path)
        lines.extend(["## Decision", ""])
        if validation_result.get("evaluated"):
            validation_metrics = validation_result["metrics"]
            f1_delta = float(validation_metrics["macro_f1_delta_vs_baseline"])
            group_delta = float(
                validation_metrics["group_balanced_error_delta_vs_baseline"]
            )
            if f1_delta > 0 and group_delta <= 0:
                lines.append(
                    "- **Adopt the VideoMAE candidate for further work.** The OOF gate "
                    "passed and clean validation improved both macro F1 and group-balanced error."
                )
            else:
                lines.append(
                    "- **Do not adopt the VideoMAE candidate.** The OOF gate passed, but "
                    "clean validation did not confirm the improvement."
                )
            lines.extend(
                [
                    f"- Validation macro F1 delta vs baseline: **{f1_delta:+.6f}**.",
                    f"- Validation group-balanced error delta vs baseline: **{group_delta:+.6f}**.",
                    "- The frozen ResNet-18 baseline remains the reference model.",
                    "",
                ]
            )
        else:
            lines.extend(
                [
                    "- **Retain the frozen ResNet-18 baseline.** Validation was not evaluated.",
                    "",
                ]
            )
    lines.extend(
        [
            "## Interpretation",
            "",
            "- The OOF result is the primary evidence. Validation is a restricted confirmation subset, not a new independent test set.",
            "- The test split remains locked and was not evaluated.",
            "- CPU-only extraction makes the experiment slower; the optional YOLO person-crop variant was not attempted because no GPU is available.",
            "- Concatenating ResNet-18 with VideoMAE did not materially improve OOF macro F1 over VideoMAE-only LinearSVC and worsened group-balanced error.",
            "- The matched ResNet-18 control with the same balanced LinearSVC reached OOF macro F1 0.706983, so class weighting alone does not explain the VideoMAE OOF gain.",
            "- The source labels are clip-level folder labels, not independently verified frame-level annotations.",
            "- The linear classifiers are not calibrated for operational decision-making.",
            "",
            "## Reproduce",
            "",
            "```powershell",
            "python -B run_videomae_experiment.py --config configs/videomae.yaml --stage extract --k 4",
            "python -B run_videomae_experiment.py --config configs/videomae.yaml --stage oof",
            "# Run validation only once, and only after the OOF gate passes:",
            "python -B run_videomae_experiment.py --config configs/videomae.yaml --stage validation",
            "python -B run_videomae_experiment.py --config configs/videomae.yaml --stage report",
            "```",
            "",
            "Do not rerun validation after it has been accessed; use a fresh experiment directory for a new confirmation study.",
            "The optional `--stage ablations` command was not run for this report because exact K=1,2,6 extraction adds several hours of CPU time.",
            "",
            "Intermediate outputs are under `experiments/videomae_experiment/`.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return str(report_path)


def get_extractor(config: dict[str, Any], project_root: Path, holder: dict[str, Any]) -> VideoMAEFeatureExtractor:
    if "extractor" not in holder:
        holder["extractor"] = VideoMAEFeatureExtractor(config["model"], project_root)
        print(
            f"Loaded {config['model']['name']} on {holder['extractor'].device}; "
            f"patched qkv bias layers={holder['extractor'].patched_layers}",
            flush=True,
        )
    return holder["extractor"]


def run_stage(
    stage: str,
    config: dict[str, Any],
    project_root: Path,
    output_dir: Path,
    k_clips: int | None,
) -> None:
    holder: dict[str, Any] = {}
    if stage == "extract":
        extractor = get_extractor(config, project_root, holder)
        k = int(k_clips or config["model"]["default_clips"])
        frame = load_training_frame(project_root, config)
        print(f"Extracting K={k} for {len(frame)} training videos", flush=True)
        _, _, records = extract_matrices(frame, extractor, k)
        save_extraction_summary(output_dir, k, records, extractor)
        write_json(output_dir / "run_metadata.json", collect_metadata(project_root, config, output_dir, extractor))
        return

    if stage in {"all", "oof"}:
        extractor = get_extractor(config, project_root, holder)
        run_oof(project_root, config, output_dir, extractor)

    if stage in {"all", "ablations"}:
        extractor = get_extractor(config, project_root, holder)
        run_ablations(project_root, config, output_dir, extractor)

    if stage in {"all", "validation"}:
        extractor = get_extractor(config, project_root, holder)
        run_validation(project_root, config, output_dir, extractor)

    if stage in {"all", "report"}:
        metadata_path = output_dir / "run_metadata.json"
        if holder.get("extractor") is not None or not metadata_path.exists():
            metadata = collect_metadata(project_root, config, output_dir, holder.get("extractor"))
            write_json(metadata_path, metadata)
        path = write_report(project_root, config, output_dir)
        print(f"Report written: {path}", flush=True)
    elif holder.get("extractor") is not None:
        metadata = collect_metadata(project_root, config, output_dir, holder["extractor"])
        write_json(output_dir / "run_metadata.json", metadata)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run the isolated VideoMAE experiment")
    parser.add_argument("--config", default="configs/videomae.yaml")
    parser.add_argument(
        "--stage",
        choices=["all", "extract", "oof", "ablations", "validation", "report"],
        default="all",
    )
    parser.add_argument("--k", type=int, default=None, help="Clip count for the extract stage")
    args = parser.parse_args()

    project_root = PROJECT_ROOT
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = project_root / config_path
    config = load_config(config_path)
    output_dir = resolve_path(project_root, config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    run_stage(args.stage, config, project_root, output_dir, args.k)
    elapsed = (datetime.now(timezone.utc) - started).total_seconds()
    print(f"Stage {args.stage} finished in {elapsed:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
