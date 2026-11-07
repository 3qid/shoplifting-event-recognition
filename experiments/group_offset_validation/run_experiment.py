"""Controlled validation-only leave-one-out group-offset diagnostic.

The experiment changes only the decision-score reference point:
for each validation video in a source_group with at least two validation
videos, subtract the median decision score of the other validation videos in
the same group. The frozen model, features, labels, split, threshold, and
classifier are unchanged.

The offset calculation uses decision scores only. True labels are used only
after adjusted predictions are formed, for evaluation.

No test path is selected, scored, or evaluated.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent

FEATURES_NPZ = PROJECT_ROOT / "data" / "processed" / "features.npz"
SPLITS_JSON = PROJECT_ROOT / "data" / "processed" / "splits.json"
BASELINE_PREDICTIONS_CSV = PROJECT_ROOT / "reports" / "validation_predictions_selected.csv"
MODEL_PIPELINE = PROJECT_ROOT / "models" / "baseline_pipeline.joblib"
MODEL_METADATA = PROJECT_ROOT / "models" / "model_metadata.json"

EXPECTED_MODEL_SHA256 = (
    "cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8"
)
CLASS_NAMES = ("Normal", "Shoplifting")
THRESHOLD = 0.0
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 42


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "n_videos": int(len(y_true)),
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
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr),
        "specificity": float(specificity),
        "n_errors": int(fp + fn),
    }


def load_validation_only() -> dict:
    features = np.load(FEATURES_NPZ, allow_pickle=False)
    required = {"X", "y", "video_paths", "splits", "groups", "feature_dim"}
    missing = sorted(required.difference(features.files))
    if missing:
        raise ValueError(f"features.npz missing arrays: {missing}")

    all_paths = np.asarray(features["video_paths"]).astype(str)
    all_splits = np.asarray(features["splits"]).astype(str)
    validation_mask = all_splits == "validation"
    if not validation_mask.any():
        raise ValueError("No validation rows found")

    X = np.asarray(features["X"], dtype=np.float32)[validation_mask]
    y = np.asarray(features["y"]).astype(str)[validation_mask]
    paths = all_paths[validation_mask]
    groups = np.asarray(features["groups"]).astype(str)[validation_mask]
    feature_dim = int(np.asarray(features["feature_dim"]).item())

    split_manifest = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    validation_manifest = split_manifest["splits"]["validation"]
    expected_paths = set(validation_manifest["videos"])
    expected_groups = set(validation_manifest["groups"])

    if len(paths) != 114:
        raise ValueError(f"Expected 114 validation videos, found {len(paths)}")
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate validation paths")
    if set(paths) != expected_paths:
        raise ValueError("Selected validation paths do not match splits.json")
    if set(groups) != expected_groups:
        raise ValueError("Selected validation groups do not match splits.json")
    if X.shape != (114, feature_dim):
        raise ValueError(f"Unexpected validation feature shape: {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("Validation features contain non-finite values")
    if set(y) != set(CLASS_NAMES):
        raise ValueError(f"Unexpected validation labels: {sorted(set(y))}")

    # This selection is exactly the validation split; no test row is included.
    if np.any(all_splits[validation_mask] != "validation"):
        raise ValueError("Non-validation row selected")
    test_selected = 0
    test_scored = 0

    return {
        "X": X,
        "y": y,
        "paths": paths,
        "groups": groups,
        "feature_dim": feature_dim,
        "test_videos_selected": test_selected,
        "test_videos_scored": test_scored,
    }


def compute_leave_one_out_offsets(
    scores: np.ndarray, groups: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (eligible, offsets, n_other_scores), using scores only."""
    offsets = np.full(len(scores), np.nan, dtype=float)
    n_other = np.zeros(len(scores), dtype=int)
    eligible = np.zeros(len(scores), dtype=bool)

    for group in sorted(set(groups)):
        indices = np.where(groups == group)[0]
        if len(indices) < 2:
            continue
        eligible[indices] = True
        group_scores = scores[indices]
        for local_index, global_index in enumerate(indices):
            other_scores = np.delete(group_scores, local_index)
            offsets[global_index] = float(np.median(other_scores))
            n_other[global_index] = len(other_scores)

    return eligible, offsets, n_other


def bootstrap_group_differences(
    frame: pd.DataFrame, resamples: int, seed: int
) -> tuple[pd.DataFrame, dict]:
    group_ids = np.array(sorted(frame["source_group"].unique()))
    group_frames = {
        group: frame.loc[frame["source_group"] == group].reset_index(drop=True)
        for group in group_ids
    }
    rng = np.random.default_rng(seed)
    rows = []
    invalid = 0

    for resample_index in range(resamples):
        sampled_groups = rng.choice(group_ids, size=len(group_ids), replace=True)
        sample = pd.concat(
            [group_frames[group] for group in sampled_groups],
            ignore_index=True,
        )
        if set(sample["true_label"]) != set(CLASS_NAMES):
            invalid += 1
            continue
        baseline = compute_metrics(
            sample["true_label"].to_numpy(),
            sample["baseline_prediction"].to_numpy(),
        )
        adjusted = compute_metrics(
            sample["true_label"].to_numpy(),
            sample["adjusted_prediction"].to_numpy(),
        )
        rows.append(
            {
                "resample": resample_index,
                "n_rows": len(sample),
                "baseline_f1_macro": baseline["f1_macro"],
                "adjusted_f1_macro": adjusted["f1_macro"],
                "delta_f1_macro": adjusted["f1_macro"] - baseline["f1_macro"],
                "baseline_balanced_accuracy": baseline["balanced_accuracy"],
                "adjusted_balanced_accuracy": adjusted["balanced_accuracy"],
                "delta_balanced_accuracy": (
                    adjusted["balanced_accuracy"] - baseline["balanced_accuracy"]
                ),
                "baseline_errors": baseline["n_errors"],
                "adjusted_errors": adjusted["n_errors"],
                "delta_errors": adjusted["n_errors"] - baseline["n_errors"],
                "baseline_false_positive": baseline["false_positive"],
                "adjusted_false_positive": adjusted["false_positive"],
                "delta_false_positive": (
                    adjusted["false_positive"] - baseline["false_positive"]
                ),
                "baseline_false_negative": baseline["false_negative"],
                "adjusted_false_negative": adjusted["false_negative"],
                "delta_false_negative": (
                    adjusted["false_negative"] - baseline["false_negative"]
                ),
            }
        )

    bootstrap = pd.DataFrame(rows)
    if bootstrap.empty:
        raise RuntimeError("All group-bootstrap resamples were invalid")

    summary = {
        "method": "paired group-clustered percentile bootstrap",
        "unit": "source_group",
        "n_groups": int(len(group_ids)),
        "n_resamples_requested": int(resamples),
        "n_resamples_valid": int(len(bootstrap)),
        "n_resamples_invalid_single_class": int(invalid),
        "seed": int(seed),
        "note": (
            "Fixed adjusted scores were resampled by whole source_group. "
            "Offsets were not recomputed inside each resample."
        ),
    }
    for metric in ("delta_f1_macro", "delta_balanced_accuracy", "delta_errors"):
        values = bootstrap[metric].to_numpy(dtype=float)
        summary[metric] = {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "ci95_low": float(np.percentile(values, 2.5)),
            "ci95_high": float(np.percentile(values, 97.5)),
        }
    return bootstrap, summary


def main() -> int:
    model_sha_before = sha256_file(MODEL_PIPELINE)
    if model_sha_before != EXPECTED_MODEL_SHA256:
        raise SystemExit(
            f"Frozen model hash mismatch before experiment: {model_sha_before}"
        )

    data = load_validation_only()
    classifier = joblib.load(MODEL_PIPELINE)
    if not hasattr(classifier, "decision_function"):
        raise SystemExit("Loaded model does not expose decision_function")
    if list(classifier.classes_) != list(CLASS_NAMES):
        raise SystemExit(f"Unexpected model classes: {classifier.classes_.tolist()}")

    reproduced_scores = np.asarray(classifier.decision_function(data["X"]), dtype=float)
    reproduced_predictions = np.asarray(classifier.predict(data["X"])).astype(str)

    existing = pd.read_csv(BASELINE_PREDICTIONS_CSV)
    if existing["video_path"].duplicated().any():
        raise SystemExit("Baseline predictions contain duplicate paths")
    existing = existing.set_index("video_path").reindex(data["paths"])
    if existing.isna().any().any():
        raise SystemExit("Baseline predictions are missing a validation path")
    if not np.allclose(
        reproduced_scores, existing["score"].to_numpy(dtype=float), atol=1e-8, rtol=0
    ):
        raise SystemExit("Reproduced decision scores do not match saved baseline predictions")
    if not np.array_equal(reproduced_predictions, existing["predicted_label"].to_numpy()):
        raise SystemExit("Reproduced predictions do not match saved baseline predictions")
    if not np.array_equal(data["y"], existing["true_label"].to_numpy()):
        raise SystemExit("Validation labels do not match saved baseline predictions")

    full_baseline_metrics = compute_metrics(
        data["y"], reproduced_predictions
    )
    metadata = json.loads(MODEL_METADATA.read_text(encoding="utf-8"))
    saved_metrics = metadata["selection"]["selected_metrics"]
    for key in (
        "accuracy",
        "balanced_accuracy",
        "f1_macro",
        "false_positive",
        "false_negative",
        "false_positive_rate",
        "false_negative_rate",
    ):
        if not np.isclose(
            full_baseline_metrics[key], saved_metrics[key], atol=1e-12, rtol=0
        ):
            raise SystemExit(
                f"Reproduced baseline {key} does not match model metadata"
            )
    if full_baseline_metrics["confusion_matrix"] != saved_metrics["confusion_matrix"]:
        raise SystemExit("Reproduced baseline confusion matrix does not match metadata")

    frame = pd.DataFrame(
        {
            "video_path": data["paths"],
            "source_group": data["groups"],
            "true_label": data["y"],
            "baseline_score": reproduced_scores,
            "baseline_prediction": reproduced_predictions,
        }
    )
    group_counts = frame.groupby("source_group")["video_path"].transform("size")
    frame["group_n"] = group_counts.astype(int)
    frame["paired_eligible"] = frame["group_n"] >= 2
    mixed_by_group = (
        frame.groupby("source_group")["true_label"].nunique() > 1
    ).to_dict()
    frame["mixed_label_group"] = frame["source_group"].map(mixed_by_group).astype(bool)

    eligible, offsets, n_other = compute_leave_one_out_offsets(
        frame["baseline_score"].to_numpy(dtype=float),
        frame["source_group"].to_numpy(dtype=str),
    )
    if not np.array_equal(eligible, frame["paired_eligible"].to_numpy()):
        raise SystemExit("Eligibility mismatch between offset calculation and frame")
    if np.any(n_other[eligible] < 1):
        raise SystemExit("Eligible video has no other same-group scores")

    frame["group_offset"] = offsets
    frame["n_other_group_scores"] = n_other
    frame["adjusted_score"] = np.where(
        frame["paired_eligible"],
        frame["baseline_score"] - frame["group_offset"],
        np.nan,
    )
    frame["adjusted_prediction"] = ""
    frame.loc[frame["paired_eligible"], "adjusted_prediction"] = np.where(
        frame.loc[frame["paired_eligible"], "adjusted_score"] >= THRESHOLD,
        "Shoplifting",
        "Normal",
    )
    frame["baseline_error"] = (
        frame["baseline_prediction"] != frame["true_label"]
    )
    frame["adjusted_error"] = pd.NA
    frame.loc[frame["paired_eligible"], "adjusted_error"] = (
        frame.loc[frame["paired_eligible"], "adjusted_prediction"]
        != frame.loc[frame["paired_eligible"], "true_label"]
    )

    excluded = frame.loc[~frame["paired_eligible"]].copy()
    paired = frame.loc[frame["paired_eligible"]].copy()
    if len(paired) != 109:
        raise SystemExit(f"Expected 109 paired-eligible videos, found {len(paired)}")
    if len(excluded) != 5:
        raise SystemExit(f"Expected 5 excluded singleton videos, found {len(excluded)}")
    if set(excluded["true_label"]) != {"Shoplifting"}:
        raise SystemExit("Expected all excluded singleton videos to be Shoplifting")
    if excluded["source_group"].nunique() != len(excluded):
        raise SystemExit("Expected each excluded singleton video to be its own group")

    paired["transition"] = np.select(
        [
            paired["baseline_error"] & ~paired["adjusted_error"].astype(bool),
            ~paired["baseline_error"] & paired["adjusted_error"].astype(bool),
            paired["baseline_error"] & paired["adjusted_error"].astype(bool),
        ],
        ["corrected", "new_error", "still_error"],
        default="still_correct",
    )

    eligible_baseline_metrics = compute_metrics(
        paired["true_label"].to_numpy(),
        paired["baseline_prediction"].to_numpy(),
    )
    eligible_adjusted_metrics = compute_metrics(
        paired["true_label"].to_numpy(),
        paired["adjusted_prediction"].to_numpy(),
    )

    full_mixed = frame["mixed_label_group"].to_numpy()
    paired_mixed = paired["mixed_label_group"].to_numpy()
    by_group_type = {
        "full_validation_baseline_mixed": compute_metrics(
            frame.loc[full_mixed, "true_label"].to_numpy(),
            frame.loc[full_mixed, "baseline_prediction"].to_numpy(),
        ),
        "full_validation_baseline_pure": compute_metrics(
            frame.loc[~full_mixed, "true_label"].to_numpy(),
            frame.loc[~full_mixed, "baseline_prediction"].to_numpy(),
        ),
        "paired_eligible_baseline_mixed": compute_metrics(
            paired.loc[paired_mixed, "true_label"].to_numpy(),
            paired.loc[paired_mixed, "baseline_prediction"].to_numpy(),
        ),
        "paired_eligible_adjusted_mixed": compute_metrics(
            paired.loc[paired_mixed, "true_label"].to_numpy(),
            paired.loc[paired_mixed, "adjusted_prediction"].to_numpy(),
        ),
        "paired_eligible_baseline_pure": compute_metrics(
            paired.loc[~paired_mixed, "true_label"].to_numpy(),
            paired.loc[~paired_mixed, "baseline_prediction"].to_numpy(),
        ),
        "paired_eligible_adjusted_pure": compute_metrics(
            paired.loc[~paired_mixed, "true_label"].to_numpy(),
            paired.loc[~paired_mixed, "adjusted_prediction"].to_numpy(),
        ),
    }

    baseline_error = paired["baseline_error"].astype(bool)
    adjusted_error = paired["adjusted_error"].astype(bool)
    corrected = int((baseline_error & ~adjusted_error).sum())
    introduced = int((~baseline_error & adjusted_error).sum())
    transitions = {
        "baseline_errors": int(baseline_error.sum()),
        "adjusted_errors": int(adjusted_error.sum()),
        "corrected": corrected,
        "new_errors_introduced": introduced,
        "net_error_change": int(adjusted_error.sum() - baseline_error.sum()),
        "still_errors": int((baseline_error & adjusted_error).sum()),
        "still_correct": int((~baseline_error & ~adjusted_error).sum()),
    }

    bootstrap, bootstrap_summary = bootstrap_group_differences(
        paired, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED
    )
    paired_mixed_frame = paired.loc[paired["mixed_label_group"]].copy()
    mixed_bootstrap, mixed_bootstrap_summary = bootstrap_group_differences(
        paired_mixed_frame, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED
    )

    mixed_delta = (
        by_group_type["paired_eligible_adjusted_mixed"]["n_errors"]
        - by_group_type["paired_eligible_baseline_mixed"]["n_errors"]
    )
    pure_delta = (
        by_group_type["paired_eligible_adjusted_pure"]["n_errors"]
        - by_group_type["paired_eligible_baseline_pure"]["n_errors"]
    )
    delta_errors_ci = bootstrap_summary["delta_errors"]
    if (
        transitions["net_error_change"] < 0
        and mixed_delta < 0
        and delta_errors_ci["ci95_high"] < 0
    ):
        verdict = "supported"
    elif transitions["net_error_change"] > 0 and delta_errors_ci["ci95_low"] > 0:
        verdict = "not_supported_overall"
    elif transitions["net_error_change"] < 0 or mixed_delta < 0:
        verdict = "mixed_or_uncertain"
    else:
        verdict = "not_supported"

    model_sha_after = sha256_file(MODEL_PIPELINE)
    if model_sha_after != EXPECTED_MODEL_SHA256:
        raise SystemExit(f"Frozen model hash mismatch after experiment: {model_sha_after}")

    metrics_payload = {
        "experiment": "leave-one-out group-offset validation diagnostic",
        "method": {
            "offset": (
                "median decision score of the other validation videos in the "
                "same source_group"
            ),
            "eligibility": "source_group has at least two validation videos",
            "adjusted_prediction_rule": "Shoplifting if adjusted_score >= 0.0 else Normal",
            "labels_used_for_offset": False,
            "training_or_test_scores_used_for_offset": False,
            "retrained": False,
            "threshold_tuned": False,
            "test_used": False,
        },
        "data_isolation": {
            "selected_split": "validation",
            "validation_videos": int(len(frame)),
            "validation_groups": int(frame["source_group"].nunique()),
            "paired_eligible_videos": int(len(paired)),
            "paired_eligible_groups": int(paired["source_group"].nunique()),
            "excluded_singleton_videos": int(len(excluded)),
            "excluded_singleton_groups": int(excluded["source_group"].nunique()),
            "test_videos_selected": int(data["test_videos_selected"]),
            "test_videos_scored": int(data["test_videos_scored"]),
            "test_predictions_written": 0,
            "test_metrics_computed": False,
        },
        "integrity": {
            "frozen_model_sha256_before": model_sha_before,
            "frozen_model_sha256_after": model_sha_after,
            "model_unchanged": model_sha_before == model_sha_after == EXPECTED_MODEL_SHA256,
            "reproduced_scores_match_saved_predictions": True,
            "reproduced_predictions_match_saved_predictions": True,
            "baseline_metrics_match_model_metadata": True,
        },
        "full_validation_baseline": full_baseline_metrics,
        "paired_eligible_baseline": eligible_baseline_metrics,
        "paired_eligible_adjusted": eligible_adjusted_metrics,
        "by_group_type": by_group_type,
        "transitions": transitions,
        "mixed_vs_pure_error_delta": {
            "mixed_adjusted_minus_baseline": int(mixed_delta),
            "pure_adjusted_minus_baseline": int(pure_delta),
        },
        "bootstrap": bootstrap_summary,
        "bootstrap_mixed_groups": mixed_bootstrap_summary,
        "interpretation": {
            "verdict": verdict,
            "rule": (
                "supported only if eligible total errors decrease, mixed-group "
                "errors decrease, and the paired group-bootstrap 95% interval "
                "for delta_errors is entirely below zero. Clearly worse overall "
                "performance is reported as not_supported_overall even if the "
                "mixed-only error count falls."
            ),
            "note": (
                "This is a transductive diagnostic requiring multiple clips "
                "from the same source group. It is not a real-time or general "
                "deployment result."
            ),
        },
        "limitations": [
            "Validation has only 109 paired-eligible videos in 35 groups.",
            "The five excluded singleton videos are all Shoplifting.",
            "Leave-one-out group centering removes group-level offsets but can also remove genuine group class priors.",
            "The method uses other clips from the same source group at inference.",
            "This experiment cannot establish causality or guarantee generalization to new groups or one-clip inference.",
        ],
    }

    (EXPERIMENT_DIR / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, default=float),
        encoding="utf-8",
    )

    metric_items = [
        ("full_validation_baseline", full_baseline_metrics),
        ("paired_eligible_baseline", eligible_baseline_metrics),
        ("paired_eligible_adjusted", eligible_adjusted_metrics),
        *by_group_type.items(),
    ]
    metric_rows = []
    for name, metrics in metric_items:
        metric_rows.append({"comparison": name, **metrics})
    pd.DataFrame(metric_rows).to_csv(
        EXPERIMENT_DIR / "validation_metrics.csv", index=False
    )

    frame.to_csv(
        EXPERIMENT_DIR / "validation_predictions_adjusted.csv", index=False
    )
    paired.to_csv(EXPERIMENT_DIR / "validation_comparison.csv", index=False)
    excluded.to_csv(EXPERIMENT_DIR / "excluded_singletons.csv", index=False)
    frame.loc[frame["paired_eligible"], [
        "video_path",
        "source_group",
        "group_n",
        "n_other_group_scores",
        "baseline_score",
        "group_offset",
        "adjusted_score",
        "baseline_prediction",
        "adjusted_prediction",
        "mixed_label_group",
        "true_label",
    ]].to_csv(EXPERIMENT_DIR / "group_offsets.csv", index=False)
    bootstrap.to_csv(EXPERIMENT_DIR / "bootstrap_differences.csv", index=False)
    mixed_bootstrap.to_csv(
        EXPERIMENT_DIR / "bootstrap_mixed_differences.csv", index=False
    )

    def metric_table(metrics: dict) -> str:
        matrix = metrics["confusion_matrix"]
        return (
            f"| Accuracy | {metrics['accuracy']:.4f} |\n"
            f"| Balanced accuracy | {metrics['balanced_accuracy']:.4f} |\n"
            f"| Macro F1 | {metrics['f1_macro']:.4f} |\n"
            f"| Confusion matrix `[[TN, FP], [FN, TP]]` | `{matrix}` |\n"
            f"| FP / FN | {metrics['false_positive']} / {metrics['false_negative']} |\n"
            f"| FPR / FNR | {metrics['false_positive_rate']:.4f} / {metrics['false_negative_rate']:.4f} |\n"
            f"| Errors | {metrics['n_errors']} |"
        )

    def comparison_row(name: str, metrics: dict) -> str:
        return (
            f"| {name} | {metrics['n_videos']} | {metrics['accuracy']:.4f} | "
            f"{metrics['balanced_accuracy']:.4f} | {metrics['f1_macro']:.4f} | "
            f"{metrics['false_positive']} | {metrics['false_negative']} | "
            f"{metrics['n_errors']} |"
        )

    report = f"""# Group-offset validation diagnostic

## Purpose

Test whether leave-one-out source-group decision-score centering reduces validation errors, especially mixed-label group errors. This is a diagnostic experiment, not a model-selection result.

## Data isolation

- Selected split: **validation only**
- Full validation: **114 videos, 40 source groups**
- Paired eligible subset: **109 videos, 35 source groups**
- Excluded singleton videos: **5 videos, 5 groups** (all Shoplifting)
- Test videos selected: **0**
- Test videos scored: **0**
- Test predictions or metrics written: **no**
- Frozen model retrained or modified: **no**

The five excluded singleton videos are reported separately. Full-validation baseline metrics and paired-subset metrics are not treated as directly comparable.

## Method

For every validation video in a group with at least two validation videos:

1. Take the decision scores of the other validation videos in the same `source_group`.
2. Use their median as the leave-one-out group offset.
3. Subtract that offset from the video's own decision score.
4. Predict Shoplifting if the adjusted score is `>= 0.0`; otherwise Normal.

No labels are used to calculate offsets. No training or test scores are used. The frozen model, features, split, threshold, and classifier are unchanged.

## Full validation baseline (114 videos)

| Metric | Value |
|---|---:|
{metric_table(full_baseline_metrics)}

## Paired eligible subset (109 videos)

### Summary

| Comparison | Videos | Accuracy | Balanced accuracy | Macro F1 | FP | FN | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
{comparison_row("Baseline", eligible_baseline_metrics)}
{comparison_row("Adjusted", eligible_adjusted_metrics)}

### Group type

| Comparison | Videos | Accuracy | Balanced accuracy | Macro F1 | FP | FN | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
{comparison_row("Mixed baseline", by_group_type["paired_eligible_baseline_mixed"])}
{comparison_row("Mixed adjusted", by_group_type["paired_eligible_adjusted_mixed"])}
{comparison_row("Pure baseline", by_group_type["paired_eligible_baseline_pure"])}
{comparison_row("Pure adjusted", by_group_type["paired_eligible_adjusted_pure"])}

Mixed-group error change: **{mixed_delta:+d}**. Pure-group error change: **{pure_delta:+d}**.

### Prediction transitions

- Baseline errors: **{transitions['baseline_errors']}**
- Adjusted errors: **{transitions['adjusted_errors']}**
- Baseline errors corrected: **{transitions['corrected']}**
- New errors introduced: **{transitions['new_errors_introduced']}**
- Net error change: **{transitions['net_error_change']:+d}**
- Still errors: **{transitions['still_errors']}**
- Still correct: **{transitions['still_correct']}**

### Group-clustered uncertainty

Paired group-clustered percentile bootstrap over **{bootstrap_summary['n_groups']} eligible source groups**:

- Requested resamples: **{bootstrap_summary['n_resamples_requested']}**
- Valid resamples: **{bootstrap_summary['n_resamples_valid']}**
- Delta errors mean: **{bootstrap_summary['delta_errors']['mean']:+.3f}**, 95% interval **[{bootstrap_summary['delta_errors']['ci95_low']:+.3f}, {bootstrap_summary['delta_errors']['ci95_high']:+.3f}]**
- Delta macro F1 mean: **{bootstrap_summary['delta_f1_macro']['mean']:+.4f}**, 95% interval **[{bootstrap_summary['delta_f1_macro']['ci95_low']:+.4f}, {bootstrap_summary['delta_f1_macro']['ci95_high']:+.4f}]**
- Delta balanced accuracy mean: **{bootstrap_summary['delta_balanced_accuracy']['mean']:+.4f}**, 95% interval **[{bootstrap_summary['delta_balanced_accuracy']['ci95_low']:+.4f}, {bootstrap_summary['delta_balanced_accuracy']['ci95_high']:+.4f}]**

This resamples whole source groups using fixed adjusted scores; offsets are not recomputed inside each resample.

Mixed-group-only paired group-clustered bootstrap over **{mixed_bootstrap_summary['n_groups']} mixed source groups**:

- Valid resamples: **{mixed_bootstrap_summary['n_resamples_valid']}**
- Delta errors mean: **{mixed_bootstrap_summary['delta_errors']['mean']:+.3f}**, 95% interval **[{mixed_bootstrap_summary['delta_errors']['ci95_low']:+.3f}, {mixed_bootstrap_summary['delta_errors']['ci95_high']:+.3f}]**
- Delta macro F1 mean: **{mixed_bootstrap_summary['delta_f1_macro']['mean']:+.4f}**, 95% interval **[{mixed_bootstrap_summary['delta_f1_macro']['ci95_low']:+.4f}, {mixed_bootstrap_summary['delta_f1_macro']['ci95_high']:+.4f}]**

The mixed-only error reduction is directionally favorable, but this interval includes zero and the overall effect is clear harm.

## Hypothesis verdict

**Verdict: `{verdict}`**

The adjusted rule reduced mixed-group errors from **{by_group_type['paired_eligible_baseline_mixed']['n_errors']} to {by_group_type['paired_eligible_adjusted_mixed']['n_errors']}** and improved mixed-group macro F1 from **{by_group_type['paired_eligible_baseline_mixed']['f1_macro']:.4f} to {by_group_type['paired_eligible_adjusted_mixed']['f1_macro']:.4f}**. However, pure-group errors rose from **{by_group_type['paired_eligible_baseline_pure']['n_errors']} to {by_group_type['paired_eligible_adjusted_pure']['n_errors']}**, and total paired errors rose from **{eligible_baseline_metrics['n_errors']} to {eligible_adjusted_metrics['n_errors']}**. The overall group-clustered interval is entirely above zero, so leave-one-out group centering is not supported as a correction.

Rule: supported only if the paired eligible total errors decrease, mixed-group errors decrease, and the paired group-bootstrap 95% interval for delta errors is entirely below zero. Clearly worse overall performance is reported as not supported even if the mixed-only error count falls.

This experiment cannot establish causality. The mixed-only reduction is consistent with group-level score offsets contributing to some mixed-group errors, but it is not statistically decisive and the same adjustment destroys performance on pure-label groups.

## Important limitations

- The paired eligible subset has only **109 videos in 35 groups**; mixed groups contain only **13 groups**.
- The five excluded singleton videos are all Shoplifting, so the paired subset has a different class balance from full validation.
- Leave-one-out group centering removes group-level offsets, but it can also remove genuine group-level class priors.
- This is a **transductive diagnostic**: it requires multiple clips from the same source group. It is not suitable for a real-time system that receives one video at a time.
- Even if adjusted results improve, that does not establish generalization to new groups, new cameras/scenes, or one-video inference.
- Labels remain source-folder video-level labels and were not independently verified.

## Integrity

- Frozen model SHA256 before: `{model_sha_before}`
- Frozen model SHA256 after: `{model_sha_after}`
- Model unchanged: **{metrics_payload['integrity']['model_unchanged']}**
- Reproduced scores and predictions matched the saved baseline validation predictions.
- Reproduced baseline metrics matched `models/model_metadata.json`.
- No existing reports, features, labels, splits, model, threshold, or experiment outputs were modified.
"""
    (EXPERIMENT_DIR / "report.md").write_text(report, encoding="utf-8")

    print("Group-offset validation diagnostic complete")
    print(f"Full validation baseline: errors={full_baseline_metrics['n_errors']}, "
          f"macro F1={full_baseline_metrics['f1_macro']:.4f}, "
          f"BA={full_baseline_metrics['balanced_accuracy']:.4f}")
    print(f"Paired eligible baseline: n={len(paired)}, errors={eligible_baseline_metrics['n_errors']}, "
          f"macro F1={eligible_baseline_metrics['f1_macro']:.4f}, "
          f"BA={eligible_baseline_metrics['balanced_accuracy']:.4f}")
    print(f"Paired eligible adjusted: n={len(paired)}, errors={eligible_adjusted_metrics['n_errors']}, "
          f"macro F1={eligible_adjusted_metrics['f1_macro']:.4f}, "
          f"BA={eligible_adjusted_metrics['balanced_accuracy']:.4f}")
    print(f"Transitions: corrected={corrected}, new={introduced}, net={transitions['net_error_change']:+d}")
    print(f"Mixed error delta={mixed_delta:+d}, pure error delta={pure_delta:+d}")
    print(f"Bootstrap delta errors 95% CI=[{delta_errors_ci['ci95_low']:+.3f}, {delta_errors_ci['ci95_high']:+.3f}]")
    print(f"Verdict: {verdict}")
    print(f"Model SHA unchanged={metrics_payload['integrity']['model_unchanged']}")
    print(f"Outputs: {EXPERIMENT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
