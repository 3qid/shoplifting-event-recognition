"""Read-only, training-only audit for the accuracy-improvement phase.

This script only reads existing artifacts. It does not write any file, train
any model, extract features, or touch test predictions/metrics/error tables.
Run with: python -B experiments/accuracy_improvement_audit/audit_analysis.py
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[2]

LABELS = ROOT / "data" / "annotations" / "labels.csv"
CORRECTED_FOLDS = ROOT / "experiments" / "near_duplicate_rebaseline" / "corrected_folds.csv"
OOF = ROOT / "experiments" / "near_duplicate_rebaseline" / "corrected_oof_predictions.csv"
NEAR_DUP = ROOT / "experiments" / "near_duplicate_rebaseline" / "near_duplicate_pairs.csv"


def pct(x: float) -> float:
    return round(float(x) * 100.0, 4)


def read_rows_for_paths(path: Path, keep_paths: set[str]) -> pd.DataFrame:
    """Parse a CSV while retaining only explicitly allowed video paths."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [row for row in reader if row["video_path"] in keep_paths]
    return pd.DataFrame(rows)


def main() -> None:
    folds = pd.read_csv(CORRECTED_FOLDS)
    oof = pd.read_csv(OOF)
    near = pd.read_csv(NEAR_DUP)

    out: dict = {}

    # ---- Training-only scope ----
    train = folds[folds["split"] == "train"].copy()
    out["scope"] = {
        "train_videos": int(len(train)),
        "train_source_groups": int(train["source_group"].nunique()),
        "train_components": int(train["component_id"].nunique()),
        "validation_rows_read": int((folds["split"] == "validation").sum()),
        "test_rows_read": int((folds["split"] == "test").sum()),
    }

    # ---- Class balance ----
    cls = train["label"].value_counts().to_dict()
    out["class_balance_train"] = {
        "Normal": int(cls.get("Normal", 0)),
        "Shoplifting": int(cls.get("Shoplifting", 0)),
        "imbalance_ratio_minority_to_majority": round(
            min(cls.get("Normal", 0), cls.get("Shoplifting", 0))
            / max(cls.get("Normal", 0), cls.get("Shoplifting", 0)),
            4,
        ),
    }

    # ---- Source-group structure (train only) ----
    g = train.groupby("source_group")
    group_sizes = g.size()
    group_labels = g["label"].agg(lambda s: tuple(sorted(set(s))))
    mixed_groups = [k for k, v in group_labels.items() if len(v) > 1]
    singleton_groups = [k for k, v in group_sizes.items() if v == 1]
    videos_in_mixed = int(train[train["source_group"].isin(mixed_groups)].shape[0])

    out["source_group_structure_train"] = {
        "unique_groups": int(train["source_group"].nunique()),
        "mixed_label_groups": len(mixed_groups),
        "videos_in_mixed_label_groups": videos_in_mixed,
        "singleton_groups": len(singleton_groups),
        "group_size_distribution": {
            str(k): int(v) for k, v in sorted(Counter(group_sizes.tolist()).items())
        },
        "largest_groups": [
            {"group": k, "videos": int(v), "labels": list(group_labels[k])}
            for k, v in group_sizes.sort_values(ascending=False).head(10).items()
        ],
    }

    # ---- Component structure (train only) ----
    cg = train.groupby("component_id")
    comp_sizes = cg.size()
    comp_labels = cg["label"].agg(lambda s: tuple(sorted(set(s))))
    comp_groups = cg["source_group"].nunique()
    mixed_comps = [k for k, v in comp_labels.items() if len(v) > 1]
    merged_comps = [k for k, v in comp_groups.items() if v > 1]

    out["component_structure_train"] = {
        "unique_components": int(train["component_id"].nunique()),
        "mixed_label_components": len(mixed_comps),
        "merged_near_duplicate_components": len(merged_comps),
        "merged_component_names": sorted(merged_comps),
        "component_size_distribution": {
            str(k): int(v) for k, v in sorted(Counter(comp_sizes.tolist()).items())
        },
    }

    # ---- OOF metrics (training-only corrected folds) ----
    y_true = oof["true_label"].astype(str).to_numpy()
    y_pred = oof["prediction"].astype(str).to_numpy()
    scores = oof["score"].astype(float).to_numpy()
    y_bin_true = (y_true == "Shoplifting").astype(int)
    y_bin_pred = (y_pred == "Shoplifting").astype(int)

    cm = confusion_matrix(y_bin_true, y_bin_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    out["oof_metrics_train"] = {
        "videos": int(len(oof)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 6),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "errors": int((y_true != y_pred).sum()),
        "fpr": round(fp / (fp + tn), 6) if (fp + tn) else None,
        "fnr": round(fn / (fn + tp), 6) if (fn + tp) else None,
    }

    # ---- Error concentration by component ----
    oof_comp = oof.groupby("component_id")
    comp_error = oof_comp["error"].agg(["sum", "count"])
    comp_error["rate"] = comp_error["sum"] / comp_error["count"]
    total_errors = int(oof["error"].sum())
    sorted_err = comp_error.sort_values("sum", ascending=False)
    top1 = int(sorted_err["sum"].head(1).sum())
    top3 = int(sorted_err["sum"].head(3).sum())
    top5 = int(sorted_err["sum"].head(5).sum())

    out["error_concentration_train"] = {
        "total_errors": total_errors,
        "components_with_errors": int((sorted_err["sum"] > 0).sum()),
        "components_total": int(len(sorted_err)),
        "top1_component_errors": top1,
        "top3_component_errors": top3,
        "top5_component_errors": top5,
        "top1_share": round(top1 / total_errors, 4) if total_errors else None,
        "top3_share": round(top3 / total_errors, 4) if total_errors else None,
        "top5_share": round(top5 / total_errors, 4) if total_errors else None,
        "top_error_components": [
            {
                "component": idx,
                "errors": int(row["sum"]),
                "videos": int(row["count"]),
                "rate": round(float(row["rate"]), 4),
            }
            for idx, row in sorted_err.head(10).iterrows()
        ],
    }

    # ---- Mixed vs pure component error rates ----
    oof["is_mixed"] = oof["component_id"].isin(mixed_comps)
    mixed = oof[oof["is_mixed"]]
    pure = oof[~oof["is_mixed"]]

    def rate(df: pd.DataFrame) -> dict:
        if len(df) == 0:
            return {"videos": 0, "errors": 0, "error_rate": None}
        return {
            "videos": int(len(df)),
            "errors": int(df["error"].sum()),
            "error_rate": round(float(df["error"].mean()), 6),
        }

    # group-balanced error (mean of per-component error rates)
    gbe = float((oof.groupby("component_id")["error"].mean()).mean())
    out["mixed_vs_pure_train"] = {
        "mixed": rate(mixed),
        "pure": rate(pure),
        "group_balanced_error_rate": round(gbe, 6),
    }

    # ---- Per-class OOF error direction ----
    out["per_class_oof_train"] = {
        "normal_total": int((y_true == "Normal").sum()),
        "normal_flagged_shoplifting_FP": int(
            ((y_true == "Normal") & (y_pred == "Shoplifting")).sum()
        ),
        "shoplifting_total": int((y_true == "Shoplifting").sum()),
        "shoplifting_missed_FN": int(
            ((y_true == "Shoplifting") & (y_pred == "Normal")).sum()
        ),
    }

    # ---- Score proximity to boundary ----
    abs_scores = np.abs(scores)
    err_mask = y_true != y_pred
    out["score_proximity_train"] = {
        "median_abs_score_errors": round(float(np.median(abs_scores[err_mask])), 4)
        if err_mask.any()
        else None,
        "median_abs_score_correct": round(float(np.median(abs_scores[~err_mask])), 4)
        if (~err_mask).any()
        else None,
        "errors_within_0.10": int((abs_scores[err_mask] <= 0.10).sum()),
        "errors_within_0.20": int((abs_scores[err_mask] <= 0.20).sum()),
        "errors_total": int(err_mask.sum()),
    }

    # ---- Fold spread ----
    fold_rows = []
    for fold, df in oof.groupby("fold"):
        fold_rows.append(
            {
                "fold": int(fold),
                "videos": int(len(df)),
                "macro_f1": round(
                    float(f1_score(df["true_label"], df["prediction"], average="macro")), 6
                ),
                "errors": int(df["error"].sum()),
            }
        )
    out["fold_spread_train"] = sorted(fold_rows, key=lambda r: r["fold"])

    # ---- Near-duplicate pairs (training-only view) ----
    near_train = near[
        ~near["split_a"].isin(["test"]) & ~near["split_b"].isin(["test"])
    ].copy()
    out["near_duplicates"] = {
        "total_pairs_in_artifact": int(len(near)),
        "pairs_touching_test_excluded_from_audit": int(len(near) - len(near_train)),
        "cross_label_pairs": int((near_train["label_a"] != near_train["label_b"]).sum()),
        "same_label_pairs": int((near_train["label_a"] == near_train["label_b"]).sum()),
        "cross_source_group_pairs": int(near_train["cross_source_group"].sum()),
        "cross_split_pairs": int(near_train["cross_split"].sum()),
        "min_cosine": round(float(near_train["cosine"].min()), 6) if len(near_train) else None,
        "max_cosine": round(float(near_train["cosine"].max()), 6) if len(near_train) else None,
    }

    # ---- Video metadata (training only) ----
    train_paths = set(train["video_path"].astype(str))
    labels = read_rows_for_paths(LABELS, train_paths)
    meta = train.merge(labels, on="video_path", how="left", suffixes=("", "_labels"))
    dur = pd.to_numeric(meta["duration_s"], errors="coerce")
    out["video_metadata_train"] = {
        "duration_min_s": round(float(dur.min()), 3),
        "duration_median_s": round(float(dur.median()), 3),
        "duration_max_s": round(float(dur.max()), 3),
        "all_readable": bool(meta["readable"].astype(str).str.lower().eq("true").all()),
        "resolutions": {
            f"{int(w)}x{int(h)}": int(c)
            for (w, h), c in Counter(
                zip(meta["width"].astype(int), meta["height"].astype(int))
            ).items()
        },
        "fps_values": {
            str(k): int(v) for k, v in Counter(meta["fps"].astype(float).round(3)).items()
        },
    }

    # ---- Duplicate checks within train ----
    dup_hash = int(meta["sample_hash"].duplicated().sum())
    same_size_groups = int(
        (meta.groupby("size_bytes").size() > 1).sum()
    )
    out["duplicate_checks_train"] = {
        "duplicate_sample_hashes": dup_hash,
        "same_size_file_groups": same_size_groups,
    }

    # ---- Label ambiguity proxy: mixed groups are where both labels share a scene ----
    out["label_quality_proxy_train"] = {
        "mixed_label_groups": len(mixed_groups),
        "videos_in_mixed_groups": videos_in_mixed,
        "share_of_train_in_mixed_groups": round(videos_in_mixed / len(train), 4),
        "mixed_group_error_rate": out["mixed_vs_pure_train"]["mixed"]["error_rate"],
        "pure_group_error_rate": out["mixed_vs_pure_train"]["pure"]["error_rate"],
    }

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
