"""Validation-only source-identity diagnostic using frozen features.

This experiment asks whether the frozen feature space contains information
about the source recording group. It does not train or tune a model, and it
does not select, score, inspect, or report test rows.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent

FEATURES_NPZ = PROJECT_ROOT / "data" / "processed" / "features.npz"
SPLITS_JSON = PROJECT_ROOT / "data" / "processed" / "splits.json"
MODEL_PIPELINE = PROJECT_ROOT / "models" / "baseline_pipeline.joblib"

EXPECTED_MODEL_SHA256 = (
    "cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8"
)
CLASS_NAMES = ("Normal", "Shoplifting")
DIAGNOSTIC_SPLITS = ("train", "validation")
EXPECTED_COUNTS = {
    "train": {"videos": 562, "groups": 193},
    "validation": {"videos": 114, "groups": 40},
}
N_PERMUTATIONS = 2000
N_BOOTSTRAP_RESAMPLES = 2000
NULL_SEED = 42
BOOTSTRAP_SEED = 43
ACCEPTANCE_MARGIN_PP = 10.0
TOP_K = 5


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def json_default(value):
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def load_split_features() -> dict:
    with np.load(FEATURES_NPZ, allow_pickle=False) as features:
        required = {"X", "y", "video_paths", "splits", "groups", "feature_dim"}
        missing = sorted(required.difference(features.files))
        if missing:
            raise ValueError(f"features.npz missing arrays: {missing}")

        all_paths = np.asarray(features["video_paths"]).astype(str)
        all_splits = np.asarray(features["splits"]).astype(str)
        all_features = np.asarray(features["X"], dtype=np.float32)
        all_labels = np.asarray(features["y"]).astype(str)
        all_groups = np.asarray(features["groups"]).astype(str)
        feature_dim = int(np.asarray(features["feature_dim"]).item())

    keep = np.isin(all_splits, DIAGNOSTIC_SPLITS)
    if np.any(all_splits[keep] == "test"):
        raise ValueError("A test row was selected")
    if set(all_splits[keep]) != set(DIAGNOSTIC_SPLITS):
        raise ValueError(f"Unexpected selected splits: {sorted(set(all_splits[keep]))}")

    paths = all_paths[keep]
    splits = all_splits[keep]
    X = all_features[keep]
    y = all_labels[keep]
    groups = all_groups[keep]

    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate video paths in selected features")
    if X.shape != (len(paths), feature_dim):
        raise ValueError(f"Unexpected selected feature shape: {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("Selected features contain non-finite values")
    if set(y) != set(CLASS_NAMES):
        raise ValueError(f"Unexpected labels: {sorted(set(y))}")

    manifest = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    train_groups = set(manifest["splits"]["train"]["groups"])
    validation_groups = set(manifest["splits"]["validation"]["groups"])
    test_groups = set(manifest["splits"]["test"]["groups"])
    if train_groups & validation_groups:
        raise ValueError("Train and validation share source groups")
    if validation_groups & test_groups:
        raise ValueError("Validation and test share source groups")
    if train_groups & test_groups:
        raise ValueError("Train and test share source groups")

    result = {}
    for split in DIAGNOSTIC_SPLITS:
        mask = splits == split
        split_paths = paths[mask]
        split_groups = groups[mask]
        split_y = y[mask]
        split_X = X[mask]

        expected_paths = set(manifest["splits"][split]["videos"])
        expected_group_set = set(manifest["splits"][split]["groups"])
        expected_videos = EXPECTED_COUNTS[split]["videos"]
        expected_groups = EXPECTED_COUNTS[split]["groups"]

        if len(split_paths) != expected_videos:
            raise ValueError(
                f"{split}: expected {expected_videos} videos, found {len(split_paths)}"
            )
        if len(set(split_paths)) != len(split_paths):
            raise ValueError(f"{split}: duplicate video paths")
        if set(split_paths) != expected_paths:
            raise ValueError(f"{split}: selected paths do not match splits.json")
        if set(split_groups) != expected_group_set:
            raise ValueError(f"{split}: selected groups do not match splits.json")
        if len(set(split_groups)) != expected_groups:
            raise ValueError(
                f"{split}: expected {expected_groups} groups, "
                f"found {len(set(split_groups))}"
            )
        if set(split_y) != set(CLASS_NAMES):
            raise ValueError(f"{split}: unexpected labels")

        result[split] = {
            "X": split_X,
            "y": split_y,
            "paths": split_paths,
            "groups": split_groups,
            "feature_dim": feature_dim,
        }

    unique_groups = set(result["train"]["groups"]) | set(result["validation"]["groups"])
    if len(unique_groups) != (
        EXPECTED_COUNTS["train"]["groups"] + EXPECTED_COUNTS["validation"]["groups"]
    ):
        raise ValueError("Train and validation group counts are inconsistent")

    return {
        "splits": result,
        "test_videos_selected": 0,
        "test_videos_scored": 0,
        "feature_dim": feature_dim,
    }


def normalized_features(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero-norm feature vector found")
    return (X / norms).astype(np.float32, copy=False)


def evaluate_group_identification(
    unit: np.ndarray,
    group_labels: np.ndarray,
    group_order: np.ndarray,
) -> dict:
    group_to_index = {group: index for index, group in enumerate(group_order)}
    group_index = np.array([group_to_index[group] for group in group_labels], dtype=int)
    n_videos = len(unit)
    n_groups = len(group_order)

    group_sums = np.zeros((n_groups, unit.shape[1]), dtype=np.float32)
    np.add.at(group_sums, group_index, unit)
    group_counts = np.bincount(group_index, minlength=n_groups)
    sum_norms = np.linalg.norm(group_sums, axis=1)
    if np.any(sum_norms == 0):
        raise ValueError("A group centroid has zero norm")

    base_scores = (unit @ group_sums.T) / sum_norms[None, :]
    rows = np.arange(n_videos)
    own_base_scores = base_scores[rows, group_index]
    eligible = group_counts[group_index] > 1

    loo_vectors = group_sums[group_index] - unit
    loo_norms = np.linalg.norm(loo_vectors, axis=1)
    loo_scores = np.divide(
        own_base_scores * sum_norms[group_index] - 1.0,
        loo_norms,
        out=np.full(n_videos, np.nan, dtype=np.float32),
        where=eligible & (loo_norms > 0),
    )
    if np.any(eligible & (loo_norms == 0)):
        raise ValueError("A leave-one-out group centroid has zero norm")

    scores = base_scores.copy()
    scores[rows, group_index] = np.where(eligible, loo_scores, np.nan)

    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty_like(order)
    ranks[rows[:, None], order] = np.arange(1, n_groups + 1)[None, :]
    own_rank = ranks[rows, group_index]
    best_index = order[:, 0]

    top1_correct = (own_rank == 1) & eligible
    top5_available = n_groups >= TOP_K
    top5_correct = (own_rank <= TOP_K) & eligible if top5_available else np.zeros(
        n_videos, dtype=bool
    )

    group_top1 = []
    group_top5 = []
    evaluated_videos = 0
    for group_position in range(n_groups):
        in_group = group_labels == group_order[group_position]
        evaluable = in_group & eligible
        if not np.any(evaluable):
            continue
        evaluated_videos += int(evaluable.sum())
        group_top1.append(float(top1_correct[evaluable].mean()))
        if top5_available:
            group_top5.append(float(top5_correct[evaluable].mean()))

    return {
        "scores": scores,
        "group_index": group_index,
        "group_counts": group_counts,
        "eligible": eligible,
        "own_rank": own_rank,
        "top1_correct": top1_correct,
        "top5_correct": top5_correct,
        "best_index": best_index,
        "group_balanced_top1": float(np.mean(group_top1)) if group_top1 else float("nan"),
        "group_balanced_top5": (
            float(np.mean(group_top5)) if top5_available and group_top5 else float("nan")
        ),
        "evaluated_videos": evaluated_videos,
        "evaluated_groups": len(group_top1),
        "candidate_groups": n_groups,
        "top5_available": top5_available,
    }


def build_video_and_group_frames(split: str, data: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    unit = normalized_features(data["X"])
    group_order = np.array(sorted(set(data["groups"])))
    result = evaluate_group_identification(unit, data["groups"], group_order)

    rows = []
    for index, path in enumerate(data["paths"]):
        group_position = result["group_index"][index]
        group_id = group_order[group_position]
        group_size = int(result["group_counts"][group_position])
        eligible = bool(result["eligible"][index])
        if eligible:
            best_position = int(result["best_index"][index])
            own_score = float(result["scores"][index, group_position])
            best_other_position = next(
                (
                    position
                    for position in np.argsort(-result["scores"][index], kind="stable")
                    if position != group_position
                ),
                None,
            )
            best_other_score = (
                float(result["scores"][index, best_other_position])
                if best_other_position is not None
                else float("nan")
            )
            predicted_group = str(group_order[best_position])
            own_rank = int(result["own_rank"][index])
            top1_correct = bool(result["top1_correct"][index])
            top5_correct = (
                bool(result["top5_correct"][index])
                if result["top5_available"]
                else pd.NA
            )
            best_other_group = (
                str(group_order[best_other_position])
                if best_other_position is not None
                else ""
            )
            own_minus_best_other = (
                own_score - best_other_score
                if best_other_position is not None
                else float("nan")
            )
        else:
            group_position = None
            own_score = float("nan")
            best_other_score = float("nan")
            predicted_group = ""
            own_rank = pd.NA
            top1_correct = pd.NA
            top5_correct = pd.NA
            best_other_group = ""
            own_minus_best_other = float("nan")

        rows.append(
            {
                "split": split,
                "video_path": str(path),
                "source_group": str(group_id),
                "true_label": str(data["y"][index]),
                "group_size": group_size,
                "eligible": eligible,
                "predicted_group_top1": predicted_group,
                "own_group_rank": own_rank,
                "top1_correct": top1_correct,
                "top5_correct": top5_correct,
                "own_group_cosine": own_score,
                "best_other_group": best_other_group,
                "best_other_cosine": best_other_score,
                "own_minus_best_other": own_minus_best_other,
            }
        )

    per_video = pd.DataFrame(rows)

    group_rows = []
    for group_position, group_id in enumerate(group_order):
        subset = per_video[per_video["source_group"] == group_id]
        evaluable = subset[subset["eligible"]]
        group_rows.append(
            {
                "split": split,
                "source_group": str(group_id),
                "n_videos": int(len(subset)),
                "normal_count": int((subset["true_label"] == "Normal").sum()),
                "shoplifting_count": int(
                    (subset["true_label"] == "Shoplifting").sum()
                ),
                "mixed_label_group": bool(subset["true_label"].nunique() > 1),
                "evaluation_eligible": bool(len(evaluable) > 0),
                "evaluated_videos": int(len(evaluable)),
                "top1_correct": int(evaluable["top1_correct"].fillna(False).sum()),
                "top5_correct": int(evaluable["top5_correct"].fillna(False).sum()),
                "group_top1_accuracy": (
                    float(evaluable["top1_correct"].mean()) if len(evaluable) else float("nan")
                ),
                "group_top5_accuracy": (
                    float(evaluable["top5_correct"].mean())
                    if len(evaluable) and result["top5_available"]
                    else float("nan")
                ),
                "mean_own_group_cosine": (
                    float(evaluable["own_group_cosine"].mean())
                    if len(evaluable)
                    else float("nan")
                ),
            }
        )
    per_group = pd.DataFrame(group_rows)
    return per_video, per_group


def shuffled_null(
    unit: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    group_order: np.ndarray,
    split: str,
    n_permutations: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    observed_sets = set(group_order)
    rows = []

    for permutation_index in range(n_permutations):
        permuted_groups = rng.permutation(groups)
        if set(permuted_groups) != observed_sets:
            raise ValueError("Shuffling changed the candidate group set")
        metrics = evaluate_group_identification(unit, permuted_groups, group_order)
        rows.append(
            {
                "split": split,
                "permutation": permutation_index,
                "top1_group_balanced": metrics["group_balanced_top1"],
                "top5_group_balanced": metrics["group_balanced_top5"],
                "evaluated_videos": metrics["evaluated_videos"],
                "evaluated_groups": metrics["evaluated_groups"],
                "candidate_groups": metrics["candidate_groups"],
            }
        )

    return pd.DataFrame(rows)


def pairwise_similarity_summary(
    unit: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    split: str,
    n_resamples: int,
    seed: int,
) -> tuple[pd.DataFrame, dict]:
    group_order = np.array(sorted(set(groups)))
    group_to_index = {group: index for index, group in enumerate(group_order)}
    group_index = np.array([group_to_index[group] for group in groups], dtype=int)

    similarity = unit @ unit.T
    left, right = np.triu_indices(len(unit), k=1)
    pair_similarity = similarity[left, right].astype(float)
    same_group = groups[left] == groups[right]
    same_label = y[left] == y[right]

    within_mask = same_group & ~same_label
    cross_mask = ~same_group & same_label

    within_similarity = pair_similarity[within_mask]
    cross_similarity = pair_similarity[cross_mask]
    within_group_index = group_index[left[within_mask]]
    cross_left_group = group_index[left[cross_mask]]
    cross_right_group = group_index[right[cross_mask]]

    if len(within_similarity) == 0 or len(cross_similarity) == 0:
        raise ValueError(f"{split}: missing a required pairwise comparison")

    observed_within = float(within_similarity.mean())
    observed_cross = float(cross_similarity.mean())
    observed_difference = observed_within - observed_cross

    rng = np.random.default_rng(seed)
    bootstrap = []
    n_groups = len(group_order)
    for resample_index in range(n_resamples):
        sampled_groups = rng.integers(0, n_groups, size=n_groups)
        frequencies = np.bincount(sampled_groups, minlength=n_groups).astype(float)

        within_weights = frequencies[within_group_index]
        cross_weights = (
            frequencies[cross_left_group] * frequencies[cross_right_group]
        )
        within_denominator = float(within_weights.sum())
        cross_denominator = float(cross_weights.sum())

        if within_denominator == 0 or cross_denominator == 0:
            continue

        within_mean = float(
            np.dot(within_weights, within_similarity) / within_denominator
        )
        cross_mean = float(
            np.dot(cross_weights, cross_similarity) / cross_denominator
        )
        bootstrap.append(
            {
                "resample": resample_index,
                "same_group_cross_label_mean": within_mean,
                "different_group_same_label_mean": cross_mean,
                "difference": within_mean - cross_mean,
            }
        )

    bootstrap_frame = pd.DataFrame(bootstrap)
    if bootstrap_frame.empty:
        raise RuntimeError(f"{split}: all pairwise bootstrap resamples were invalid")
    if len(bootstrap_frame) < n_resamples:
        raise RuntimeError(
            f"{split}: only {len(bootstrap_frame)} of {n_resamples} "
            "pairwise bootstrap resamples were valid"
        )

    difference_values = bootstrap_frame["difference"].to_numpy(dtype=float)
    within_values = bootstrap_frame["same_group_cross_label_mean"].to_numpy(dtype=float)
    cross_values = bootstrap_frame[
        "different_group_same_label_mean"
    ].to_numpy(dtype=float)

    summary_rows = [
        {
            "split": split,
            "comparison": "same_group_cross_label",
            "n_pairs": int(len(within_similarity)),
            "n_groups": int(len(set(within_group_index))),
            "mean_cosine": observed_within,
            "median_cosine": float(np.median(within_similarity)),
            "bootstrap_mean": float(np.mean(within_values)),
            "bootstrap_ci95_low": float(np.percentile(within_values, 2.5)),
            "bootstrap_ci95_high": float(np.percentile(within_values, 97.5)),
        },
        {
            "split": split,
            "comparison": "different_group_same_label",
            "n_pairs": int(len(cross_similarity)),
            "n_groups": int(
                len(set(cross_left_group.tolist()) | set(cross_right_group.tolist()))
            ),
            "mean_cosine": observed_cross,
            "median_cosine": float(np.median(cross_similarity)),
            "bootstrap_mean": float(np.mean(cross_values)),
            "bootstrap_ci95_low": float(np.percentile(cross_values, 2.5)),
            "bootstrap_ci95_high": float(np.percentile(cross_values, 97.5)),
        },
        {
            "split": split,
            "comparison": "difference",
            "n_pairs": int(len(within_similarity) + len(cross_similarity)),
            "n_groups": int(len(group_order)),
            "mean_cosine": observed_difference,
            "median_cosine": float("nan"),
            "bootstrap_mean": float(np.mean(difference_values)),
            "bootstrap_ci95_low": float(np.percentile(difference_values, 2.5)),
            "bootstrap_ci95_high": float(np.percentile(difference_values, 97.5)),
        },
    ]

    summary = {
        "same_group_cross_label_mean": observed_within,
        "different_group_same_label_mean": observed_cross,
        "difference": observed_difference,
        "difference_bootstrap_mean": float(np.mean(difference_values)),
        "difference_ci95_low": float(np.percentile(difference_values, 2.5)),
        "difference_ci95_high": float(np.percentile(difference_values, 97.5)),
        "n_resamples_requested": int(n_resamples),
        "n_resamples_valid": int(len(bootstrap_frame)),
        "n_groups": int(n_groups),
        "n_within_pairs": int(len(within_similarity)),
        "n_cross_group_pairs": int(len(cross_similarity)),
        "within_pairs_groups": int(len(set(within_group_index))),
        "method": (
            "Group-clustered bootstrap. Source groups are resampled with "
            "replacement; within-group cross-label pairs are weighted by the "
            "sampled frequency of their group, and different-group same-label "
            "pairs are weighted by the product of the sampled frequencies of "
            "their two distinct original groups."
        ),
    }
    return pd.DataFrame(summary_rows), summary


def null_summary(frame: pd.DataFrame, observed_value: float) -> dict:
    values = frame["top1_group_balanced"].to_numpy(dtype=float)
    top5_values = frame["top5_group_balanced"].to_numpy(dtype=float)
    top5_values = top5_values[np.isfinite(top5_values)]
    return {
        "n_permutations": int(len(values)),
        "top1_mean": float(np.mean(values)),
        "top1_median": float(np.median(values)),
        "top1_sd": float(np.std(values, ddof=1)),
        "top1_ci95_low": float(np.percentile(values, 2.5)),
        "top1_ci95_high": float(np.percentile(values, 97.5)),
        "top1_percentile95": float(np.percentile(values, 95)),
        "top1_max": float(np.max(values)),
        "top1_empirical_p": float(
            (1 + np.sum(values >= observed_value)) / (len(values) + 1)
        ),
        "top5_mean": float(np.mean(top5_values)) if len(top5_values) else float("nan"),
        "top5_median": (
            float(np.median(top5_values)) if len(top5_values) else float("nan")
        ),
        "top5_percentile95": (
            float(np.percentile(top5_values, 95)) if len(top5_values) else float("nan")
        ),
    }


def observed_summary(split: str, per_video: pd.DataFrame, per_group: pd.DataFrame) -> dict:
    evaluable = per_video[per_video["eligible"]]
    candidates = int(per_video["source_group"].nunique())
    group_count = int(per_group["evaluation_eligible"].sum())
    top1 = float(evaluable["top1_correct"].mean())
    top5 = (
        float(evaluable["top5_correct"].mean())
        if candidates >= TOP_K
        else float("nan")
    )
    return {
        "videos": int(len(per_video)),
        "groups": candidates,
        "evaluated_videos": int(len(evaluable)),
        "evaluated_groups": group_count,
        "excluded_singleton_videos": int((~per_video["eligible"]).sum()),
        "excluded_singleton_groups": int(
            per_group.loc[~per_group["evaluation_eligible"], "source_group"].nunique()
        ),
        "group_balanced_top1": top1,
        "group_balanced_top5": top5,
        "uniform_chance_top1": float(1.0 / candidates),
        "uniform_chance_top5": (
            float(TOP_K / candidates) if candidates >= TOP_K else float("nan")
        ),
        "top1_correct_videos": int(evaluable["top1_correct"].sum()),
        "top5_correct_videos": int(evaluable["top5_correct"].fillna(False).sum()),
    }


def write_report(payload: dict) -> None:
    lines = [
        "# Source identity diagnostic",
        "",
        f"Generated: `{payload['created_utc']}`",
        "",
        "## Purpose",
        "",
        "Test whether the frozen 1024-d feature space encodes source-recording identity "
        "more strongly than chance, and whether same-group cross-label similarity "
        "exceeds different-group same-label similarity.",
        "",
        "## Scope and data isolation",
        "",
        "- Splits analyzed: **train and validation only**",
        "- Test rows selected: **0**",
        "- Test rows scored or evaluated: **0**",
        "- Model retrained or modified: **no**",
        "- Existing model, features, labels, splits, reports, or experiment outputs modified: **no**",
        "",
        "## Method",
        "",
        "- Features were L2-normalized and compared by cosine similarity.",
        "- Each source group centroid is the mean of its normalized video features.",
        "- For an evaluated video, its own-group centroid excludes that video; other "
        "group centroids use all videos in the split.",
        "- Candidate groups are all groups in the split. Singleton groups cannot be "
        "leave-one-out evaluated but remain candidate centroids for other videos.",
        "- Group-balanced top-1 and top-5 average recall equally across evaluable groups.",
        "- The shuffled null permutes group labels across videos within a split, "
        "preserving the group-size multiset, then recomputes centroids and identification.",
        "- The pairwise-similarity null resamples whole source groups with replacement.",
        "",
        "## Identification results",
        "",
        "| Split | Videos | Groups | Evaluated videos | Evaluated groups | Top-1 | Top-5 | Uniform top-1 | Uniform top-5 | Null top-1 95th | Top-1 excess | Null p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for split in DIAGNOSTIC_SPLITS:
        observed = payload["observed"][split]
        null = payload["null"][split]
        lines.append(
            f"| {split.title()} | {observed['videos']} | {observed['groups']} | "
            f"{observed['evaluated_videos']} | {observed['evaluated_groups']} | "
            f"{observed['group_balanced_top1']:.4f} | "
            f"{observed['group_balanced_top5']:.4f} | "
            f"{observed['uniform_chance_top1']:.4f} | "
            f"{observed['uniform_chance_top5']:.4f} | "
            f"{null['top1_percentile95']:.4f} | "
            f"{100 * (observed['group_balanced_top1'] - null['top1_percentile95']):+.2f} pp | "
            f"{null['top1_empirical_p']:.4f} |"
        )

    validation = payload["observed"]["validation"]
    validation_null = payload["null"]["validation"]
    validation_pairs = payload["pairwise"]["validation"]
    pairwise_frame = pd.DataFrame(payload["pairwise_frame"])
    lines.extend(
        [
            "",
            "## Pairwise similarity",
            "",
            "| Split | Comparison | Pairs | Groups | Mean cosine | Median cosine | Bootstrap 95% CI |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for split in DIAGNOSTIC_SPLITS:
        summary = payload["pairwise"][split]
        for comparison, label in (
            ("same_group_cross_label_mean", "Same group, different label"),
            ("different_group_same_label_mean", "Different group, same label"),
        ):
            pair_row = pairwise_frame[
                (pairwise_frame["split"] == split)
                & (pairwise_frame["comparison"] == payload["pairwise_comparison_keys"][comparison])
            ].iloc[0]
            lines.append(
                f"| {split.title()} | {label} | {int(pair_row['n_pairs'])} | "
                f"{int(pair_row['n_groups'])} | {pair_row['mean_cosine']:.4f} | "
                f"{pair_row['median_cosine']:.4f} | "
                f"[{pair_row['bootstrap_ci95_low']:.4f}, {pair_row['bootstrap_ci95_high']:.4f}] |"
            )
        lines.append(
            f"| {split.title()} | Difference (same-group cross-label minus "
            f"different-group same-label) | {summary['n_within_pairs'] + summary['n_cross_group_pairs']} | "
            f"{summary['n_groups']} | {summary['difference']:+.4f} | - | "
            f"[{summary['difference_ci95_low']:+.4f}, "
            f"{summary['difference_ci95_high']:+.4f}] |"
        )

    acceptance = payload["acceptance"]
    lines.extend(
        [
            "",
            "## Acceptance",
            "",
            "- Validation top-1 must exceed the shuffled-null 95th percentile by at "
            f"least **{ACCEPTANCE_MARGIN_PP:.1f} percentage points**.",
            "- The 95% group-bootstrap interval for same-group cross-label minus "
            "different-group same-label mean cosine must be entirely above zero.",
            "",
            f"- Validation top-1: **{validation['group_balanced_top1']:.4f}**",
            f"- Shuffled-null 95th percentile: **{validation_null['top1_percentile95']:.4f}**",
            f"- Excess: **{acceptance['top1_excess_pp']:+.2f} pp**",
            f"- Pairwise difference: **{validation_pairs['difference']:+.4f}**",
            f"- Pairwise 95% CI: **[{validation_pairs['difference_ci95_low']:+.4f}, "
            f"{validation_pairs['difference_ci95_high']:+.4f}]**",
            "",
            f"**Verdict: `{acceptance['verdict']}`**",
            "",
        ]
    )

    if acceptance["accepted"]:
        lines.append(
            "The validation evidence supports the statement that source-group identity "
            "is strongly represented in the frozen feature space. This is a known-group, "
            "transductive diagnostic; it does not establish causality or prove that a "
            "source-invariance method will improve classification."
        )
    else:
        lines.append(
            "The validation evidence does not meet both pre-specified criteria. Source "
            "identity may still be present, but this diagnostic does not establish it "
            "strongly enough to justify a source-invariance intervention on this evidence."
        )

    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Source groups are filename-derived recording IDs, not verified source metadata.",
            "- The diagnostic is transductive and requires several clips per source group; "
            "singleton groups cannot be leave-one-out evaluated.",
            "- Known-group identification is not the same as generalization to unseen groups, "
            "cameras, scenes, or single-video inference.",
            "- Similarity is descriptive and does not prove that source identity causes errors.",
            "- Labels are dataset-provided video-level labels and were not independently verified.",
            "",
            "## Integrity",
            "",
            f"- Frozen model SHA256 before: `{payload['integrity']['frozen_model_sha256_before']}`",
            f"- Frozen model SHA256 after: `{payload['integrity']['frozen_model_sha256_after']}`",
            f"- Model unchanged: **{payload['integrity']['model_unchanged']}**",
            "- Selected paths exactly match the train and validation entries in `splits.json`.",
            "- Train, validation, and test source groups are disjoint.",
            "- No test row was selected, scored, evaluated, or reported.",
            "",
            "## Outputs",
            "",
            f"- `{payload['outputs']['metrics_json']}`",
            f"- `{payload['outputs']['per_video_csv']}`",
            f"- `{payload['outputs']['group_summary_csv']}`",
            f"- `{payload['outputs']['pairwise_similarity_csv']}`",
            f"- `{payload['outputs']['shuffled_null_csv']}`",
            f"- `{payload['outputs']['report_md']}`",
            "",
        ]
    )

    (EXPERIMENT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    started = time.perf_counter()
    model_sha_before = sha256_file(MODEL_PIPELINE)
    if model_sha_before != EXPECTED_MODEL_SHA256:
        raise SystemExit(
            f"Frozen model hash mismatch before diagnostic: {model_sha_before}"
        )

    loaded = load_split_features()
    per_video_frames = []
    per_group_frames = []
    null_frames = []
    pairwise_frames = []
    observed = {}
    null = {}
    pairwise = {}

    for split_index, split in enumerate(DIAGNOSTIC_SPLITS):
        print(f"Evaluating {split} source identification...", flush=True)
        data = loaded["splits"][split]
        total_started = time.perf_counter()
        per_video, per_group = build_video_and_group_frames(split, data)
        observed[split] = observed_summary(split, per_video, per_group)
        print(
            f"  observed top-1={observed[split]['group_balanced_top1']:.4f}, "
            f"top-5={observed[split]['group_balanced_top5']:.4f}",
            flush=True,
        )
        per_video_frames.append(per_video)
        per_group_frames.append(per_group)

        unit = normalized_features(data["X"])
        group_order = np.array(sorted(set(data["groups"])))
        print(f"  running {N_PERMUTATIONS} shuffled-label permutations...", flush=True)
        null_frame = shuffled_null(
            unit,
            data["y"],
            data["groups"],
            group_order,
            split,
            N_PERMUTATIONS,
            NULL_SEED + split_index,
        )
        null[split] = null_summary(
            null_frame, observed[split]["group_balanced_top1"]
        )
        null_frames.append(null_frame)

        print("  running group-clustered pairwise bootstrap...", flush=True)
        pair_frame, pair_summary = pairwise_similarity_summary(
            unit,
            data["y"],
            data["groups"],
            split,
            N_BOOTSTRAP_RESAMPLES,
            BOOTSTRAP_SEED + split_index,
        )
        pairwise[split] = pair_summary
        pairwise_frames.append(pair_frame)
        print(
            f"  pairwise difference={pair_summary['difference']:+.4f}, "
            f"95% CI=[{pair_summary['difference_ci95_low']:+.4f}, "
            f"{pair_summary['difference_ci95_high']:+.4f}]",
            flush=True,
        )
        print(
            f"  {split} finished in {time.perf_counter() - total_started:.1f}s",
            flush=True,
        )

    top1_excess = (
        observed["validation"]["group_balanced_top1"]
        - null["validation"]["top1_percentile95"]
    )
    top1_excess_pp = 100.0 * top1_excess
    pair_ci_low = pairwise["validation"]["difference_ci95_low"]
    accepted = (
        top1_excess_pp >= ACCEPTANCE_MARGIN_PP
        and pair_ci_low > 0.0
    )
    verdict = "supported" if accepted else "not_supported"

    model_sha_after = sha256_file(MODEL_PIPELINE)
    if model_sha_after != EXPECTED_MODEL_SHA256:
        raise SystemExit(
            f"Frozen model hash mismatch after diagnostic: {model_sha_after}"
        )

    per_video_frame = pd.concat(per_video_frames, ignore_index=True)
    per_group_frame = pd.concat(per_group_frames, ignore_index=True)
    null_frame = pd.concat(null_frames, ignore_index=True)
    pairwise_frame = pd.concat(pairwise_frames, ignore_index=True)

    per_video_frame.to_csv(
        EXPERIMENT_DIR / "source_identity_per_video.csv",
        index=False,
        lineterminator="\n",
    )
    per_group_frame.to_csv(
        EXPERIMENT_DIR / "source_identity_group_summary.csv",
        index=False,
        lineterminator="\n",
    )
    pairwise_frame.to_csv(
        EXPERIMENT_DIR / "pairwise_similarity_summary.csv",
        index=False,
        lineterminator="\n",
    )
    null_frame.to_csv(
        EXPERIMENT_DIR / "shuffled_null_distribution.csv",
        index=False,
        lineterminator="\n",
    )

    payload = {
        "experiment": "validation-only source identity diagnostic",
        "created_utc": utc_now(),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "method": {
            "feature_normalization": "L2 per video",
            "similarity": "cosine",
            "group_centroid": "mean of L2-normalized features",
            "own_group_centroid": "leave-one-out",
            "candidate_groups": "all groups in the split",
            "group_balanced_accuracy": True,
            "top_k": TOP_K,
            "top5_rule": "computed only when at least five candidate groups exist",
            "null": (
                "group labels permuted across videos within split, preserving "
                "the group-size multiset"
            ),
            "pairwise_bootstrap": pairwise["validation"]["method"],
            "n_permutations": N_PERMUTATIONS,
            "n_bootstrap_resamples": N_BOOTSTRAP_RESAMPLES,
            "null_seeds": {
                split: NULL_SEED + index
                for index, split in enumerate(DIAGNOSTIC_SPLITS)
            },
            "bootstrap_seeds": {
                split: BOOTSTRAP_SEED + index
                for index, split in enumerate(DIAGNOSTIC_SPLITS)
            },
        },
        "data_isolation": {
            "splits_analyzed": list(DIAGNOSTIC_SPLITS),
            "feature_dim": int(loaded["feature_dim"]),
            "test_videos_selected": int(loaded["test_videos_selected"]),
            "test_videos_scored": int(loaded["test_videos_scored"]),
            "test_predictions_written": 0,
            "test_metrics_computed": False,
            "model_retrained": False,
            "existing_outputs_modified": False,
        },
        "observed": observed,
        "null": null,
        "pairwise": pairwise,
        "pairwise_frame": pairwise_frame.to_dict(orient="records"),
        "pairwise_comparison_keys": {
            "same_group_cross_label_mean": "same_group_cross_label",
            "different_group_same_label_mean": "different_group_same_label",
        },
        "acceptance": {
            "criteria": {
                "validation_top1_excess_over_null95_pp": ACCEPTANCE_MARGIN_PP,
                "pairwise_difference_ci95_low_above_zero": True,
            },
            "top1_excess": float(top1_excess),
            "top1_excess_pp": float(top1_excess_pp),
            "pairwise_difference_ci95_low": float(pair_ci_low),
            "accepted": bool(accepted),
            "verdict": verdict,
            "note": (
                "Acceptance means source-group identity is strongly represented "
                "in this known-group diagnostic. It does not establish causality "
                "or guarantee that source-invariance methods improve classification."
            ),
        },
        "integrity": {
            "frozen_model_sha256_before": model_sha_before,
            "frozen_model_sha256_after": model_sha_after,
            "model_unchanged": (
                model_sha_before == model_sha_after == EXPECTED_MODEL_SHA256
            ),
            "selected_paths_match_splits_json": True,
            "train_validation_test_groups_disjoint": True,
            "features_finite": True,
            "selected_test_rows": 0,
        },
        "limitations": [
            "Source groups are filename-derived recording IDs.",
            "Known-group identification is not unseen-group generalization.",
            "Singleton groups cannot be leave-one-out evaluated.",
            "The diagnostic is transductive and requires multiple clips per group.",
            "Feature similarity is descriptive and does not prove causality.",
            "Labels are dataset-provided video-level labels.",
        ],
        "outputs": {
            "metrics_json": "experiments/source_identity_diagnostic/source_identity_metrics.json",
            "per_video_csv": "experiments/source_identity_diagnostic/source_identity_per_video.csv",
            "group_summary_csv": "experiments/source_identity_diagnostic/source_identity_group_summary.csv",
            "pairwise_similarity_csv": "experiments/source_identity_diagnostic/pairwise_similarity_summary.csv",
            "shuffled_null_csv": "experiments/source_identity_diagnostic/shuffled_null_distribution.csv",
            "report_md": "experiments/source_identity_diagnostic/report.md",
        },
    }

    (EXPERIMENT_DIR / "source_identity_metrics.json").write_text(
        json.dumps(payload, indent=2, default=json_default),
        encoding="utf-8",
    )
    write_report(payload)

    print("")
    print("Source identity diagnostic complete")
    for split in DIAGNOSTIC_SPLITS:
        print(
            f"  {split}: top-1={observed[split]['group_balanced_top1']:.4f}, "
            f"top-5={observed[split]['group_balanced_top5']:.4f}, "
            f"null95={null[split]['top1_percentile95']:.4f}"
        )
    print(
        f"  validation pairwise difference={pairwise['validation']['difference']:+.4f} "
        f"[{pairwise['validation']['difference_ci95_low']:+.4f}, "
        f"{pairwise['validation']['difference_ci95_high']:+.4f}]"
    )
    print(f"  Verdict: {verdict}")
    print(f"  Model SHA unchanged: {payload['integrity']['model_unchanged']}")
    print(f"  Outputs: {EXPERIMENT_DIR}")
    print(f"  Elapsed: {payload['elapsed_seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
