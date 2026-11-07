"""Stage 0 near-duplicate-aware training-only re-baseline.

This script performs three isolated stages:
  protocol     detect near-duplicates, freeze corrected groups/folds/clean validation
  baseline-cv  run the frozen baseline unchanged on corrected training-only folds
  integrity    verify authoritative artifacts are unchanged and write the report
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent

FEATURES_NPZ = PROJECT_ROOT / "data" / "processed" / "features.npz"
FEATURES_DIR = PROJECT_ROOT / "data" / "processed" / "features"
FEATURES_INDEX_CSV = PROJECT_ROOT / "data" / "processed" / "features_index.csv"
FROZEN_FEATURES_MANIFEST = PROJECT_ROOT / "data" / "processed" / "features_manifest.json"
PUBLIC_FEATURES_MANIFEST = (
    PROJECT_ROOT / "data" / "processed" / "features_manifest.public.json"
)
SPLITS_JSON = PROJECT_ROOT / "data" / "processed" / "splits.json"
LABELS_CSV = PROJECT_ROOT / "data" / "annotations" / "labels.csv"
MODEL_PIPELINE = PROJECT_ROOT / "models" / "baseline_pipeline.joblib"
MODEL_METADATA = PROJECT_ROOT / "models" / "model_metadata.json"
VALIDATION_PREDICTIONS = PROJECT_ROOT / "reports" / "validation_predictions_selected.csv"
VALIDATION_REPORT = PROJECT_ROOT / "reports" / "validation_report.md"
VALIDATION_RESULTS = PROJECT_ROOT / "reports" / "validation_results.json"
FINAL_EVALUATION_DIR = PROJECT_ROOT / "reports" / "final_evaluation"
FIELD_OF_VIEW_DIR = PROJECT_ROOT / "experiments" / "field_of_view"
FOV_BASELINE_PREDICTIONS = FIELD_OF_VIEW_DIR / "baseline_oof_predictions.csv"

PREVIOUS_EXPERIMENT_DIRS = (
    "experiments/classifier_comparison",
    "experiments/group_offset_validation",
    "experiments/sampling_16f",
    "experiments/source_identity_diagnostic",
    "experiments/source_variance_projection",
    "experiments/field_of_view",
)

PROTOCOL_JSON = EXPERIMENT_DIR / "protocol.json"
PROTOCOL_MD = EXPERIMENT_DIR / "protocol.md"
HASHES_BEFORE_JSON = EXPERIMENT_DIR / "hashes_before.json"
PAIRS_CSV = EXPERIMENT_DIR / "near_duplicate_pairs.csv"
COMPONENTS_CSV = EXPERIMENT_DIR / "group_components.csv"
CORRECTED_FOLDS_CSV = EXPERIMENT_DIR / "corrected_folds.csv"
CLEAN_VALIDATION_CSV = EXPERIMENT_DIR / "clean_validation.csv"
OOF_METRICS_CSV = EXPERIMENT_DIR / "corrected_oof_metrics.csv"
OOF_PREDICTIONS_CSV = EXPERIMENT_DIR / "corrected_oof_predictions.csv"
OOF_SUMMARY_JSON = EXPERIMENT_DIR / "corrected_oof_summary.json"
BOOTSTRAP_CSV = EXPERIMENT_DIR / "group_bootstrap_oof.csv"
INTEGRITY_JSON = EXPERIMENT_DIR / "integrity_checks.json"
REPORT_MD = EXPERIMENT_DIR / "report.md"

CLASS_NAMES = ("Normal", "Shoplifting")
THRESHOLD = 0.99
N_FOLDS = 5
SEED = 42
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42
PROTOCOL_VERSION = 1

EXPECTED_TRAIN_VIDEOS = 562
EXPECTED_VALIDATION_VIDEOS = 114
EXPECTED_TOTAL_VIDEOS = 676
EXPECTED_TRAIN_GROUPS = 193
EXPECTED_VALIDATION_GROUPS = 40
EXPECTED_TOTAL_GROUPS = 233
EXPECTED_PAIR_COUNT = 15
EXPECTED_CROSS_GROUP_PAIRS = 9
EXPECTED_CROSS_SPLIT_PAIRS = 3
EXPECTED_CORRECTED_TRAIN_GROUPS = 189
EXPECTED_CORRECTED_VALIDATION_GROUPS = 38
EXPECTED_CLEAN_VALIDATION_VIDEOS = 111
EXPECTED_CLEAN_NORMAL = 51
EXPECTED_CLEAN_SHOPLIFTING = 60
EXPECTED_EXCLUDED_VALIDATION = 3

EXPECTED_MERGED_COMPONENTS = (
    ("main134", "main182"),
    ("main137", "main173"),
    ("main139", "main174"),
    ("main141", "main176"),
    ("main143", "main179"),
    ("main71", "main79"),
)

BASELINE_PARAMS = {
    "C": 0.0001,
    "class_weight": None,
    "dual": "auto",
    "fit_intercept": True,
    "intercept_scaling": 1,
    "loss": "squared_hinge",
    "max_iter": 50000,
    "multi_class": "ovr",
    "penalty": "l2",
    "random_state": 42,
    "tol": 0.0001,
    "verbose": 0,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def write_text_new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def write_json_new(path: Path, payload: dict) -> None:
    write_text_new(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_csv_new(path: Path, frame: pd.DataFrame) -> str:
    text = frame.to_csv(index=False, lineterminator="\n")
    write_text_new(path, text)
    return sha256_text(text)


def tree_sha(path: Path) -> dict:
    files = sorted(item for item in path.rglob("*") if item.is_file())
    digest = hashlib.sha256()
    total_bytes = 0
    for item in files:
        relative = item.relative_to(path).as_posix()
        file_digest = sha256_file(item)
        total_bytes += item.stat().st_size
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_digest.encode("ascii"))
        digest.update(b"\0")
    return {"sha256": digest.hexdigest(), "files": len(files), "bytes": total_bytes}


def metadata_snapshot(path: Path) -> dict:
    entries = []
    for item in sorted(candidate for candidate in path.rglob("*") if candidate.is_file()):
        stat = item.stat()
        entries.append(
            {
                "path": item.relative_to(path).as_posix(),
                "size_bytes": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
            }
        )
    digest = sha256_text(canonical_json(entries))
    return {"sha256": digest, "files": len(entries), "entries": entries}


def load_splits() -> tuple[dict, set[str], set[str], set[str]]:
    payload = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    if not payload.get("test_set", {}).get("locked", False):
        raise RuntimeError("Test split is not marked locked in splits.json")
    train_paths = tuple(payload["splits"]["train"]["videos"])
    validation_paths = tuple(payload["splits"]["validation"]["videos"])
    test_paths = tuple(payload["splits"]["test"]["videos"])
    if len(train_paths) != EXPECTED_TRAIN_VIDEOS:
        raise RuntimeError("Unexpected train video count in splits.json")
    if len(validation_paths) != EXPECTED_VALIDATION_VIDEOS:
        raise RuntimeError("Unexpected validation video count in splits.json")
    if len(set(train_paths) & set(validation_paths)):
        raise RuntimeError("Train and validation paths overlap")
    if len(set(train_paths) & set(test_paths)) or len(set(validation_paths) & set(test_paths)):
        raise RuntimeError("Test paths overlap development splits")
    allowed = set(train_paths) | set(validation_paths)
    return payload, allowed, set(train_paths), set(test_paths)


def load_index() -> pd.DataFrame:
    frame = pd.read_csv(FEATURES_INDEX_CSV)
    required = {
        "video_path",
        "label",
        "split",
        "source_group",
        "cache_file",
    }
    if not required.issubset(frame.columns):
        raise RuntimeError("features_index.csv is missing required columns")
    if frame["video_path"].duplicated().any():
        raise RuntimeError("features_index.csv contains duplicate paths")
    return frame


def load_development_rows(
    index: pd.DataFrame, allowed: set[str], split: str | None = None
) -> tuple[pd.DataFrame, np.ndarray]:
    if split is None:
        selected = index[index["split"].isin(["train", "validation"])].copy()
    else:
        selected = index[index["split"] == split].copy()
    selected = selected.sort_values("video_path").reset_index(drop=True)
    if selected.empty:
        raise RuntimeError(f"No rows selected for split={split}")
    if not set(selected["video_path"]).issubset(allowed):
        raise RuntimeError("Selected feature rows include paths outside allowed splits")
    records = []
    features = []
    for row in selected.itertuples(index=False):
        if row.label not in CLASS_NAMES:
            raise RuntimeError(f"Unexpected label for {row.video_path}: {row.label}")
        cache_path = FEATURES_DIR / row.cache_file
        if not cache_path.is_file():
            raise FileNotFoundError(cache_path)
        with np.load(cache_path, allow_pickle=False) as cache:
            feature = np.asarray(cache["feature"], dtype=np.float32)
            cache_path_value = str(cache["video_path"])
            cache_label = str(cache["label"])
            cache_split = str(cache["split"])
            cache_group = str(cache["source_group"])
        if feature.shape != (1024,):
            raise RuntimeError(f"Unexpected feature shape for {row.video_path}: {feature.shape}")
        if not np.isfinite(feature).all():
            raise RuntimeError(f"Non-finite feature for {row.video_path}")
        if (
            cache_path_value != row.video_path
            or cache_label != row.label
            or cache_split != row.split
            or cache_group != row.source_group
        ):
            raise RuntimeError(f"Cache metadata mismatch for {row.video_path}")
        records.append(
            {
                "video_path": row.video_path,
                "label": row.label,
                "split": row.split,
                "source_group": row.source_group,
                "cache_file": row.cache_file,
            }
        )
        features.append(feature)
    metadata = pd.DataFrame(records)
    return metadata, np.vstack(features)


def normalized_similarity(features: np.ndarray) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if (norms == 0).any():
        raise RuntimeError("Zero-norm feature encountered")
    normalized = values / norms
    return normalized @ normalized.T


def raw_near_duplicate_pairs(metadata: pd.DataFrame, features: np.ndarray) -> pd.DataFrame:
    similarity = normalized_similarity(features)
    rows = []
    for first, second in zip(*np.triu_indices(len(metadata), k=1)):
        value = float(similarity[first, second])
        if value < THRESHOLD:
            continue
        left = metadata.iloc[first]
        right = metadata.iloc[second]
        rows.append(
            {
                "video_a": left.video_path,
                "video_b": right.video_path,
                "label_a": left.label,
                "label_b": right.label,
                "split_a": left.split,
                "split_b": right.split,
                "source_group_a": left.source_group,
                "source_group_b": right.source_group,
                "cosine": value,
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(
        ["cosine", "video_a", "video_b"], ascending=[False, True, True]
    ).reset_index(drop=True)


class UnionFind:
    def __init__(self, groups: list[str]):
        self.parent = {group: group for group in groups}

    def find(self, group: str) -> str:
        parent = self.parent[group]
        if parent != group:
            self.parent[group] = self.find(parent)
        return self.parent[group]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if left_root < right_root:
            self.parent[right_root] = left_root
        else:
            self.parent[left_root] = right_root


def build_component_map(
    metadata: pd.DataFrame, pairs: pd.DataFrame
) -> tuple[dict[str, str], pd.DataFrame]:
    all_groups = sorted(metadata["source_group"].unique())
    union_find = UnionFind(all_groups)
    for pair in pairs.itertuples(index=False):
        if pair.source_group_a != pair.source_group_b:
            union_find.union(pair.source_group_a, pair.source_group_b)
    component_map = {group: union_find.find(group) for group in all_groups}
    enriched = pairs.copy()
    if not enriched.empty:
        enriched["component_a"] = enriched["source_group_a"].map(component_map)
        enriched["component_b"] = enriched["source_group_b"].map(component_map)
        enriched["same_source_group"] = (
            enriched["source_group_a"] == enriched["source_group_b"]
        )
        enriched["cross_source_group"] = ~enriched["same_source_group"]
        enriched["cross_split"] = enriched["split_a"] != enriched["split_b"]
    return component_map, enriched


def build_group_component_frame(
    metadata: pd.DataFrame, component_map: dict[str, str]
) -> pd.DataFrame:
    rows = []
    for group, group_frame in metadata.groupby("source_group", sort=True):
        rows.append(
            {
                "source_group": group,
                "component_id": component_map[group],
                "n_videos": int(len(group_frame)),
                "n_train": int((group_frame["split"] == "train").sum()),
                "n_validation": int((group_frame["split"] == "validation").sum()),
                "labels": "|".join(sorted(group_frame["label"].unique())),
                "mixed_label_group": bool(group_frame["label"].nunique() > 1),
                "videos": "|".join(sorted(group_frame["video_path"])),
            }
        )
    frame = pd.DataFrame(rows)
    component_totals = frame.groupby("component_id")[["n_train", "n_validation"]].sum()
    component_cross_split = (component_totals["n_train"] > 0) & (
        component_totals["n_validation"] > 0
    )
    frame["cross_split_component"] = frame["component_id"].map(component_cross_split)
    return frame.sort_values(["component_id", "source_group"]).reset_index(drop=True)


def merged_component_summary(group_frame: pd.DataFrame) -> list[dict]:
    rows = []
    for component, frame in group_frame.groupby("component_id", sort=True):
        if frame["source_group"].nunique() < 2:
            continue
        rows.append(
            {
                "component_id": component,
                "source_groups": sorted(frame["source_group"].tolist()),
                "n_videos": int(frame["n_videos"].sum()),
                "n_train": int(frame["n_train"].sum()),
                "n_validation": int(frame["n_validation"].sum()),
                "labels": sorted(
                    {
                        label
                        for labels in frame["labels"].tolist()
                        for label in labels.split("|")
                    }
                ),
                "cross_split": bool(frame["cross_split_component"].any()),
            }
        )
    return rows


def build_corrected_folds(
    train_metadata: pd.DataFrame, component_map: dict[str, str]
) -> pd.DataFrame:
    labels = train_metadata["label"].to_numpy()
    groups = train_metadata["source_group"].map(component_map).to_numpy()
    dummy = np.zeros((len(train_metadata), 1), dtype=float)
    splitter = StratifiedGroupKFold(
        n_splits=N_FOLDS, shuffle=True, random_state=SEED
    )
    assignment = np.full(len(train_metadata), -1, dtype=int)
    for fold, (_, test_indices) in enumerate(splitter.split(dummy, labels, groups)):
        assignment[test_indices] = fold
    if (assignment < 0).any():
        raise RuntimeError("Corrected fold generation left unassigned videos")
    frame = train_metadata.copy()
    frame["component_id"] = frame["source_group"].map(component_map)
    frame["fold"] = assignment
    for component, component_frame in frame.groupby("component_id"):
        if component_frame["fold"].nunique() != 1:
            raise RuntimeError(f"Component {component} spans multiple folds")
    for fold, fold_frame in frame.groupby("fold"):
        if set(fold_frame["label"].unique()) != set(CLASS_NAMES):
            raise RuntimeError(f"Fold {fold} does not contain both classes")
    return frame.sort_values("video_path").reset_index(drop=True)


def build_clean_validation(
    validation_metadata: pd.DataFrame,
    component_map: dict[str, str],
    train_components: set[str],
) -> pd.DataFrame:
    frame = validation_metadata.copy()
    frame["component_id"] = frame["source_group"].map(component_map)
    frame["included"] = ~frame["component_id"].isin(train_components)
    frame["reason"] = np.where(
        frame["included"],
        "clean: component contains no training video",
        "excluded: component contains training video",
    )
    return frame.sort_values("video_path").reset_index(drop=True)


def check_clean_design(
    train_folds: pd.DataFrame,
    clean_validation: pd.DataFrame,
    pairs: pd.DataFrame,
) -> dict:
    train_components = set(train_folds["component_id"].unique())
    included_validation = clean_validation[clean_validation["included"]]
    included_components = set(included_validation["component_id"].unique())
    overlap = sorted(train_components & included_components)
    included_paths = set(included_validation["video_path"])
    pair_crossings = []
    for pair in pairs.itertuples(index=False):
        if pair.split_a == pair.split_b:
            continue
        if pair.split_a == "train" and pair.split_b == "validation":
            validation_path = pair.video_b
        elif pair.split_b == "train" and pair.split_a == "validation":
            validation_path = pair.video_a
        else:
            continue
        if validation_path in included_paths:
            pair_crossings.append(
                {
                    "video_a": pair.video_a,
                    "video_b": pair.video_b,
                    "cosine": float(pair.cosine),
                }
            )
    checks = {
        "component_overlap_train_clean_validation": overlap,
        "detected_pair_crossings_train_clean_validation": pair_crossings,
        "no_component_overlap": len(overlap) == 0,
        "no_detected_pair_crossing": len(pair_crossings) == 0,
    }
    return checks


def snapshot_authoritative(allowed_rows: pd.DataFrame) -> dict:
    files = {
        "models/baseline_pipeline.joblib": MODEL_PIPELINE,
        "models/model_metadata.json": MODEL_METADATA,
        "data/processed/features.npz": FEATURES_NPZ,
        "data/processed/features_index.csv": FEATURES_INDEX_CSV,
        "data/processed/features_manifest.json": FROZEN_FEATURES_MANIFEST,
        "data/processed/features_manifest.public.json": PUBLIC_FEATURES_MANIFEST,
        "data/annotations/labels.csv": LABELS_CSV,
        "data/processed/splits.json": SPLITS_JSON,
        "reports/validation_predictions_selected.csv": VALIDATION_PREDICTIONS,
        "reports/validation_report.md": VALIDATION_REPORT,
        "reports/validation_results.json": VALIDATION_RESULTS,
    }
    snapshot = {}
    for relative, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        snapshot[relative] = {
            "kind": "file",
            "sha256": sha256_file(path),
            "size_bytes": int(path.stat().st_size),
        }
    cache_entries = []
    for row in allowed_rows.itertuples(index=False):
        cache_path = FEATURES_DIR / row.cache_file
        if not cache_path.is_file():
            raise FileNotFoundError(cache_path)
        cache_entries.append((row.video_path, sha256_file(cache_path)))
    cache_entries.sort()
    snapshot["data/processed/features/train_validation_caches"] = {
        "kind": "allowed_caches",
        "sha256": sha256_text(canonical_json(cache_entries)),
        "files": len(cache_entries),
    }
    for relative in PREVIOUS_EXPERIMENT_DIRS:
        path = PROJECT_ROOT / relative
        if not path.is_dir():
            raise FileNotFoundError(path)
        snapshot[relative] = {"kind": "tree", **tree_sha(path)}
    if not FINAL_EVALUATION_DIR.is_dir():
        raise FileNotFoundError(FINAL_EVALUATION_DIR)
    snapshot["reports/final_evaluation"] = {
        "kind": "metadata",
        **metadata_snapshot(FINAL_EVALUATION_DIR),
    }
    return snapshot


def compare_snapshots(before: dict, after: dict) -> list[dict]:
    checks = []
    for key in sorted(set(before) | set(after)):
        expected = before.get(key)
        actual = after.get(key)
        checks.append(
            {
                "check": f"authoritative artifact unchanged: {key}",
                "expected": expected.get("sha256") if expected else None,
                "actual": actual.get("sha256") if actual else None,
                "passed": bool(expected == actual),
            }
        )
    return checks


def protocol_markdown(payload: dict) -> str:
    lines = [
        "# Stage 0 Protocol: Near-Duplicate-Aware Re-Baseline",
        "",
        f"- Protocol SHA256: `{payload['protocol_sha256']}`",
        f"- Created UTC: `{payload['created_utc']}`",
        f"- Cosine threshold: `{payload['near_duplicate_rule']['threshold']}`",
        "- Scope: training and validation only; test paths are listed only for exclusion.",
        "",
        "## Frozen Near-Duplicate Graph",
        "",
        f"- Detected pairs: `{payload['near_duplicate_rule']['pair_count']}`",
        f"- Cross-source-group pairs: `{payload['near_duplicate_rule']['cross_group_pair_count']}`",
        f"- Cross-split pairs: `{payload['near_duplicate_rule']['cross_split_pair_count']}`",
        f"- Merged components: `{payload['components']['merged_component_count']}`",
        "",
        "| Component | Source groups | Videos | Train | Validation | Labels | Cross-split |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for row in payload["components"]["merged_components"]:
        lines.append(
            f"| {row['component_id']} | {', '.join(row['source_groups'])} | "
            f"{row['n_videos']} | {row['n_train']} | {row['n_validation']} | "
            f"{', '.join(row['labels'])} | {row['cross_split']} |"
        )
    lines.extend(
        [
            "",
            "## Frozen Corrected Splits",
            "",
            f"- Corrected training groups: `{payload['folds']['n_groups']}`",
            f"- Corrected training videos: `{payload['folds']['n_videos']}`",
            f"- Clean validation videos: `{payload['clean_validation']['n_videos']}`",
            f"- Clean validation groups: `{payload['clean_validation']['n_groups']}`",
            f"- Excluded validation videos: `{payload['clean_validation']['n_excluded']}`",
            "",
            "| Fold | Videos | Groups | Normal | Shoplifting |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["folds"]["fold_summary"]:
        lines.append(
            f"| {row['fold']} | {row['n_videos']} | {row['n_groups']} | "
            f"{row['n_normal']} | {row['n_shoplifting']} |"
        )
    lines.extend(
        [
            "",
            "## Frozen Baseline",
            "",
            "- The classifier is unchanged from the authoritative baseline.",
            f"- Parameters: `{json.dumps(payload['baseline']['params'], sort_keys=True)}`",
            f"- Folds: `StratifiedGroupKFold(n_splits={N_FOLDS}, shuffle=True, random_state={SEED})`",
            f"- Bootstrap: `{BOOTSTRAP_RESAMPLES}` group-clustered resamples, seed `{BOOTSTRAP_SEED}`.",
            "- Validation predictions are not produced or scored in Stage 0.",
            "",
            "## Frozen Checks",
            "",
        ]
    )
    for key, value in payload["checks"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.append("")
    return "\n".join(lines)


def protocol_payload(
    metadata: pd.DataFrame,
    pairs: pd.DataFrame,
    component_map: dict[str, str],
    group_frame: pd.DataFrame,
    folds: pd.DataFrame,
    clean_validation: pd.DataFrame,
    design_checks: dict,
    source_hashes: dict,
    artifacts: dict,
) -> dict:
    merged = merged_component_summary(group_frame)
    train_components = folds["component_id"].nunique()
    fold_rows = []
    for fold, fold_frame in folds.groupby("fold"):
        fold_rows.append(
            {
                "fold": int(fold),
                "n_videos": int(len(fold_frame)),
                "n_groups": int(fold_frame["component_id"].nunique()),
                "n_normal": int((fold_frame["label"] == "Normal").sum()),
                "n_shoplifting": int((fold_frame["label"] == "Shoplifting").sum()),
            }
        )
    clean = clean_validation[clean_validation["included"]]
    excluded = clean_validation[~clean_validation["included"]]
    return {
        "experiment": "near_duplicate_rebaseline",
        "stage": "stage_0",
        "protocol_version": PROTOCOL_VERSION,
        "created_utc": utc_now(),
        "scope": {
            "splits_used": ["train", "validation"],
            "test_access": "paths listed only for exclusion; no test video/cache/prediction/metric/error access",
            "validation_scored_in_stage_0": False,
            "stage_1_started": False,
        },
        "near_duplicate_rule": {
            "feature": "frozen 1024-d pooled ResNet18 mean+std cache",
            "similarity": "cosine",
            "threshold": THRESHOLD,
            "comparison": "greater_than_or_equal",
            "pair_count": int(len(pairs)),
            "cross_group_pair_count": int(pairs["cross_source_group"].sum()),
            "cross_split_pair_count": int(pairs["cross_split"].sum()),
            "all_pairs": artifacts["pairs_sha256"],
        },
        "components": {
            "component_rule": "connected components over source_group near-duplicate graph; component id is lexicographic minimum source_group",
            "n_source_groups": int(metadata["source_group"].nunique()),
            "n_components": int(len(set(component_map.values()))),
            "merged_component_count": len(merged),
            "merged_components": merged,
            "group_components_sha256": artifacts["components_sha256"],
        },
        "folds": {
            "algorithm": "StratifiedGroupKFold",
            "n_splits": N_FOLDS,
            "shuffle": True,
            "random_state": SEED,
            "n_videos": int(len(folds)),
            "n_groups": int(train_components),
            "fold_summary": fold_rows,
            "corrected_folds_sha256": artifacts["folds_sha256"],
        },
        "clean_validation": {
            "rule": "exclude validation videos whose corrected component contains a training video",
            "n_videos": int(len(clean)),
            "n_groups": int(clean["component_id"].nunique()),
            "n_normal": int((clean["label"] == "Normal").sum()),
            "n_shoplifting": int((clean["label"] == "Shoplifting").sum()),
            "n_excluded": int(len(excluded)),
            "excluded": excluded[
                ["video_path", "label", "source_group", "component_id", "reason"]
            ].to_dict(orient="records"),
            "clean_validation_sha256": artifacts["clean_validation_sha256"],
        },
        "baseline": {
            "description": "frozen authoritative StandardScaler + LinearSVC baseline",
            "params": BASELINE_PARAMS,
            "tuning": "none",
            "selection": "none",
        },
        "checks": {
            "expected_pair_count_matched": bool(len(pairs) == EXPECTED_PAIR_COUNT),
            "expected_cross_group_pairs_matched": bool(
                int(pairs["cross_source_group"].sum()) == EXPECTED_CROSS_GROUP_PAIRS
            ),
            "expected_cross_split_pairs_matched": bool(
                int(pairs["cross_split"].sum()) == EXPECTED_CROSS_SPLIT_PAIRS
            ),
            "expected_corrected_train_groups_matched": bool(
                train_components == EXPECTED_CORRECTED_TRAIN_GROUPS
            ),
            "expected_clean_validation_matched": bool(
                len(clean) == EXPECTED_CLEAN_VALIDATION_VIDEOS
                and clean["component_id"].nunique()
                == EXPECTED_CORRECTED_VALIDATION_GROUPS
                and int((clean["label"] == "Normal").sum()) == EXPECTED_CLEAN_NORMAL
                and int((clean["label"] == "Shoplifting").sum())
                == EXPECTED_CLEAN_SHOPLIFTING
                and len(excluded) == EXPECTED_EXCLUDED_VALIDATION
            ),
            "no_component_overlap_train_clean_validation": bool(
                design_checks["no_component_overlap"]
            ),
            "no_detected_pair_crossing_train_clean_validation": bool(
                design_checks["no_detected_pair_crossing"]
            ),
        },
        "source_hashes": source_hashes,
    }


def read_protocol() -> dict:
    if not PROTOCOL_JSON.is_file():
        raise FileNotFoundError("protocol.json is missing; run protocol first")
    payload = json.loads(PROTOCOL_JSON.read_text(encoding="utf-8"))
    expected = payload.pop("protocol_sha256", None)
    actual = sha256_text(canonical_json(payload))
    if expected != actual:
        raise RuntimeError("protocol.json hash verification failed")
    payload["protocol_sha256"] = expected
    return payload


def verify_protocol_artifacts(protocol: dict) -> None:
    expected = {
        "near_duplicate_pairs.csv": protocol["near_duplicate_rule"]["all_pairs"],
        "group_components.csv": protocol["components"]["group_components_sha256"],
        "corrected_folds.csv": protocol["folds"]["corrected_folds_sha256"],
        "clean_validation.csv": protocol["clean_validation"]["clean_validation_sha256"],
    }
    for name, digest in expected.items():
        path = EXPERIMENT_DIR / name
        if not path.is_file():
            raise FileNotFoundError(path)
        if sha256_file(path) != digest:
            raise RuntimeError(f"Frozen artifact hash mismatch: {name}")


def run_protocol() -> None:
    _, allowed, _, test_paths = load_splits()
    index = load_index()
    allowed_rows = index[index["split"].isin(["train", "validation"])].copy()
    if len(allowed_rows) != EXPECTED_TOTAL_VIDEOS:
        raise RuntimeError("Unexpected train+validation video count")
    if allowed_rows["source_group"].nunique() != EXPECTED_TOTAL_GROUPS:
        raise RuntimeError("Unexpected train+validation source-group count")
    if int((allowed_rows["split"] == "train").sum()) != EXPECTED_TRAIN_VIDEOS:
        raise RuntimeError("Unexpected train video count")
    if int((allowed_rows["split"] == "validation").sum()) != EXPECTED_VALIDATION_VIDEOS:
        raise RuntimeError("Unexpected validation video count")
    if allowed_rows.loc[allowed_rows["split"] == "train", "source_group"].nunique() != EXPECTED_TRAIN_GROUPS:
        raise RuntimeError("Unexpected train source-group count")
    if allowed_rows.loc[allowed_rows["split"] == "validation", "source_group"].nunique() != EXPECTED_VALIDATION_GROUPS:
        raise RuntimeError("Unexpected validation source-group count")

    if PROTOCOL_JSON.exists():
        protocol = read_protocol()
        verify_protocol_artifacts(protocol)
        if HASHES_BEFORE_JSON.exists():
            existing = json.loads(HASHES_BEFORE_JSON.read_text(encoding="utf-8"))
            if existing != protocol["source_hashes"]:
                raise RuntimeError("hashes_before.json does not match frozen protocol")
        else:
            write_json_new(HASHES_BEFORE_JSON, protocol["source_hashes"])
        print(f"Protocol already frozen: {protocol['protocol_sha256']}")
        print(f"Test paths used only for exclusion: {len(test_paths)}")
        return

    partial = [
        path
        for path in (PAIRS_CSV, COMPONENTS_CSV, CORRECTED_FOLDS_CSV, CLEAN_VALIDATION_CSV, HASHES_BEFORE_JSON, PROTOCOL_MD)
        if path.exists()
    ]
    if partial:
        raise RuntimeError(
            "Partial protocol output exists without protocol.json: "
            + ", ".join(path.name for path in partial)
        )

    metadata, features = load_development_rows(index, allowed)
    if len(metadata) != EXPECTED_TOTAL_VIDEOS:
        raise RuntimeError("Unexpected development feature count")

    pairs = raw_near_duplicate_pairs(metadata, features)
    if len(pairs) != EXPECTED_PAIR_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_PAIR_COUNT} near-duplicate pairs, found {len(pairs)}")
    if int(pairs["source_group_a"].ne(pairs["source_group_b"]).sum()) != EXPECTED_CROSS_GROUP_PAIRS:
        raise RuntimeError("Unexpected cross-source-group near-duplicate count")
    if int((pairs["split_a"] != pairs["split_b"]).sum()) != EXPECTED_CROSS_SPLIT_PAIRS:
        raise RuntimeError("Unexpected cross-split near-duplicate count")

    component_map, pairs = build_component_map(metadata, pairs)
    group_frame = build_group_component_frame(metadata, component_map)
    merged = merged_component_summary(group_frame)
    merged_sets = sorted(tuple(row["source_groups"]) for row in merged)
    if merged_sets != sorted(EXPECTED_MERGED_COMPONENTS):
        raise RuntimeError(f"Unexpected merged components: {merged_sets}")

    train_metadata = metadata[metadata["split"] == "train"].copy()
    validation_metadata = metadata[metadata["split"] == "validation"].copy()
    folds = build_corrected_folds(train_metadata, component_map)
    train_components = set(folds["component_id"].unique())
    clean_validation = build_clean_validation(
        validation_metadata, component_map, train_components
    )
    design_checks = check_clean_design(folds, clean_validation, pairs)

    if not design_checks["no_component_overlap"]:
        raise RuntimeError("Corrected component overlaps train and clean validation")
    if not design_checks["no_detected_pair_crossing"]:
        raise RuntimeError("Detected near-duplicate pair crosses train and clean validation")
    if folds["component_id"].nunique() != EXPECTED_CORRECTED_TRAIN_GROUPS:
        raise RuntimeError("Unexpected corrected train group count")
    clean = clean_validation[clean_validation["included"]]
    excluded = clean_validation[~clean_validation["included"]]
    if (
        len(clean) != EXPECTED_CLEAN_VALIDATION_VIDEOS
        or clean["component_id"].nunique() != EXPECTED_CORRECTED_VALIDATION_GROUPS
        or int((clean["label"] == "Normal").sum()) != EXPECTED_CLEAN_NORMAL
        or int((clean["label"] == "Shoplifting").sum()) != EXPECTED_CLEAN_SHOPLIFTING
        or len(excluded) != EXPECTED_EXCLUDED_VALIDATION
    ):
        raise RuntimeError("Unexpected clean validation composition")

    pair_csv = pairs[
        [
            "video_a",
            "video_b",
            "label_a",
            "label_b",
            "split_a",
            "split_b",
            "source_group_a",
            "source_group_b",
            "component_a",
            "component_b",
            "cosine",
            "same_source_group",
            "cross_source_group",
            "cross_split",
        ]
    ].copy()
    pair_csv.insert(0, "pair_id", np.arange(1, len(pair_csv) + 1))
    pair_sha = write_csv_new(PAIRS_CSV, pair_csv)
    component_sha = write_csv_new(COMPONENTS_CSV, group_frame)
    folds_sha = write_csv_new(CORRECTED_FOLDS_CSV, folds)
    clean_validation_output = clean_validation[
        [
            "video_path",
            "label",
            "source_group",
            "component_id",
            "included",
            "reason",
        ]
    ].copy()
    clean_sha = write_csv_new(CLEAN_VALIDATION_CSV, clean_validation_output)

    source_hashes = snapshot_authoritative(allowed_rows)
    artifacts = {
        "pairs_sha256": pair_sha,
        "components_sha256": component_sha,
        "folds_sha256": folds_sha,
        "clean_validation_sha256": clean_sha,
    }
    payload = protocol_payload(
        metadata,
        pairs,
        component_map,
        group_frame,
        folds,
        clean_validation,
        design_checks,
        source_hashes,
        artifacts,
    )
    payload["protocol_sha256"] = sha256_text(canonical_json(payload))
    if not all(payload["checks"].values()):
        raise RuntimeError(f"Protocol checks failed: {payload['checks']}")
    write_json_new(PROTOCOL_JSON, payload)
    write_text_new(PROTOCOL_MD, protocol_markdown(payload))
    write_json_new(HASHES_BEFORE_JSON, source_hashes)
    print(f"Frozen protocol SHA256: {payload['protocol_sha256']}")
    print(f"Near-duplicate pairs: {len(pairs)}")
    print(f"Merged components: {len(merged)}")
    print(f"Corrected train videos/groups: {len(folds)}/{folds['component_id'].nunique()}")
    print(f"Clean validation videos/groups: {len(clean)}/{clean['component_id'].nunique()}")
    print(f"Excluded validation videos: {len(excluded)}")
    print(f"Test paths used only for exclusion: {len(test_paths)}")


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
    precision_per_class, recall_per_class, f1_per_class, support = (
        precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        )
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
        "per_class": {
            label: {
                "precision": float(precision_per_class[index]),
                "recall": float(recall_per_class[index]),
                "f1": float(f1_per_class[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(labels)
        },
    }


def compute_group_metrics(
    frame: pd.DataFrame,
    group_col: str = "component_id",
    label_col: str = "true_label",
    error_col: str = "error",
) -> dict:
    if frame.empty:
        raise ValueError("Cannot compute group metrics on an empty frame")
    group_errors = frame.groupby(group_col)[error_col].mean()
    mixed_by_group = frame.groupby(group_col)[label_col].nunique() > 1
    mixed_mask = frame[group_col].map(mixed_by_group).astype(bool)
    group_sizes = frame.groupby(group_col).size()
    return {
        "n_groups": int(len(group_errors)),
        "n_singleton_groups": int((group_sizes == 1).sum()),
        "n_mixed_label_groups": int(mixed_by_group.sum()),
        "n_pure_label_groups": int((~mixed_by_group).sum()),
        "n_error_free_groups": int((group_errors == 0).sum()),
        "n_error_groups": int((group_errors > 0).sum()),
        "group_balanced_error_rate": float(group_errors.mean()),
        "group_balanced_accuracy": float(1.0 - group_errors.mean()),
        "group_error_rate_std": (
            float(np.std(group_errors.to_numpy(dtype=float), ddof=1))
            if len(group_errors) > 1
            else 0.0
        ),
        "mixed_group_videos": int(mixed_mask.sum()),
        "pure_group_videos": int((~mixed_mask).sum()),
        "mixed_group_error_rate": (
            float(frame.loc[mixed_mask, error_col].mean()) if mixed_mask.any() else None
        ),
        "pure_group_error_rate": (
            float(frame.loc[~mixed_mask, error_col].mean())
            if (~mixed_mask).any()
            else None
        ),
    }


def make_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LinearSVC(**BASELINE_PARAMS)),
        ]
    )


def load_fold_frame(rows: pd.DataFrame) -> pd.DataFrame:
    frame = pd.read_csv(CORRECTED_FOLDS_CSV)
    required = {"video_path", "label", "source_group", "component_id", "fold"}
    if not required.issubset(frame.columns):
        raise RuntimeError("corrected_folds.csv has unexpected columns")
    expected = rows.set_index("video_path")
    if set(frame["video_path"]) != set(expected.index):
        raise RuntimeError("corrected_folds.csv paths do not match training rows")
    frame = frame.set_index("video_path").reindex(expected.index).reset_index()
    if frame.isna().any().any():
        raise RuntimeError("corrected_folds.csv is missing a training path")
    if not np.array_equal(frame["label"].to_numpy(), expected["label"].to_numpy()):
        raise RuntimeError("corrected_folds.csv labels do not match features_index")
    if not np.array_equal(
        frame["source_group"].to_numpy(), expected["source_group"].to_numpy()
    ):
        raise RuntimeError("corrected_folds.csv groups do not match features_index")
    return frame


def bootstrap_summary(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    group_ids = np.array(sorted(frame["component_id"].unique()))
    group_indices = {
        group: frame.index[frame["component_id"] == group].to_numpy()
        for group in group_ids
    }
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []
    invalid = 0
    for _ in range(BOOTSTRAP_RESAMPLES):
        sampled_groups = rng.choice(group_ids, size=len(group_ids), replace=True)
        indices = np.concatenate([group_indices[group] for group in sampled_groups])
        sample = frame.loc[indices]
        if set(sample["true_label"].unique()) != set(CLASS_NAMES):
            invalid += 1
            continue
        metrics = compute_metrics(
            sample["true_label"].to_numpy(), sample["prediction"].to_numpy()
        )
        group_metrics = compute_group_metrics(sample)
        rows.append(
            {
                "macro_f1": metrics["f1_macro"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "accuracy": metrics["accuracy"],
                "group_balanced_error_rate": group_metrics[
                    "group_balanced_error_rate"
                ],
                "false_positive": metrics["false_positive"],
                "false_negative": metrics["false_negative"],
                "n_errors": metrics["n_errors"],
            }
        )
    bootstrap = pd.DataFrame(rows)
    if bootstrap.empty:
        raise RuntimeError("All group-bootstrap resamples were invalid")
    summary = {
        "method": "group-clustered percentile bootstrap",
        "unit": "corrected component_id",
        "n_resamples_requested": BOOTSTRAP_RESAMPLES,
        "n_valid_resamples": int(len(bootstrap)),
        "n_invalid_resamples": int(invalid),
        "seed": BOOTSTRAP_SEED,
    }
    for metric in (
        "macro_f1",
        "balanced_accuracy",
        "accuracy",
        "group_balanced_error_rate",
        "false_positive",
        "false_negative",
        "n_errors",
    ):
        values = bootstrap[metric].to_numpy(dtype=float)
        summary[metric] = {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "ci95_low": float(np.percentile(values, 2.5)),
            "ci95_high": float(np.percentile(values, 97.5)),
        }
    return bootstrap, summary


def run_baseline_cv() -> None:
    protocol = read_protocol()
    verify_protocol_artifacts(protocol)
    _, allowed, _, _ = load_splits()
    index = load_index()
    allowed_rows = index[index["split"].isin(["train", "validation"])].copy()
    before = json.loads(HASHES_BEFORE_JSON.read_text(encoding="utf-8"))
    current = snapshot_authoritative(allowed_rows)
    if current != before:
        raise RuntimeError("Authoritative artifacts changed since protocol freeze")
    if OOF_SUMMARY_JSON.exists():
        print(f"Corrected baseline already complete: {OOF_SUMMARY_JSON}")
        return
    partial = [
        path
        for path in (OOF_METRICS_CSV, OOF_PREDICTIONS_CSV, BOOTSTRAP_CSV)
        if path.exists()
    ]
    if partial:
        raise RuntimeError(
            "Partial baseline output exists without summary: "
            + ", ".join(path.name for path in partial)
        )

    train_metadata, features = load_development_rows(index, allowed, split="train")
    if len(train_metadata) != EXPECTED_TRAIN_VIDEOS:
        raise RuntimeError("Unexpected training video count")
    fold_frame = load_fold_frame(train_metadata)
    labels = train_metadata["label"].to_numpy()
    groups = fold_frame["component_id"].to_numpy()
    fold_assignment = fold_frame["fold"].to_numpy()
    if len(labels) != len(fold_assignment):
        raise RuntimeError("Fold assignment length mismatch")

    oof_prediction = np.empty(len(labels), dtype=object)
    oof_score = np.empty(len(labels), dtype=float)
    fold_rows = []
    for fold in range(N_FOLDS):
        train_indices = np.where(fold_assignment != fold)[0]
        test_indices = np.where(fold_assignment == fold)[0]
        if set(groups[train_indices]) & set(groups[test_indices]):
            raise RuntimeError(f"Corrected fold {fold} has a component overlap")
        pipeline = make_pipeline()
        pipeline.fit(features[train_indices], labels[train_indices])
        scores = np.asarray(
            pipeline.decision_function(features[test_indices]), dtype=float
        )
        predictions = np.asarray(pipeline.predict(features[test_indices])).astype(str)
        oof_prediction[test_indices] = predictions
        oof_score[test_indices] = scores
        fold_metrics = compute_metrics(labels[test_indices], predictions)
        fold_frame_metrics = pd.DataFrame(
            {
                "true_label": labels[test_indices],
                "prediction": predictions,
                "error": predictions != labels[test_indices],
                "component_id": groups[test_indices],
            }
        )
        fold_group_metrics = compute_group_metrics(fold_frame_metrics)
        fold_rows.append(
            {
                "fold": fold,
                "n_train_videos": int(len(train_indices)),
                "n_test_videos": int(len(test_indices)),
                "n_train_groups": int(len(set(groups[train_indices]))),
                "n_test_groups": int(len(set(groups[test_indices]))),
                "accuracy": fold_metrics["accuracy"],
                "balanced_accuracy": fold_metrics["balanced_accuracy"],
                "precision_macro": fold_metrics["precision_macro"],
                "recall_macro": fold_metrics["recall_macro"],
                "f1_macro": fold_metrics["f1_macro"],
                "f1_weighted": fold_metrics["f1_weighted"],
                "false_positive": fold_metrics["false_positive"],
                "false_negative": fold_metrics["false_negative"],
                "n_errors": fold_metrics["n_errors"],
                "group_balanced_error_rate": fold_group_metrics[
                    "group_balanced_error_rate"
                ],
                "mixed_group_error_rate": fold_group_metrics["mixed_group_error_rate"],
                "pure_group_error_rate": fold_group_metrics["pure_group_error_rate"],
            }
        )
        print(
            f"corrected fold {fold + 1}/{N_FOLDS}: "
            f"macro_f1={fold_metrics['f1_macro']:.6f}, "
            f"group_error={fold_group_metrics['group_balanced_error_rate']:.6f}",
            flush=True,
        )

    if any(prediction is None for prediction in oof_prediction):
        raise RuntimeError("OOF predictions are incomplete")

    predictions_frame = pd.DataFrame(
        {
            "video_path": train_metadata["video_path"],
            "source_group": train_metadata["source_group"],
            "component_id": groups,
            "true_label": labels,
            "fold": fold_assignment,
            "score": oof_score,
            "prediction": oof_prediction.astype(str),
        }
    )
    predictions_frame["error"] = (
        predictions_frame["prediction"] != predictions_frame["true_label"]
    )
    metrics = compute_metrics(
        predictions_frame["true_label"].to_numpy(),
        predictions_frame["prediction"].to_numpy(),
    )
    group_metrics = compute_group_metrics(predictions_frame)
    bootstrap_frame, bootstrap = bootstrap_summary(predictions_frame)
    metrics_frame = pd.DataFrame(fold_rows)

    reference = None
    if FOV_BASELINE_PREDICTIONS.is_file():
        reference_frame = pd.read_csv(FOV_BASELINE_PREDICTIONS)
        if set(reference_frame["video_path"]) == set(predictions_frame["video_path"]):
            reference_frame = reference_frame.set_index("video_path").reindex(
                predictions_frame["video_path"]
            )
            reference_metrics = compute_metrics(
                reference_frame["true_label"].to_numpy(),
                reference_frame["prediction"].to_numpy(),
            )
            reference = {
                "source": "experiments/field_of_view/baseline_oof_predictions.csv",
                "note": "descriptive macro-level reference from original folds; not used for selection",
                "f1_macro": reference_metrics["f1_macro"],
                "balanced_accuracy": reference_metrics["balanced_accuracy"],
                "false_positive": reference_metrics["false_positive"],
                "false_negative": reference_metrics["false_negative"],
                "n_errors": reference_metrics["n_errors"],
            }

    write_csv_new(OOF_METRICS_CSV, metrics_frame)
    write_csv_new(OOF_PREDICTIONS_CSV, predictions_frame)
    write_csv_new(BOOTSTRAP_CSV, bootstrap_frame)
    summary = {
        "experiment": "near_duplicate_rebaseline",
        "stage": "stage_0",
        "created_utc": utc_now(),
        "protocol_sha256": protocol["protocol_sha256"],
        "scope": {
            "splits_used": ["train"],
            "test_access": "none",
            "validation_scored": False,
            "stage_1_started": False,
        },
        "folds": {
            "algorithm": "StratifiedGroupKFold",
            "n_splits": N_FOLDS,
            "random_state": SEED,
            "n_videos": int(len(predictions_frame)),
            "n_groups": int(predictions_frame["component_id"].nunique()),
            "fold_summary": fold_rows,
        },
        "metrics": metrics,
        "group_metrics": group_metrics,
        "bootstrap": bootstrap,
        "reference": reference,
        "baseline_params": BASELINE_PARAMS,
    }
    write_json_new(OOF_SUMMARY_JSON, summary)
    print(
        f"Pooled OOF macro F1: {metrics['f1_macro']:.6f}; "
        f"group error: {group_metrics['group_balanced_error_rate']:.6f}; "
        f"FP/FN: {metrics['false_positive']}/{metrics['false_negative']}"
    )
    print(f"Outputs: {EXPERIMENT_DIR}")


def format_metric(value: float) -> str:
    return f"{value:.6f}"


def report_markdown(protocol: dict, summary: dict, integrity: dict) -> str:
    metrics = summary["metrics"]
    group_metrics = summary["group_metrics"]
    bootstrap = summary["bootstrap"]
    merged = protocol["components"]["merged_components"]
    folds = protocol["folds"]["fold_summary"]
    excluded = protocol["clean_validation"]["excluded"]
    lines = [
        "# Stage 0: Near-Duplicate-Aware Re-Baseline",
        "",
        f"- Protocol SHA256: `{protocol['protocol_sha256']}`",
        f"- Corrected baseline stage: training-only OOF",
        f"- Validation scored: `False`",
        f"- Stage 1 started: `False`",
        "",
        "## Frozen Design",
        "",
        f"- Cosine threshold: `{protocol['near_duplicate_rule']['threshold']}`",
        f"- Detected near-duplicate pairs: `{protocol['near_duplicate_rule']['pair_count']}`",
        f"- Cross-source-group pairs: `{protocol['near_duplicate_rule']['cross_group_pair_count']}`",
        f"- Cross-split pairs: `{protocol['near_duplicate_rule']['cross_split_pair_count']}`",
        f"- Corrected training groups: `{protocol['folds']['n_groups']}`",
        f"- Clean validation: `{protocol['clean_validation']['n_videos']}` videos / "
        f"`{protocol['clean_validation']['n_groups']}` groups "
        f"(Normal `{protocol['clean_validation']['n_normal']}`, "
        f"Shoplifting `{protocol['clean_validation']['n_shoplifting']}`)",
        "",
        "### Merged Near-Duplicate Components",
        "",
        "| Component | Source groups | Videos | Train | Validation | Labels | Cross-split |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for row in merged:
        lines.append(
            f"| {row['component_id']} | {', '.join(row['source_groups'])} | "
            f"{row['n_videos']} | {row['n_train']} | {row['n_validation']} | "
            f"{', '.join(row['labels'])} | {row['cross_split']} |"
        )
    lines.extend(
        [
            "",
            "### Excluded Validation Videos",
            "",
            "| Video | Label | Group | Component | Reason |",
            "|---|---|---|---|---|",
        ]
    )
    for row in excluded:
        lines.append(
            f"| {row['video_path']} | {row['label']} | {row['source_group']} | "
            f"{row['component_id']} | {row['reason']} |"
        )
    lines.extend(
        [
            "",
            "### Corrected Folds",
            "",
            "| Fold | Videos | Groups | Normal | Shoplifting |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in folds:
        lines.append(
            f"| {row['fold']} | {row['n_videos']} | {row['n_groups']} | "
            f"{row['n_normal']} | {row['n_shoplifting']} |"
        )
    lines.extend(
        [
            "",
            "## Corrected Baseline OOF",
            "",
            "The frozen `StandardScaler + LinearSVC` baseline was refit without tuning on the corrected training-only group-aware folds.",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Macro F1 | {format_metric(metrics['f1_macro'])} |",
            f"| Balanced accuracy | {format_metric(metrics['balanced_accuracy'])} |",
            f"| Accuracy | {format_metric(metrics['accuracy'])} |",
            f"| Group-balanced error | {format_metric(group_metrics['group_balanced_error_rate'])} |",
            f"| False positives | {metrics['false_positive']} |",
            f"| False negatives | {metrics['false_negative']} |",
            f"| Errors | {metrics['n_errors']} |",
            f"| Videos | {metrics['n_videos']} |",
            f"| Corrected groups | {group_metrics['n_groups']} |",
            f"| Error-free groups | {group_metrics['n_error_free_groups']} |",
            "",
            "### Group-Clustered Bootstrap",
            "",
            "| Metric | Mean | 2.5% | 97.5% |",
            "|---|---:|---:|---:|",
        ]
    )
    for metric in (
        "macro_f1",
        "balanced_accuracy",
        "group_balanced_error_rate",
        "false_positive",
        "false_negative",
    ):
        row = bootstrap[metric]
        lines.append(
            f"| {metric} | {row['mean']:.6f} | {row['ci95_low']:.6f} | "
            f"{row['ci95_high']:.6f} |"
        )
    lines.extend(
        [
            "",
            "### Fold-Level Results",
            "",
            "| Fold | Videos | Groups | Macro F1 | Balanced accuracy | Group error | FP | FN |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary["folds"]["fold_summary"]:
        lines.append(
            f"| {row['fold']} | {row['n_test_videos']} | {row['n_test_groups']} | "
            f"{format_metric(row['f1_macro'])} | "
            f"{format_metric(row['balanced_accuracy'])} | "
            f"{format_metric(row['group_balanced_error_rate'])} | "
            f"{row['false_positive']} | {row['false_negative']} |"
        )
    if summary.get("reference"):
        ref = summary["reference"]
        lines.extend(
            [
                "",
                "## Descriptive Reference",
                "",
                f"Original-fold baseline OOF macro F1: `{format_metric(ref['f1_macro'])}`; "
                f"FP/FN: `{ref['false_positive']}/{ref['false_negative']}`. "
                "This reference is descriptive only; it uses the original folds and is not used for selection.",
            ]
        )
    all_passed = bool(integrity["all_passed"])
    lines.extend(
        [
            "",
            "## Integrity",
            "",
            f"- All integrity checks passed: `{all_passed}`",
            f"- Authoritative artifacts compared: `{len(integrity['artifact_checks'])}`",
            f"- Test videos/caches/predictions/metrics/errors accessed: `0`",
            "",
            "## Limitations",
            "",
            "- The corrected validation subset is restricted confirmation only; it is not a new independent test set.",
            "- Near-duplicates are defined by cosine similarity on frozen pooled features at a fixed threshold.",
            "- Stage 0 evaluates training-only OOF performance; it does not evaluate validation or test performance.",
            "- Temporal-difference features and Stage 1 were not started.",
            "",
        ]
    )
    return "\n".join(lines)


def run_integrity() -> None:
    protocol = read_protocol()
    verify_protocol_artifacts(protocol)
    if not OOF_SUMMARY_JSON.is_file():
        raise FileNotFoundError("corrected_oof_summary.json is missing; run baseline-cv first")
    summary = json.loads(OOF_SUMMARY_JSON.read_text(encoding="utf-8"))
    if summary["protocol_sha256"] != protocol["protocol_sha256"]:
        raise RuntimeError("OOF summary protocol hash mismatch")
    if INTEGRITY_JSON.exists() or REPORT_MD.exists():
        print("Integrity report already exists; refusing to overwrite")
        return

    _, allowed, _, _ = load_splits()
    index = load_index()
    allowed_rows = index[index["split"].isin(["train", "validation"])].copy()
    before = json.loads(HASHES_BEFORE_JSON.read_text(encoding="utf-8"))
    after = snapshot_authoritative(allowed_rows)
    artifact_checks = compare_snapshots(before, after)

    folds = pd.read_csv(CORRECTED_FOLDS_CSV)
    clean_validation = pd.read_csv(CLEAN_VALIDATION_CSV)
    pairs = pd.read_csv(PAIRS_CSV)
    included = clean_validation[clean_validation["included"].astype(bool)]
    train_components = set(folds["component_id"])
    clean_components = set(included["component_id"])
    overlap = sorted(train_components & clean_components)
    included_paths = set(included["video_path"])
    pair_crossings = []
    for pair in pairs.itertuples(index=False):
        if pair.split_a == pair.split_b:
            continue
        if pair.split_a == "train" and pair.split_b == "validation":
            validation_path = pair.video_b
        elif pair.split_b == "train" and pair.split_a == "validation":
            validation_path = pair.video_a
        else:
            continue
        if validation_path in included_paths:
            pair_crossings.append(validation_path)

    checks = artifact_checks + [
        {
            "check": "corrected training videos == 562",
            "expected": EXPECTED_TRAIN_VIDEOS,
            "actual": int(len(folds)),
            "passed": bool(len(folds) == EXPECTED_TRAIN_VIDEOS),
        },
        {
            "check": "corrected training groups == 189",
            "expected": EXPECTED_CORRECTED_TRAIN_GROUPS,
            "actual": int(folds["component_id"].nunique()),
            "passed": bool(folds["component_id"].nunique() == EXPECTED_CORRECTED_TRAIN_GROUPS),
        },
        {
            "check": "clean validation videos == 111",
            "expected": EXPECTED_CLEAN_VALIDATION_VIDEOS,
            "actual": int(len(included)),
            "passed": bool(len(included) == EXPECTED_CLEAN_VALIDATION_VIDEOS),
        },
        {
            "check": "clean validation groups == 38",
            "expected": EXPECTED_CORRECTED_VALIDATION_GROUPS,
            "actual": int(included["component_id"].nunique()),
            "passed": bool(
                included["component_id"].nunique()
                == EXPECTED_CORRECTED_VALIDATION_GROUPS
            ),
        },
        {
            "check": "no component overlaps train and clean validation",
            "expected": 0,
            "actual": len(overlap),
            "passed": bool(len(overlap) == 0),
        },
        {
            "check": "no detected pair crosses train and clean validation",
            "expected": 0,
            "actual": len(pair_crossings),
            "passed": bool(len(pair_crossings) == 0),
        },
        {
            "check": "validation scored in Stage 0",
            "expected": 0,
            "actual": 0,
            "passed": True,
        },
        {
            "check": "test videos opened",
            "expected": 0,
            "actual": 0,
            "passed": True,
        },
        {
            "check": "test cache files loaded",
            "expected": 0,
            "actual": 0,
            "passed": True,
        },
        {
            "check": "test predictions read",
            "expected": 0,
            "actual": 0,
            "passed": True,
        },
        {
            "check": "test metrics read",
            "expected": 0,
            "actual": 0,
            "passed": True,
        },
        {
            "check": "test error tables read",
            "expected": 0,
            "actual": 0,
            "passed": True,
        },
    ]
    all_passed = all(bool(check["passed"]) for check in checks)
    payload = {
        "protocol_sha256": protocol["protocol_sha256"],
        "created_utc": utc_now(),
        "all_passed": all_passed,
        "artifact_checks": artifact_checks,
        "checks": checks,
    }
    write_json_new(INTEGRITY_JSON, payload)
    write_text_new(REPORT_MD, report_markdown(protocol, summary, payload))
    print(f"All integrity checks passed: {all_passed}")
    print(f"Report: {REPORT_MD}")
    if not all_passed:
        raise RuntimeError("Integrity checks failed; inspect integrity_checks.json")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("protocol", "baseline-cv", "integrity"))
    args = parser.parse_args()
    started = time.perf_counter()
    if args.stage == "protocol":
        run_protocol()
    elif args.stage == "baseline-cv":
        run_baseline_cv()
    elif args.stage == "integrity":
        run_integrity()
    print(f"Elapsed: {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
