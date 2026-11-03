"""Create a leakage-safe, group-aware train/validation/test split.

Rules enforced here:
- Every clip from one original recording (`main<ID>`) stays in exactly one split.
- Class balance is approximated with StratifiedGroupKFold.
- The validation and test folds are chosen by exhaustive search over fold pairs.
- The test set is marked locked; later scripts must not use it for model selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CLASS_NAMES,
    LABELS_CSV,
    N_SPLITS,
    PROCESSED_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    SPLIT_ALGORITHM,
    SPLITS_CSV,
    SPLITS_JSON,
    SPLIT_REPORT_MD,
    TEST_FRACTION,
    TRAIN_FRACTION,
    VAL_FRACTION,
)

MANIFEST_VERSION = 1
SPLIT_NAMES = ("train", "validation", "test")


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_and_validate_labels() -> tuple[pd.DataFrame, list[str], dict]:
    if not LABELS_CSV.exists():
        raise FileNotFoundError(
            f"Labels file not found: {LABELS_CSV}\n"
            "Run: python src/inspect_dataset.py"
        )

    frame = pd.read_csv(LABELS_CSV)
    required = {"video_path", "label", "label_source", "source_group", "readable"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"labels.csv is missing columns: {sorted(missing)}")

    if frame["video_path"].duplicated().any():
        duplicates = frame.loc[frame["video_path"].duplicated(), "video_path"].tolist()
        raise ValueError(f"Duplicate video paths in labels.csv: {duplicates[:5]}")

    unknown_labels = set(frame["label"]) - set(CLASS_NAMES)
    if unknown_labels:
        raise ValueError(f"Unexpected labels: {sorted(unknown_labels)}")

    if frame["source_group"].isna().any():
        raise ValueError("Some rows have no source_group")

    missing_files = [
        rel for rel in frame["video_path"] if not (PROJECT_ROOT / rel).is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            f"{len(missing_files)} videos listed in labels.csv are missing, "
            f"for example: {missing_files[:5]}"
        )

    readable = frame["readable"]
    if readable.dtype == object:
        readable = readable.astype(str).str.lower().isin({"true", "1", "yes"})
    frame = frame.assign(readable=readable.astype(bool))

    excluded = frame.loc[~frame["readable"], "video_path"].tolist()
    usable = frame.loc[frame["readable"]].copy()
    if usable.empty:
        raise ValueError("No readable videos available for splitting")

    usable = usable.sort_values("video_path").reset_index(drop=True)
    metadata = {
        "total_rows": int(len(frame)),
        "usable_videos": int(len(usable)),
        "excluded_unreadable": excluded,
    }
    return usable, excluded, metadata


def choose_val_test_folds(
    labels: np.ndarray, groups: np.ndarray
) -> tuple[list[tuple[int, np.ndarray]], int, int, float]:
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED
    )
    folds = list(splitter.split(np.zeros(len(labels)), labels, groups))
    if len(folds) != N_SPLITS:
        raise RuntimeError(f"Expected {N_SPLITS} folds, got {len(folds)}")

    fold_of_group: dict[str, set[int]] = defaultdict(set)
    for fold_index, (_, test_indices) in enumerate(folds):
        for group in groups[test_indices]:
            fold_of_group[str(group)].add(fold_index)
    spanning = {g: f for g, f in fold_of_group.items() if len(f) > 1}
    if spanning:
        raise RuntimeError(f"Group leakage inside fold generation: {list(spanning)[:5]}")

    class_totals = Counter(labels.tolist())
    targets_val = {c: class_totals[c] * VAL_FRACTION for c in CLASS_NAMES}
    targets_test = {c: class_totals[c] * TEST_FRACTION for c in CLASS_NAMES}

    best = None
    for val_fold, test_fold in combinations(range(N_SPLITS), 2):
        val_counts = Counter(labels[folds[val_fold][1]].tolist())
        test_counts = Counter(labels[folds[test_fold][1]].tolist())
        empty_class = any(
            val_counts[c] == 0 or test_counts[c] == 0 for c in CLASS_NAMES
        )
        error = sum(
            abs(val_counts[c] - targets_val[c]) + abs(test_counts[c] - targets_test[c])
            for c in CLASS_NAMES
        )
        if empty_class:
            error += 1_000_000
        key = (error, val_fold, test_fold)
        if best is None or key < best[0]:
            best = (key, val_fold, test_fold)

    assert best is not None
    (key, val_fold, test_fold) = best
    error = float(key[0])
    return folds, val_fold, test_fold, error


def build_manifest(
    frame: pd.DataFrame,
    folds: list[tuple[int, np.ndarray]],
    val_fold: int,
    test_fold: int,
    error: float,
    metadata: dict,
    labels_sha256: str,
) -> tuple[dict, pd.DataFrame]:
    labels = frame["label"].to_numpy()
    groups = frame["source_group"].astype(str).to_numpy()
    val_indices = folds[val_fold][1]
    test_indices = folds[test_fold][1]
    train_indices = np.concatenate(
        [folds[i][1] for i in range(N_SPLITS) if i not in (val_fold, test_fold)]
    )

    split_indices = {
        "train": np.sort(train_indices),
        "validation": np.sort(val_indices),
        "test": np.sort(test_indices),
    }

    split_payload = {}
    for name, indices in split_indices.items():
        subset = frame.iloc[indices]
        counts = Counter(subset["label"].tolist())
        split_payload[name] = {
            "n_videos": int(len(subset)),
            "n_groups": int(subset["source_group"].nunique()),
            "class_counts": {c: int(counts[c]) for c in CLASS_NAMES},
            "class_percent": {
                c: round(100.0 * counts[c] / len(subset), 2) for c in CLASS_NAMES
            },
            "videos": subset["video_path"].tolist(),
            "groups": sorted(subset["source_group"].astype(str).unique().tolist()),
        }

    all_videos = [v for payload in split_payload.values() for v in payload["videos"]]
    assignment_counts = Counter(all_videos)
    duplicate_assignments = {v: c for v, c in assignment_counts.items() if c != 1}
    if duplicate_assignments:
        raise RuntimeError(f"Videos assigned more than once: {list(duplicate_assignments)[:5]}")
    if set(all_videos) != set(frame["video_path"]):
        raise RuntimeError("Split does not cover exactly the usable video set")

    group_to_splits: dict[str, set[str]] = defaultdict(set)
    for name, payload in split_payload.items():
        for group in payload["groups"]:
            group_to_splits[group].add(name)
    leaked_groups = {g: sorted(s) for g, s in group_to_splits.items() if len(s) > 1}
    if leaked_groups:
        raise RuntimeError(f"Group overlap detected: {list(leaked_groups)[:5]}")

    pair_overlap = {}
    for left, right in combinations(SPLIT_NAMES, 2):
        overlap = set(split_payload[left]["groups"]) & set(split_payload[right]["groups"])
        pair_overlap[f"{left}_vs_{right}"] = len(overlap)

    split_config = {
        "algorithm": SPLIT_ALGORITHM,
        "random_seed": RANDOM_SEED,
        "n_splits": N_SPLITS,
        "target_fractions": {
            "train": TRAIN_FRACTION,
            "validation": VAL_FRACTION,
            "test": TEST_FRACTION,
        },
        "group_key": "source_group",
    }
    config_hash = sha256_bytes(
        json.dumps(split_config, sort_keys=True).encode("utf-8")
    )

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "created_utc": utc_now(),
        "config_hash": config_hash,
        "split_config": split_config,
        "dataset": {
            "labels_csv": "data/annotations/labels.csv",
            "labels_sha256": labels_sha256,
            "n_videos": int(len(frame)),
            "n_groups": int(frame["source_group"].nunique()),
            "class_counts": {
                c: int((frame["label"] == c).sum()) for c in CLASS_NAMES
            },
            "excluded_unreadable": metadata["excluded_unreadable"],
        },
        "fold_selection": {
            "validation_fold": int(val_fold),
            "test_fold": int(test_fold),
            "class_count_error": round(error, 4),
            "note": (
                "Exact 70/15/15 is impossible when whole recording groups must "
                "remain intact. The fold pair with the smallest class-count "
                "deviation was selected instead of a random video-level split."
            ),
        },
        "splits": split_payload,
        "integrity": {
            "group_overlap": pair_overlap,
            "zero_group_overlap": all(v == 0 for v in pair_overlap.values()),
            "all_videos_assigned_exactly_once": True,
            "group_to_split": {g: sorted(s)[0] for g, s in sorted(group_to_splits.items())},
        },
        "test_set": {
            "locked": True,
            "locked_at_utc": utc_now(),
            "note": (
                "The test split must not be used for feature selection, "
                "hyperparameter tuning, or model selection. Evaluate once at the end."
            ),
        },
    }
    return manifest, frame


def verify_manifest(manifest: dict) -> list[str]:
    """Return a list of structural integrity problems (empty means valid)."""
    problems: list[str] = []
    splits = manifest.get("splits", {})
    if set(splits) != set(SPLIT_NAMES):
        problems.append(f"unexpected split names: {sorted(splits)}")
        return problems

    videos = []
    group_sets = {}
    for name in SPLIT_NAMES:
        payload = splits[name]
        videos.extend(payload.get("videos", []))
        group_sets[name] = set(payload.get("groups", []))
        if payload.get("n_videos") != len(payload.get("videos", [])):
            problems.append(f"{name}: n_videos does not match video list")
        if payload.get("n_groups") != len(group_sets[name]):
            problems.append(f"{name}: n_groups does not match group list")

    if len(videos) != len(set(videos)):
        problems.append("some videos are assigned to more than one split")

    for left, right in combinations(SPLIT_NAMES, 2):
        overlap = group_sets[left] & group_sets[right]
        if overlap:
            problems.append(
                f"{left}/{right}: {len(overlap)} shared groups, e.g. {sorted(overlap)[:3]}"
            )

    total = manifest.get("dataset", {}).get("n_videos")
    if total is not None and len(videos) != total:
        problems.append(f"assigned {len(videos)} videos but dataset has {total}")
    if not manifest.get("test_set", {}).get("locked"):
        problems.append("test set is not marked locked")
    return problems


def write_split_report(manifest: dict, output_path: Path) -> None:
    splits = manifest["splits"]
    lines = [
        "# Group-Aware Split Report",
        "",
        f"Generated: `{manifest['created_utc']}`",
        "",
        "## Method",
        "",
        f"- Algorithm: `{manifest['split_config']['algorithm']}`",
        f"- Random seed: `{manifest['split_config']['random_seed']}`",
        f"- Folds: `{manifest['split_config']['n_splits']}`",
        f"- Validation fold: `{manifest['fold_selection']['validation_fold']}`",
        f"- Test fold: `{manifest['fold_selection']['test_fold']}`",
        "- Group key: `source_group` (`main<ID>` from the filename)",
        "",
        "Exact 70/15/15 is not possible when entire recordings must stay in one "
        "split. The selected fold pair is the closest achievable result; a random "
        "video-level split was deliberately not used.",
        "",
        "## Distribution",
        "",
        "| Split | Videos | Share | Groups | Normal | Shoplifting |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    total = manifest["dataset"]["n_videos"]
    for name in SPLIT_NAMES:
        payload = splits[name]
        lines.append(
            f"| {name} | {payload['n_videos']} | "
            f"{100 * payload['n_videos'] / total:.1f}% | {payload['n_groups']} | "
            f"{payload['class_counts']['Normal']} | "
            f"{payload['class_counts']['Shoplifting']} |"
        )

    lines += [
        "",
        f"Dataset total: **{total} videos**, "
        f"**{manifest['dataset']['n_groups']} recording groups**.",
        "",
        "## Integrity checks",
        "",
        "| Split pair | Shared groups |",
        "|---|---:|",
    ]
    for pair, count in manifest["integrity"]["group_overlap"].items():
        lines.append(f"| {pair} | {count} |")

    lines += [
        "",
        f"- Zero group overlap: **{manifest['integrity']['zero_group_overlap']}**",
        f"- Every usable video assigned exactly once: "
        f"**{manifest['integrity']['all_videos_assigned_exactly_once']}**",
        f"- Test set locked: **{manifest['test_set']['locked']}**",
        "",
        "## Test-set policy",
        "",
        "The test split is locked. It may not be used for feature selection, "
        "hyperparameter tuning, or choosing between models. It will be evaluated once.",
        "",
    ]
    if manifest["dataset"]["excluded_unreadable"]:
        lines += ["## Excluded unreadable videos", ""]
        for path in manifest["dataset"]["excluded_unreadable"]:
            lines.append(f"- `{path}`")
    else:
        lines += ["No videos were excluded for being unreadable.", ""]

    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_splits_csv(frame: pd.DataFrame, manifest: dict) -> None:
    rows = []
    for name in SPLIT_NAMES:
        for video in manifest["splits"][name]["videos"]:
            rows.append({"video_path": video, "split": name})
    incoming = pd.DataFrame(rows)
    merged = incoming.merge(
        frame[["video_path", "label", "source_group"]], on="video_path", how="left"
    )
    if merged["label"].isna().any():
        raise RuntimeError("Some split videos could not be matched back to labels.csv")
    merged = merged.sort_values(["split", "video_path"]).reset_index(drop=True)
    merged.to_csv(SPLITS_CSV, index=False, lineterminator="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Create the group-aware split manifest.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate the manifest even if a matching one already exists.",
    )
    args = parser.parse_args()

    frame, excluded, metadata = load_and_validate_labels()
    labels_sha256 = sha256_bytes(LABELS_CSV.read_bytes())

    if SPLITS_JSON.exists() and not args.force:
        existing = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
        existing_labels = existing.get("dataset", {}).get("labels_sha256")
        if existing_labels != labels_sha256:
            print(
                "ERROR: existing split manifest was built from a different labels.csv. "
                "Re-run with --force after confirming this is intended.",
                file=sys.stderr,
            )
            return 3
        problems = verify_manifest(existing)
        if problems:
            print("ERROR: existing manifest failed integrity checks:", file=sys.stderr)
            for problem in problems:
                print(f"  - {problem}", file=sys.stderr)
            return 3
        print("Reusing existing split manifest (labels.csv unchanged).")
        write_split_report(existing, SPLIT_REPORT_MD)
        write_splits_csv(frame, existing)
        print_split_summary(existing)
        print(f"Manifest: {SPLITS_JSON}")
        return 0

    if excluded:
        print(f"WARNING: excluding {len(excluded)} unreadable videos from the split.")

    labels = frame["label"].to_numpy()
    groups = frame["source_group"].astype(str).to_numpy()
    if len(set(groups)) < N_SPLITS:
        raise ValueError(
            f"Only {len(set(groups))} groups for {N_SPLITS} folds; cannot split safely"
        )

    folds, val_fold, test_fold, error = choose_val_test_folds(labels, groups)
    manifest, frame = build_manifest(
        frame, folds, val_fold, test_fold, error, metadata, labels_sha256
    )

    problems = verify_manifest(manifest)
    if problems:
        print("ERROR: generated manifest failed integrity checks:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 4

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_JSON.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_splits_csv(frame, manifest)
    write_split_report(manifest, SPLIT_REPORT_MD)

    print("Split manifest created.")
    print_split_summary(manifest)
    print(f"Manifest       : {SPLITS_JSON}")
    print(f"Assignment CSV : {SPLITS_CSV}")
    print(f"Report         : {SPLIT_REPORT_MD}")
    return 0


def print_split_summary(manifest: dict) -> None:
    print("")
    print(f"{'split':<12} {'videos':>7} {'groups':>7} {'Normal':>8} {'Shoplifting':>12}")
    for name in SPLIT_NAMES:
        payload = manifest["splits"][name]
        print(
            f"{name:<12} {payload['n_videos']:>7} {payload['n_groups']:>7} "
            f"{payload['class_counts']['Normal']:>8} "
            f"{payload['class_counts']['Shoplifting']:>12}"
        )
    print("")
    print("Group overlap:", manifest["integrity"]["group_overlap"])
    print("Test set locked:", manifest["test_set"]["locked"])


if __name__ == "__main__":
    raise SystemExit(main())
