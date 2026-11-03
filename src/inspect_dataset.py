"""Phase 2 dataset inventory.

Reads the existing video folders without modifying them, verifies that every
clip can be opened, writes data/annotations/labels.csv, and produces a JSON
plus a human-readable Markdown report.

The labels come from the two source folders. They are video-level labels
provided by the dataset publisher, not independently verified facts.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    ANNOTATIONS_DIR,
    CLASS_NAMES,
    DATASET_DOI,
    DATASET_REPORT_JSON,
    DATASET_REPORT_MD,
    LABEL_SOURCE,
    LABELS_CSV,
    PUBLISHED_COUNTS,
    RAW_CLASS_DIRS,
    REPORTS_DIR,
    VIDEO_EXTENSIONS,
    relative_posix,
    source_group_from_filename,
)

REPORT_VERSION = 1


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def json_safe(value):
    """Convert numpy scalars and Paths to JSON-serialisable values."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        float_value = float(value)
        return None if np.isnan(float_value) else float_value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def discover_videos() -> list[dict]:
    records: list[dict] = []
    for label, root in RAW_CLASS_DIRS.items():
        if not root.exists():
            raise FileNotFoundError(f"Expected source folder is missing: {root}")
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
                records.append({"path": path, "label": label})
    records.sort(key=lambda item: relative_posix(item["path"]))
    return records


def inventory_files() -> dict:
    per_class = {}
    extras = []
    for label, root in RAW_CLASS_DIRS.items():
        if not root.exists():
            continue
        files = [p for p in root.rglob("*") if p.is_file()]
        by_ext = Counter(p.suffix.lower() or "<no extension>" for p in files)
        per_class[label] = {
            "total_files": len(files),
            "by_extension": dict(sorted(by_ext.items())),
        }
        for path in files:
            if path.suffix.lower() not in VIDEO_EXTENSIONS:
                extras.append(
                    {
                        "path": relative_posix(path),
                        "extension": path.suffix.lower(),
                        "size_bytes": path.stat().st_size,
                    }
                )
    return {"per_class": per_class, "non_video_files": extras}


def sample_hash(path: Path, block_size: int = 65536) -> str:
    """Cheap fingerprint of size plus first/last 64 KiB."""
    size = path.stat().st_size
    digest = hashlib.md5()
    with path.open("rb") as handle:
        digest.update(handle.read(block_size))
        if size > block_size:
            handle.seek(max(0, size - block_size))
            digest.update(handle.read(block_size))
    digest.update(str(size).encode("ascii"))
    return digest.hexdigest()


def full_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_video(path: Path) -> dict:
    """Open and decode the first and last frame of one video."""
    result = {
        "readable": False,
        "error": "",
        "warnings": [],
        "width": None,
        "height": None,
        "fps": None,
        "frame_count": None,
        "duration_s": None,
        "last_frame_readable": None,
    }
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            result["error"] = "OpenCV could not open the file"
            return result

        ok, frame = capture.read()
        if not ok or frame is None:
            result["error"] = "OpenCV opened the file but could not decode the first frame"
            return result

        frame_height, frame_width = frame.shape[:2]
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or frame_width)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or frame_height)

        duration = None
        if fps > 0 and frame_count > 0:
            duration = frame_count / fps
        else:
            result["warnings"].append("fps or frame count unavailable; duration unknown")

        last_frame_readable = None
        if frame_count > 1:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_count - 1)
            ok_last, _ = capture.read()
            last_frame_readable = bool(ok_last)
            if not ok_last:
                result["warnings"].append("last frame could not be decoded")

        if duration is not None and not (0 < duration < 3600):
            result["warnings"].append(
                f"unusual duration reported: {duration:.2f}s; frame count may be wrong"
            )

        result.update(
            {
                "readable": True,
                "width": width,
                "height": height,
                "fps": fps,
                "frame_count": frame_count,
                "duration_s": duration,
                "last_frame_readable": last_frame_readable,
            }
        )
        return result
    except Exception as exc:  # noqa: BLE001 - report, do not silently drop
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    finally:
        capture.release()


def environment_info() -> dict:
    packages = [
        "numpy",
        "pandas",
        "scikit-learn",
        "opencv-python-headless",
        "torch",
        "torchvision",
        "pillow",
        "matplotlib",
        "streamlit",
        "pytest",
    ]
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        "opencv_runtime": cv2.__version__,
    }


def find_duplicates(records: list[dict]) -> dict:
    by_name = defaultdict(list)
    by_size = defaultdict(list)
    by_sample = defaultdict(list)
    for record in records:
        rel = record["video_path"]
        by_name[Path(rel).name].append(rel)
        by_size[record["size_bytes"]].append(rel)
        by_sample[record["sample_hash"]].append(rel)

    duplicate_names = {k: v for k, v in by_name.items() if len(v) > 1}
    same_size_groups = {str(k): v for k, v in by_size.items() if len(v) > 1}

    exact_duplicates = []
    for size, rels in by_size.items():
        if len(rels) < 2:
            continue
        hashes = defaultdict(list)
        for rel in rels:
            hashes[full_md5(PROJECT_ROOT / rel)].append(rel)
        for digest, paths in hashes.items():
            if len(paths) > 1:
                exact_duplicates.append(
                    {"md5": digest, "size_bytes": size, "videos": paths}
                )

    candidate_groups = {
        k: v for k, v in by_sample.items() if len(v) > 1
    }
    return {
        "duplicate_basenames": duplicate_names,
        "same_size_groups": same_size_groups,
        "exact_duplicates": exact_duplicates,
        "sample_hash_groups": candidate_groups,
    }


def build_report(records: list[dict], inventory: dict, duplicates: dict, env: dict) -> dict:
    labels = [r["label"] for r in records]
    class_counts = {name: labels.count(name) for name in CLASS_NAMES}
    class_counts["Total"] = len(records)

    readable = [r for r in records if r["readable"]]
    unreadable = [r for r in records if not r["readable"]]

    group_members = defaultdict(list)
    for record in records:
        group_members[record["source_group"]].append(record)

    mixed_groups = {}
    for group, members in group_members.items():
        counts = Counter(m["label"] for m in members)
        if len(counts) > 1:
            mixed_groups[group] = dict(counts)

    group_sizes = Counter(len(members) for members in group_members.values())

    durations = [r["duration_s"] for r in records if r["duration_s"] is not None]
    resolutions = Counter(
        (r["width"], r["height"]) for r in records if r["width"] and r["height"]
    )
    warnings = [
        {"video_path": r["video_path"], "warning": w}
        for r in records
        for w in r["warnings"]
    ]

    published_difference = {
        "Normal": class_counts["Normal"] - PUBLISHED_COUNTS["Normal"],
        "Shoplifting": class_counts["Shoplifting"] - PUBLISHED_COUNTS["Shoplifting"],
        "Total": class_counts["Total"] - PUBLISHED_COUNTS["Total"],
    }

    return {
        "report_version": REPORT_VERSION,
        "generated_utc": utc_now(),
        "project_root": ".",
        "dataset": {
            "title": "Development of Dataset for Detection of Various Events",
            "doi": DATASET_DOI,
            "label_source": LABEL_SOURCE,
            "label_type": "video-level source-folder labels (not independently verified)",
        },
        "published_counts": PUBLISHED_COUNTS,
        "actual_counts": class_counts,
        "difference_from_published": published_difference,
        "file_inventory": inventory,
        "videos": {
            "total": len(records),
            "readable": len(readable),
            "unreadable": len(unreadable),
            "unreadable_list": [
                {"video_path": r["video_path"], "error": r["error"]} for r in unreadable
            ],
            "warnings": warnings,
            "duration_s": {
                "count": len(durations),
                "min": min(durations) if durations else None,
                "max": max(durations) if durations else None,
                "mean": float(np.mean(durations)) if durations else None,
                "median": float(np.median(durations)) if durations else None,
            },
            "resolutions": [
                {"width": w, "height": h, "count": c}
                for (w, h), c in resolutions.most_common()
            ],
        },
        "groups": {
            "definition": "main<ID> extracted from the clip filename",
            "unique_groups": len(group_members),
            "video_count_distribution": {
                str(k): v for k, v in sorted(group_sizes.items())
            },
            "mixed_label_group_count": len(mixed_groups),
            "videos_in_mixed_label_groups": sum(
                sum(counts.values()) for counts in mixed_groups.values()
            ),
            "mixed_label_groups": mixed_groups,
        },
        "duplicates": duplicates,
        "environment": env,
    }


def format_value(value, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_markdown(report: dict, output_path: Path) -> None:
    actual = report["actual_counts"]
    published = report["published_counts"]
    diff = report["difference_from_published"]
    videos = report["videos"]
    groups = report["groups"]
    env = report["environment"]

    lines = [
        "# Dataset Inventory Report",
        "",
        f"Generated: `{report['generated_utc']}`",
        "",
        "## Source and labels",
        "",
        f"- Dataset: **{report['dataset']['title']}**",
        f"- DOI: {report['dataset']['doi']}",
        f"- Label source: `{report['dataset']['label_source']}`",
        "- Label type: video-level labels taken from the source folders. "
        "They are **not** independently verified legal conclusions about behaviour.",
        "- No timestamps, bounding boxes, or person identities are provided.",
        "",
        "## Actual counts vs published counts",
        "",
        "| Class | Actual videos | Published | Difference |",
        "|---|---:|---:|---:|",
        f"| Normal | {actual['Normal']} | {published['Normal']} | {diff['Normal']:+d} |",
        f"| Shoplifting | {actual['Shoplifting']} | {published['Shoplifting']} | {diff['Shoplifting']:+d} |",
        f"| **Total** | **{actual['Total']}** | **{published['Total']}** | **{diff['Total']:+d}** |",
        "",
        "The published totals do not match the files in this workspace. "
        "The numbers above are the counts actually found and are the ones used by the project.",
        "",
        "### File inventory",
        "",
        "| Folder | All files | Videos | Other files |",
        "|---|---:|---:|---:|",
    ]
    for label in CLASS_NAMES:
        class_inv = report["file_inventory"]["per_class"].get(label, {})
        ext = class_inv.get("by_extension", {})
        total_files = class_inv.get("total_files", 0)
        video_count = sum(v for ext_name, v in ext.items() if ext_name in VIDEO_EXTENSIONS)
        lines.append(
            f"| {label} | {total_files} | {video_count} | {total_files - video_count} |"
        )

    extras = report["file_inventory"].get("non_video_files", [])
    if extras:
        lines += ["", "Non-video files (excluded from the video dataset):", ""]
        for extra in extras:
            lines.append(f"- `{extra['path']}` ({extra['extension']})")

    lines += [
        "",
        "## Video verification",
        "",
        f"- Videos discovered: **{videos['total']}**",
        f"- Successfully opened and first frame decoded: **{videos['readable']}**",
        f"- Unreadable: **{videos['unreadable']}**",
        "- Durations (seconds): "
        f"min {format_value(videos['duration_s']['min'])}, "
        f"max {format_value(videos['duration_s']['max'])}, "
        f"mean {format_value(videos['duration_s']['mean'])}, "
        f"median {format_value(videos['duration_s']['median'])}",
        "",
        "Resolutions:",
        "",
        "| Width | Height | Videos |",
        "|---:|---:|---:|",
    ]
    for row in videos["resolutions"]:
        lines.append(f"| {row['width']} | {row['height']} | {row['count']} |")

    if videos["unreadable_list"]:
        lines += ["", "### Unreadable videos", ""]
        for item in videos["unreadable_list"]:
            lines.append(f"- `{item['video_path']}` — {item['error']}")
    else:
        lines += ["", "No unreadable videos were found."]

    if videos["warnings"]:
        lines += ["", "### Warnings", ""]
        for item in videos["warnings"]:
            lines.append(f"- `{item['video_path']}` — {item['warning']}")

    lines += [
        "",
        "## Recording groups (leakage control)",
        "",
        f"- Unique source recording IDs (`main<ID>`): **{groups['unique_groups']}**",
        f"- Groups containing both labels: **{groups['mixed_label_group_count']}**",
        f"- Videos inside those mixed-label groups: **{groups['videos_in_mixed_label_groups']}**",
        "",
        "A group is defined by the `main<ID>` filename prefix. Clips from the same "
        "recording can appear in both source folders, so group-aware splitting is required.",
        "",
        "### Group size distribution",
        "",
        "| Videos in group | Number of groups |",
        "|---:|---:|",
    ]
    for size, count in groups["video_count_distribution"].items():
        lines.append(f"| {size} | {count} |")

    duplicates = report["duplicates"]
    lines += ["", "## Duplicate checks", ""]
    lines.append(
        f"- Duplicate basenames: **{len(duplicates['duplicate_basenames'])}**"
    )
    lines.append(
        f"- Same-size file groups: **{len(duplicates['same_size_groups'])}**"
    )
    lines.append(f"- Exact duplicate videos (full MD5): **{len(duplicates['exact_duplicates'])}**")
    lines.append(
        f"- Identical sample-hash groups (first/last 64 KiB + size): "
        f"**{len(duplicates['sample_hash_groups'])}**"
    )
    if duplicates["exact_duplicates"]:
        lines += ["", "Exact duplicate sets:", ""]
        for item in duplicates["exact_duplicates"]:
            lines.append(f"- MD5 `{item['md5']}`: " + ", ".join(f"`{p}`" for p in item["videos"]))

    lines += [
        "",
        "## Environment",
        "",
        f"- Python: `{env['python']}`",
        f"- Platform: `{env['platform']}`",
        "",
        "| Package | Version |",
        "|---|---|",
    ]
    for package, version in env["packages"].items():
        lines.append(f"| {package} | {version or 'not installed'} |")

    lines += [
        "",
        "## Notes",
        "",
        "- Original videos were opened read-only; nothing was moved, renamed, or deleted.",
        "- The `readable` column in `labels.csv` marks videos that OpenCV could open and decode.",
        "- Source-folder labels are preserved even when the underlying content was not re-verified.",
        "",
    ]

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    print("Inspecting dataset (read-only)...")
    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    records = discover_videos()
    if not records:
        print("ERROR: no videos found in the expected source folders.", file=sys.stderr)
        return 1

    rows = []
    for index, item in enumerate(records, start=1):
        path = item["path"]
        probe = probe_video(path)
        size = path.stat().st_size
        row = {
            "video_path": relative_posix(path),
            "label": item["label"],
            "label_source": LABEL_SOURCE,
            "source_group": source_group_from_filename(path.name),
            "duration_s": probe["duration_s"],
            "width": probe["width"],
            "height": probe["height"],
            "fps": probe["fps"],
            "frame_count": probe["frame_count"],
            "readable": probe["readable"],
            "last_frame_readable": probe["last_frame_readable"],
            "size_bytes": size,
            "sample_hash": sample_hash(path),
            "error": probe["error"],
            "warnings": "; ".join(probe["warnings"]),
        }
        rows.append(row)
        if index % 100 == 0 or index == len(records):
            print(f"  checked {index}/{len(records)} videos")

    frame = pd.DataFrame(rows).sort_values("video_path").reset_index(drop=True)
    frame.to_csv(LABELS_CSV, index=False, lineterminator="\n")

    inventory = inventory_files()
    duplicates = find_duplicates(rows)
    env = environment_info()
    report = build_report(rows, inventory, duplicates, env)

    DATASET_REPORT_JSON.write_text(
        json.dumps(json_safe(report), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_markdown(report, DATASET_REPORT_MD)

    actual = report["actual_counts"]
    print("")
    print("Inventory complete")
    print(f"  Normal videos      : {actual['Normal']}")
    print(f"  Shoplifting videos : {actual['Shoplifting']}")
    print(f"  Total videos       : {actual['Total']}")
    print(f"  Published total    : {PUBLISHED_COUNTS['Total']} ({actual['Total'] - PUBLISHED_COUNTS['Total']:+d})")
    print(f"  Unreadable         : {report['videos']['unreadable']}")
    print(f"  Recording groups   : {report['groups']['unique_groups']}")
    print(f"  Labels CSV         : {LABELS_CSV}")
    print(f"  JSON report        : {DATASET_REPORT_JSON}")
    print(f"  Markdown report    : {DATASET_REPORT_MD}")

    if report["videos"]["unreadable"]:
        print("")
        print("WARNING: some videos could not be read. See the report.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
