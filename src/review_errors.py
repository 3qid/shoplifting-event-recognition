"""Build a fully local contact-sheet and video gallery for Phase 6 errors.

No video or image is uploaded anywhere. The gallery references local files and
can be opened directly in a browser.
"""

from __future__ import annotations

import argparse
import html
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    ERROR_REVIEW_DIR,
    PROJECT_ROOT as CONFIG_PROJECT_ROOT,
    TEST_ERROR_CSV,
    VALIDATION_ERROR_CSV,
)

TYPE_LABELS = {
    "false_positive": "False positive (Normal -> Shoplifting)",
    "false_negative": "False negative (Shoplifting -> Normal)",
}


def read_frames(video_path: str, n_frames: int) -> tuple[list[np.ndarray], list[int], float]:
    if n_frames < 1:
        raise ValueError("n_frames must be positive")
    capture = cv2.VideoCapture(str(CONFIG_PROJECT_ROOT / video_path))
    if not capture.isOpened():
        capture.release()
        return [], [], 0.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 0.0
    if frame_count <= 0:
        capture.release()
        return [], [], fps
    positions = np.linspace(0, frame_count - 1, n_frames).astype(int)
    frames = []
    used_positions = []
    for position in positions:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
        ok, frame = capture.read()
        if ok and frame is not None:
            frames.append(frame)
            used_positions.append(int(position))
    capture.release()
    return frames, used_positions, fps


def load_errors(split: str, error_type: str) -> pd.DataFrame:
    frames = []
    if split in ("validation", "all"):
        frames.append(pd.read_csv(VALIDATION_ERROR_CSV))
    if split in ("test", "all"):
        frames.append(pd.read_csv(TEST_ERROR_CSV))
    if not frames:
        raise ValueError(f"Unsupported split: {split}")
    errors = pd.concat(frames, ignore_index=True)
    if error_type != "all":
        normalized = {
            "fp": "false_positive",
            "fn": "false_negative",
        }.get(error_type, error_type)
        errors = errors[errors["error_type"] == normalized]
    return errors.reset_index(drop=True)


def make_contact_sheet(row: pd.Series, frames: list[np.ndarray], positions: list[int], fps: float, path: Path) -> None:
    if not frames:
        raise ValueError(f"No frames decoded for {row['video_path']}")
    thumb_width = 320
    thumb_height = 176
    columns = 4
    rows = math.ceil(len(frames) / columns)
    header_height = 70
    caption_height = 50
    gap = 6
    width = columns * thumb_width
    height = header_height + rows * thumb_height + caption_height
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    title = (
        f"{row['error_id']} | {row['true_label']} -> {row['predicted_label']} | "
        f"score={float(row['decision_score']):+.4f} | group={row['source_group']}"
    )
    cv2.putText(canvas, title[:110], (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 1, cv2.LINE_AA)
    subtitle = f"{row['video_path']} | {row['error_type']}"
    cv2.putText(canvas, subtitle[:110], (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 80, 80), 1, cv2.LINE_AA)

    for index, (frame, position) in enumerate(zip(frames, positions)):
        row_index = index // columns
        column_index = index % columns
        y = header_height + row_index * thumb_height
        x = column_index * thumb_width
        thumbnail = cv2.resize(frame, (thumb_width, thumb_height), interpolation=cv2.INTER_AREA)
        canvas[y : y + thumb_height, x : x + thumb_width] = thumbnail
        timestamp = position / fps if fps else 0.0
        cv2.putText(
            canvas,
            f"t={timestamp:.2f}s",
            (x + 6, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"t={timestamp:.2f}s",
            (x + 5, y + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        canvas,
        "Frames are evenly sampled proxies; they do not prove intent or a crime.",
        (10, height - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (60, 60, 60),
        1,
        cv2.LINE_AA,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
        raise RuntimeError(f"Unable to write contact sheet: {path}")


def middle_frame(video_path: str) -> np.ndarray:
    capture = cv2.VideoCapture(str(CONFIG_PROJECT_ROOT / video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Unable to open video for overview: {video_path}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count > 0:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_count // 2)
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        raise RuntimeError(f"No middle frame decoded for overview: {video_path}")
    return frame


def make_overview(errors: pd.DataFrame, path: Path) -> None:
    if errors.empty:
        return
    columns = 5
    rows = math.ceil(len(errors) / columns)
    thumb_width = 256
    thumb_height = 141
    caption_height = 42
    header_height = 45
    width = columns * thumb_width
    height = header_height + rows * (thumb_height + caption_height)
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.putText(
        canvas,
        "Phase 6 error overview: one middle frame per error video",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )

    for index, (_, row) in enumerate(errors.iterrows()):
        row_index = index // columns
        column_index = index % columns
        x = column_index * thumb_width
        y = header_height + row_index * (thumb_height + caption_height)
        frame = middle_frame(row["video_path"])
        canvas[y : y + thumb_height, x : x + thumb_width] = cv2.resize(
            frame, (thumb_width, thumb_height), interpolation=cv2.INTER_AREA
        )
        label = f"{row['error_id']} {row['true_label']}->{row['predicted_label']}"
        score_label = f"score={float(row['decision_score']):+.3f} group={row['source_group']}"
        cv2.putText(canvas, label, (x + 4, y + thumb_height + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, score_label, (x + 4, y + thumb_height + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (70, 70, 70), 1, cv2.LINE_AA)

    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90]):
        raise RuntimeError(f"Unable to write overview image: {path}")


def video_relative(video_path: str, output_dir: Path) -> str:
    target = (CONFIG_PROJECT_ROOT / video_path).resolve()
    relative = os.path.relpath(target, start=output_dir.resolve())
    return Path(relative).as_posix()


def gallery_relative_video(video_path: str, output_dir: Path) -> str:
    return html.escape(video_relative(video_path, output_dir))


def write_gallery(errors: pd.DataFrame, output_dir: Path, contact_files: dict[str, Path]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "<!doctype html>",
        "<html lang='en'>",
        "<head>",
        "<meta charset='utf-8'>",
        "<title>Phase 6 error review</title>",
        "<style>",
        "body{font-family:system-ui,sans-serif;margin:24px;background:#f7f7f8;color:#18181b}",
        "h1,h2{margin-top:28px}",
        ".card{background:white;border:1px solid #ddd;border-radius:10px;padding:14px;margin:16px 0}",
        ".meta{font-size:14px;color:#444;margin-bottom:10px}",
        ".review{display:grid;grid-template-columns:minmax(320px,1.1fr) minmax(320px,1fr);gap:14px;align-items:start}",
        "img,video{width:100%;max-width:100%;border:1px solid #ccc;border-radius:6px;background:#000}",
        ".note{background:#fff7e6;border:1px solid #f0c36d;padding:12px;border-radius:8px}",
        "code{background:#eee;padding:2px 4px;border-radius:4px}",
        "@media(max-width:900px){.review{grid-template-columns:1fr}}",
        "</style>",
        "</head>",
        "<body>",
        "<h1>Phase 6 local error review</h1>",
        "<div class='note'>Local files only. Nothing is uploaded. Labels are dataset-provided labels, not proof of theft or criminal intent. "
        "Sampled frames can miss the relevant action; use the video link for context.</div>",
        "<p>Open this file directly in a local browser. The <code>&lt;video&gt;</code> elements reference the original local MP4 files.</p>",
    ]

    for split in ("validation", "test"):
        subset = errors[errors["split"] == split]
        if subset.empty:
            continue
        lines.append(f"<h1>{split.capitalize()} errors ({len(subset)})</h1>")
        for error_type in ("false_positive", "false_negative"):
            typed = subset[subset["error_type"] == error_type]
            if typed.empty:
                continue
            lines.append(f"<h2>{TYPE_LABELS[error_type]} ({len(typed)})</h2>")
            for _, row in typed.iterrows():
                contact = contact_files[row["error_id"]]
                contact_relative = contact.relative_to(output_dir).as_posix()
                video_relative = gallery_relative_video(row["video_path"], output_dir)
                lines.extend(
                    [
                        "<div class='card'>",
                        f"<div class='meta'><strong>{html.escape(row['error_id'])}</strong> | "
                        f"true={html.escape(row['true_label'])} | predicted={html.escape(row['predicted_label'])} | "
                        f"score={float(row['decision_score']):+.4f} | group={html.escape(row['source_group'])} | "
                        f"<code>{html.escape(row['video_path'])}</code></div>",
                        "<div class='review'>",
                        f"<img src='{html.escape(contact_relative)}' alt='contact sheet for {html.escape(row['error_id'])}'>",
                        f"<video controls preload='none' src='{video_relative}'></video>",
                        "</div>",
                        "</div>",
                    ]
                )

    lines.extend(["</body>", "</html>", ""])
    (output_dir / "index.html").write_text("\n".join(lines), encoding="utf-8")


def write_readme(output_dir: Path) -> None:
    text = """# Local Phase 6 error review

This folder is generated by `src/review_errors.py`. All content is local.

## Open the gallery

```powershell
python src/review_errors.py --split all --error-type all
start reports/error_review/index.html
```

The HTML references the original local MP4 files with relative paths. It does
not upload anything.

## Regenerate

```powershell
python src/review_errors.py --split validation --error-type false_positive
python src/review_errors.py --split test --error-type false_negative
python src/review_errors.py --split all --error-type all --frames 8
```

## Files

- `index.html`: per-error contact sheet and local video player.
- `<split>/*_contact.jpg`: eight sampled frames per error video.
- `overview_validation.jpg`, `overview_test.jpg`: one middle frame per error.
- `review_manifest.csv`: paths and labels for every reviewed error.

Use the videos for context. A sampled frame or clip does not establish intent,
theft, or a crime. Labels are the dataset-provided video-level labels.
"""
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def run_review(split: str, error_type: str, n_frames: int, output_dir: Path, limit: int | None = None) -> pd.DataFrame:
    if n_frames < 1:
        raise ValueError("n_frames must be positive")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    errors = load_errors(split, error_type)
    if limit is not None:
        errors = errors.head(limit).copy()
    if errors.empty:
        raise ValueError("No errors matched the requested filters")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    contact_files = {}

    for _, row in errors.iterrows():
        frames, positions, fps = read_frames(row["video_path"], n_frames)
        contact_path = output_dir / row["split"] / f"{row['error_id']}_contact.jpg"
        make_contact_sheet(row, frames, positions, fps, contact_path)
        contact_files[row["error_id"]] = contact_path
        manifest_rows.append(
            {
                "split": row["split"],
                "error_id": row["error_id"],
                "error_type": row["error_type"],
                "video_path": row["video_path"],
                "source_group": row["source_group"],
                "true_label": row["true_label"],
                "predicted_label": row["predicted_label"],
                "decision_score": row["decision_score"],
                "contact_sheet": Path(os.path.relpath(contact_path, output_dir)).as_posix(),
                "local_video_link": video_relative(row["video_path"], output_dir),
            }
        )

    for split_name in ("validation", "test"):
        subset = errors[errors["split"] == split_name]
        if not subset.empty:
            make_overview(subset, output_dir / f"overview_{split_name}.jpg")

    write_gallery(errors, output_dir, contact_files)
    write_readme(output_dir)
    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(output_dir / "review_manifest.csv", index=False)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test", "all"], default="all")
    parser.add_argument(
        "--error-type",
        choices=["all", "false_positive", "false_negative", "fp", "fn"],
        default="all",
    )
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=ERROR_REVIEW_DIR)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    manifest = run_review(
        split=args.split,
        error_type=args.error_type,
        n_frames=args.frames,
        output_dir=args.output_dir,
        limit=args.limit,
    )
    print(f"Reviewed {len(manifest)} errors")
    print(f"Gallery: {args.output_dir / 'index.html'}")
    print(f"Manifest: {args.output_dir / 'review_manifest.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
