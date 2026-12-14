from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import accuracy_runner as ar
from src.config import PROJECT_ROOT
from src.v2 import metrics as v2metrics
from src.v2.paths import FIGURES_DIR, MODELS_DIR, RESULTS_DIR


def pooled_oof(exp: str) -> pd.DataFrame:
    directory = MODELS_DIR / exp
    rows = []
    for path in sorted(directory.glob("fold_*.npz")):
        with np.load(path, allow_pickle=True) as data:
            repeat = int(path.stem.split("_")[1])
            fold = int(path.stem.split("_")[2])
            probabilities = np.asarray(data["eval_probabilities"], dtype=np.float32)
            rows.append(
                pd.DataFrame(
                    {
                        "repeat": repeat,
                        "fold": fold,
                        "row_index": np.asarray(data["eval_indices"], dtype=np.int64),
                        "video_path": np.asarray([str(value) for value in data["eval_paths"]], dtype=object),
                        "group": np.asarray([str(value) for value in data["eval_groups"]], dtype=object),
                        "y": np.asarray(data["eval_y"], dtype=np.int64),
                        "probability": v2metrics.positive_probabilities(probabilities),
                        "threshold": float(np.asarray(data["threshold"]).item()),
                    }
                )
            )
    if not rows:
        raise FileNotFoundError(f"No fold predictions for {exp}")
    frame = pd.concat(rows, ignore_index=True)
    frame["prediction"] = (frame["probability"] >= frame["threshold"]).astype(int)
    frame["error"] = (frame["prediction"] != frame["y"]).astype(int)
    frame["confidence"] = np.maximum(frame["probability"], 1.0 - frame["probability"])
    frame["high_confidence_error"] = ((frame["confidence"] >= 0.9) & (frame["error"] == 1)).astype(int)
    return frame


def diagnostics(exp: str) -> dict:
    frame = pooled_oof(exp)
    analysis_dir = RESULTS_DIR / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    group_table = (
        frame.groupby("group")
        .agg(n_videos=("error", "size"), errors=("error", "sum"), error_rate=("error", "mean"), n_labels=("y", "nunique"))
        .reset_index()
        .sort_values(["error_rate", "n_videos"], ascending=False)
    )
    group_table["label_mix"] = np.where(group_table["n_labels"] > 1, "mixed", "single")
    group_table.to_csv(analysis_dir / f"{exp}_group_errors.csv", index=False)
    mixed = group_table[group_table["label_mix"] == "mixed"]
    single = group_table[group_table["label_mix"] == "single"]
    errors = frame[frame["error"] == 1]
    fp = int(((frame["y"] == 0) & (frame["prediction"] == 1)).sum())
    fn = int(((frame["y"] == 1) & (frame["prediction"] == 0)).sum())
    summary = {
        "experiment": exp,
        "n_predictions": int(len(frame)),
        "n_videos": int(frame["video_path"].nunique()),
        "errors": int(frame["error"].sum()),
        "error_rate": float(frame["error"].mean()),
        "false_positives": fp,
        "false_negatives": fn,
        "high_confidence_errors": int(frame["high_confidence_error"].sum()),
        "high_confidence_error_fraction": float(frame.loc[frame["error"] == 1, "high_confidence_error"].mean()) if len(errors) else 0.0,
        "mixed_group_error_rate": float(mixed["errors"].sum() / mixed["n_videos"].sum()) if len(mixed) else 0.0,
        "single_group_error_rate": float(single["errors"].sum() / single["n_videos"].sum()) if len(single) else 0.0,
        "mixed_group_count": int(len(mixed)),
        "single_group_count": int(len(single)),
        "worst_groups": group_table.head(10).to_dict(orient="records"),
    }
    (analysis_dir / f"{exp}_diagnostics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    frame.to_csv(analysis_dir / f"{exp}_oof.csv", index=False)
    return summary


def confusion_figure(exp: str) -> Path:
    frame = pooled_oof(exp)
    matrix = np.zeros((2, 2), dtype=int)
    for (truth, predicted), count in frame.groupby(["y", "prediction"]).size().items():
        matrix[int(truth), int(predicted)] = int(count)
    figure, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center", fontsize=14)
    axis.set_xticks([0, 1], ["Normal", "Shoplifting"])
    axis.set_yticks([0, 1], ["Normal", "Shoplifting"])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title(f"{exp}: pooled OOF confusion")
    figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()
    path = FIGURES_DIR / f"{exp}_confusion.png"
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def error_case_figures(exp: str, limit: int = 5) -> tuple[Path, list[dict]]:
    frame = pooled_oof(exp)
    errors = frame[frame["error"] == 1].sort_values("confidence", ascending=False)
    unique = errors.drop_duplicates("video_path").head(limit)
    figures = []
    hypotheses = []
    for index, row in enumerate(unique.itertuples(index=False)):
        video_path = PROJECT_ROOT / str(row.video_path)
        try:
            frames = ar.decode_uniform_frames(video_path, 5)
        except Exception as exc:
            frames = np.zeros((5, 224, 224, 3), dtype=np.uint8)
            hypotheses.append({"video_path": str(row.video_path), "note": f"frame decode failed: {exc}"})
            continue
        figure, axes = plt.subplots(1, 5, figsize=(14, 3))
        for position, axis in enumerate(axes):
            axis.imshow(frames[position])
            axis.axis("off")
            axis.set_title(f"t{position}")
        figure.suptitle(
            f"{exp} case {index + 1}: true={row.y} pred={row.prediction} p={row.probability:.3f} group={row.group}",
            fontsize=10,
        )
        figure.tight_layout()
        path = FIGURES_DIR / f"{exp}_error_{index + 1}.png"
        figure.savefig(path, dpi=110)
        plt.close(figure)
        figures.append(path)
        hypotheses.append(
            {
                "video_path": str(row.video_path),
                "group": str(row.group),
                "true_label": int(row.y),
                "predicted_label": int(row.prediction),
                "positive_probability": float(row.probability),
                "confidence": float(row.confidence),
                "hypothesis": "Diagnostic only: high-confidence error may reflect scene/appearance or mixed-label source-group similarity; no causal claim is made.",
            }
        )
    (RESULTS_DIR / "analysis" / f"{exp}_error_cases.json").write_text(json.dumps(hypotheses, indent=2) + "\n", encoding="utf-8")
    return figures, hypotheses


def group_error_figure(exp: str) -> Path:
    frame = pooled_oof(exp)
    table = frame.groupby("group").agg(error_rate=("error", "mean"), n=("error", "size")).reset_index()
    table = table[table["n"] >= 2].sort_values("error_rate", ascending=False).head(15)
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.barh(table["group"][::-1], table["error_rate"][::-1], color="#b55555")
    axis.set_xlabel("Mean OOF error rate")
    axis.set_title(f"{exp}: groups with at least two videos")
    figure.tight_layout()
    path = FIGURES_DIR / f"{exp}_group_errors.png"
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path
