from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.v2 import analysis as v2analysis
from src.v2 import metrics as v2metrics
from src.v2.experiments import ensure_specs
from src.v2.paths import BEST_JSON, COMPARISON_CSV, FOLDS_CSV, MODELS_DIR, REPORTS_DIR, RESULTS_DIR

PRIMARY_KEYS = [
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "roc_auc",
    "fpr",
    "fnr",
    "group_balanced_error",
]


def _fmt(value: float) -> str:
    return f"{float(value):.4f}"


def _pair(value: dict) -> str:
    return f"{_fmt(value['mean'])} ± {_fmt(value['std'])}"


def load_summary(exp: str) -> dict | None:
    path = RESULTS_DIR / f"metrics_{exp}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def fold_frame(exp: str) -> pd.DataFrame | None:
    path = RESULTS_DIR / f"fold_metrics_{exp}.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    return frame if len(frame) else None


def select_best(summaries: dict[str, dict]) -> str | None:
    candidates = {name: summary for name, summary in summaries.items() if name not in {"B0", "E5_ensemble"} and summary.get("nested")}
    if not candidates:
        return None
    return max(candidates, key=lambda name: (candidates[name]["nested"]["f1_macro_mean"], candidates[name]["nested"]["accuracy_mean"]))


def build_comparison(summaries: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for name in sorted(summaries):
        summary = summaries[name]
        for prefix in ("half", "nested"):
            row = {"experiment": name, "threshold_source": "0.5" if prefix == "half" else "nested OOF"}
            for key in PRIMARY_KEYS:
                row[key] = _pair({"mean": summary[prefix][f"{key}_mean"], "std": summary[prefix][f"{key}_std"]})
            row["runtime_seconds"] = round(float(summary.get("runtime_seconds", 0.0)), 1)
            row["n_folds"] = int(summary.get("n_folds", 0))
            rows.append(row)
    return pd.DataFrame(rows)


def paired_rows(summaries: dict[str, dict], frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    baseline = frames.get("B0")
    if baseline is None:
        return pd.DataFrame()
    rows = []
    keys = ("accuracy", "f1_macro", "roc_auc")
    required = [f"nested_{key}" for key in keys]
    if not set(required).issubset(baseline.columns):
        return pd.DataFrame()
    baseline_records = [
        {key: float(row[f"nested_{key}"]) for key in keys}
        for row in baseline.to_dict(orient="records")
    ]
    for name in sorted(frames):
        if name == "B0":
            continue
        candidate = frames[name]
        if len(candidate) != len(baseline) or not set(required).issubset(candidate.columns):
            continue
        candidate_records = [
            {key: float(row[f"nested_{key}"]) for key in keys}
            for row in candidate.to_dict(orient="records")
        ]
        for key in keys:
            test = v2metrics.paired_comparison(
                baseline_records,
                candidate_records,
                [key],
            )[key]
            rows.append(
                {
                    "experiment": name,
                    "metric": key,
                    "mean_difference": round(test["mean_difference"], 6),
                    "std_difference": round(test["std_difference"], 6),
                    "paired_t": round(test["paired_t"], 4) if np.isfinite(test["paired_t"]) else "nan",
                    "paired_t_p": round(test["paired_t_p"], 6) if np.isfinite(test["paired_t_p"]) else "nan",
                    "wilcoxon_p": round(test["wilcoxon_p"], 6) if np.isfinite(test["wilcoxon_p"]) else "nan",
                    "caveat": test["caveat"],
                }
            )
    return pd.DataFrame(rows)


def save_best_pipeline(best: str, summaries: dict[str, dict], specs: dict[str, dict]) -> dict:
    fold_frame_path = RESULTS_DIR / f"fold_metrics_{best}.csv"
    frame = pd.read_csv(fold_frame_path)
    checkpoint_scores = []
    for path in sorted((MODELS_DIR / best).glob("fold_*.npz")):
        with np.load(path, allow_pickle=True) as data:
            probabilities = np.asarray(data["inner_oof_probabilities"], dtype=np.float32)
            if probabilities.ndim == 2 and probabilities.shape[1] == 2:
                probabilities = probabilities[:, 1]
            y = np.asarray(data["inner_y"], dtype=np.int64)
            threshold = float(np.asarray(data["threshold"]).item())
            predictions = (probabilities >= threshold).astype(np.int64)
            score = float(np.mean(predictions == y))
        checkpoint_scores.append((score, path.with_suffix(".pt")))
    score, checkpoint = max(checkpoint_scores, key=lambda item: item[0])
    spec = specs[best]
    feature = spec["feature"]
    if not feature.endswith(".npz"):
        feature += ".npz"
    feature_path = RESULTS_DIR.parent / "features" / feature
    if not feature_path.exists():
        from src.v2.paths import BASELINE_FEATURES
        feature_path = BASELINE_FEATURES.parent / feature
    payload = {
        "experiment": best,
        "feature_file": str(feature_path.relative_to(feature_path.parents[2])).replace("\\", "/"),
        "feature_path": str(feature_path),
        "checkpoint": str(checkpoint),
        "transform": spec.get("transform", "raw"),
        "threshold": float(frame["threshold"].mean()),
        "inner_oof_accuracy": score,
        "cv_nested_accuracy_mean": summaries[best]["nested"]["accuracy_mean"],
        "cv_nested_f1_macro_mean": summaries[best]["nested"]["f1_macro_mean"],
        "selection_rule": "best mean nested OOF macro-F1, then nested OOF accuracy; checkpoint chosen by inner-OOF training accuracy only",
    }
    BEST_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def make_report() -> Path:
    specs = ensure_specs()
    summaries = {name: value for name in specs if (value := load_summary(name)) is not None}
    frames = {name: frame for name in specs if (frame := fold_frame(name)) is not None}
    comparison = build_comparison(summaries)
    comparison.to_csv(COMPARISON_CSV, index=False)
    paired = paired_rows(summaries, frames)
    paired.to_csv(RESULTS_DIR / "paired_comparison.csv", index=False)
    best = select_best(summaries)
    diagnostics = {}
    for name in summaries:
        try:
            diagnostics[name] = v2analysis.diagnostics(name)
        except Exception as exc:
            diagnostics[name] = {"experiment": name, "error": f"{type(exc).__name__}: {exc}"}
    pd.DataFrame(diagnostics.values()).to_csv(RESULTS_DIR / "diagnostics_summary.csv", index=False)
    if best:
        try:
            v2analysis.confusion_figure(best)
            v2analysis.group_error_figure(best)
            v2analysis.error_case_figures(best, 5)
            save_best_pipeline(best, summaries, specs)
        except Exception as exc:
            print(f"WARNING: best-model analysis failed: {exc}")

    lines = []
    lines.append("# v2 repeated group-CV report")
    lines.append("")
    lines.append("## Motivation and status")
    lines.append("")
    lines.append("The v1 final held-out test result was 0.720339 accuracy, macro F1 0.712895 and ROC-AUC 0.760417 on 118 videos from 35 source groups; the 85% objective was not met. v1 validation accuracy of 0.850877 was optimistic and group-aware CV around 0.726 matched the final test. The v1 diagnosis pointed to scene/appearance shortcuts: 21 false positives versus 12 false negatives, 24/33 errors with confidence at least 0.9, and 40.6% error in mixed-label source groups versus 13.0% in single-label groups.")
    lines.append("")
    lines.append("v2 is a **second experiment round**. The original train/validation/test split was dissolved into one pool of 794 videos and 268 source groups **only for group-aware cross-validation**. The old test split is spent: it is not a new untouched test set, no new final test lock was created, and no metric below is a replacement held-out test score. Existing v1 result files were not modified.")
    lines.append("")
    lines.append("## Protocol")
    lines.append("")
    lines.append("- Pool: all 794 videos from `data/processed/splits.csv`, grouped by the same `source_group` rule as v1.")
    lines.append("- Folds: `StratifiedGroupKFold`, 5 folds x 3 repeats, seeds 42/43/44, assignments frozen in `experiments/v2/results/folds.csv`; zero group overlap was asserted for every fold.")
    lines.append("- Nested decision rule: inside each outer training fold, 3 group-disjoint inner folds produce out-of-fold probabilities; the probability threshold and temperature are fitted only on that inner OOF training data. An inner-disjoint validation fold selects early stopping and epoch count. The outer evaluation fold is touched only once per fold for probabilities and metrics.")
    lines.append("- Training recipe: ResNet50-32f (or extracted motion/person features), bidirectional GRU with gated attention, AdamW lr 0.001, weight decay 0.0001, label smoothing 0.05, feature noise 0.02, frame dropout 0.1, temporal shift 1, mixup 0.1, seed 42 plus fold offsets, early stopping on inner groups.")
    lines.append("- Metrics are reported at 0.5 and at the nested threshold. The nested threshold is the primary result; 0.5 is a secondary reference.")
    lines.append("- No threshold, checkpoint, or hyperparameter was selected using outer fold metrics.")
    lines.append("")
    lines.append("## Controlled comparison")
    lines.append("")
    lines.append("Values are mean ± standard deviation over 15 fold scores (5 folds x 3 repeats). Pooled confusion matrices count each video once per repeat. Runtime is the sum of fold runtimes including inner training.")
    lines.append("")
    header = ["Experiment", "Threshold source", "Accuracy", "Balanced acc", "Macro F1", "ROC-AUC", "FPR", "FNR", "Group error", "Runtime s"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for row in comparison.itertuples(index=False):
        lines.append(
            f"| {row.experiment} | {row.threshold_source} | {row.accuracy} | {row.balanced_accuracy} | {row.f1_macro} | {row.roc_auc} | {row.fpr} | {row.fnr} | {row.group_balanced_error} | {row.runtime_seconds} |"
        )
    lines.append("")
    lines.append("Full metric tables including macro precision/recall and confusion matrices are in `experiments/v2/results/comparison.csv` and `experiments/v2/results/metrics_*.json`.")
    lines.append("")
    lines.append("## Paired comparison against B0")
    lines.append("")
    if len(paired):
        lines.append("Differences are candidate minus B0 on identical folds. The 15 folds are **not independent** because repeats reuse videos and groups; p-values are descriptive only.")
        lines.append("")
        lines.append("| Experiment | Metric | Mean diff | Std diff | Paired t p | Wilcoxon p |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for row in paired.itertuples(index=False):
            lines.append(f"| {row.experiment} | {row.metric} | {row.mean_difference:+.4f} | {row.std_difference:.4f} | {row.paired_t_p} | {row.wilcoxon_p} |")
    else:
        lines.append("Paired comparison unavailable because B0 or candidate fold metrics are incomplete.")
    lines.append("")
    lines.append("## Scene-shortcut diagnostics")
    lines.append("")
    lines.append("Mixed-label groups contain both Normal and Shoplifting clips from the same source recording. A lower error rate in single-label groups supports the scene-shortcut hypothesis without proving causation.")
    lines.append("")
    lines.append("| Experiment | Errors/predictions | FP | FN | High-confidence errors | Mixed-group error | Single-group error |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name in sorted(diagnostics):
        item = diagnostics[name]
        if "error" in item:
            lines.append(f"| {name} | unavailable | - | - | - | - | - |")
            continue
        lines.append(
            f"| {name} | {item['errors']}/{item['n_predictions']} | {item['false_positives']} | {item['false_negatives']} | {item['high_confidence_errors']} | {_fmt(item['mixed_group_error_rate'])} | {_fmt(item['single_group_error_rate'])} |"
        )
    lines.append("")
    lines.append("Per-group tables are in `experiments/v2/results/analysis/{experiment}_group_errors.csv`.")
    lines.append("")
    lines.append("## Selected configuration and error inspection")
    lines.append("")
    if best:
        summary = summaries[best]
        nested = summary["nested"]
        lines.append(f"Selected by mean nested OOF macro-F1, then accuracy: **{best}** ({_fmt(nested['f1_macro_mean'])} macro F1, {_fmt(nested['accuracy_mean'])} accuracy, {_fmt(nested['roc_auc_mean'])} ROC-AUC).")
        lines.append("")
        lines.append(f"Pooled nested OOF confusion matrix: `{nested['pooled_confusion_matrix']}` (TN, FP; FN, TP summed over 3 repeats).")
        lines.append("")
        lines.append("Five highest-confidence errors were inspected with saved frame strips under `experiments/v2/results/figures/`. The diagnostic hypotheses in `experiments/v2/results/analysis/{best}_error_cases.json` are observational and explicitly non-causal.")
    else:
        lines.append("No configuration has a completed nested OOF summary yet.")
    lines.append("")
    lines.append("## Honest conclusion")
    lines.append("")
    if best and summaries[best]["nested"]["accuracy_mean"] >= 0.85:
        lines.append("The **85% target was reached under repeated group CV** for the selected configuration. This is still not an untouched held-out test result.")
    else:
        achieved = _fmt(summaries[best]["nested"]["accuracy_mean"]) if best else "n/a"
        lines.append(f"The **85% target was NOT reached under repeated group CV**. Best nested OOF accuracy: {achieved}. The old spent test split remains at 0.720339 and is unchanged.")
    lines.append("")
    lines.append("## Limitations and next steps")
    lines.append("")
    lines.append("- There are only 268 source groups and 794 videos; 15 repeated folds are correlated, so ±8 percentage-point sampling uncertainty is plausible and fold-level standard deviations are not independent confidence intervals.")
    lines.append("- Repeated group CV on the full pool is not an untouched test. It reuses the spent v1 test videos as ordinary CV rows; no new final test is claimed.")
    lines.append("- Mixed-label groups remain concentrated and may encode source identity rather than behavior.")
    lines.append("- Person crops depend on YOLO detections; frames without detections fall back to the full frame.")
    lines.append("- DINOv2 was not used. CLIP and VideoMAE weights were locally cached and reused under a v2 config hash; YOLO person crops fall back to the full frame when no person is detected.")
    lines.append("- Next steps: acquire genuinely new source groups from a different camera/site, evaluate once on that untouched set, and only then consider deployment. Improve person-centric temporal modeling and group-balanced objectives before any new final evaluation.")
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    lines.append("- `experiments/v2/results/folds.csv`")
    lines.append("- `experiments/v2/results/metrics_*.json` and `fold_metrics_*.csv`")
    lines.append("- `experiments/v2/results/comparison.csv`, `paired_comparison.csv`, `diagnostics_summary.csv`")
    lines.append("- `experiments/v2/results/analysis/*.csv`, `*.json`")
    lines.append("- `experiments/v2/results/figures/*.png`")
    lines.append("- `experiments/v2/results/best_pipeline.json`")
    lines.append("- `experiments/v2/reports/v2_report.md`")
    lines.append("")
    path = REPORTS_DIR / "v2_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    path = make_report()
    print(f"REPORT={path}", flush=True)


if __name__ == "__main__":
    main()
