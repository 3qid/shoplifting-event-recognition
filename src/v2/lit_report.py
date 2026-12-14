from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.v2 import report as v2report
from src.v2.paths import REPORTS_DIR, RESULTS_DIR

R_EXPERIMENTS = ("R1", "R2", "R3", "R4", "R5", "R6")
REFERENCE_EXPERIMENTS = ("B0", "E5_ensemble")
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
PAPER_CONTEXT = {
    "R1": ("Ansari & Singh 2023", "80.76% on existing data, 89.36% on synthetic data", "InceptionV3 + custom LSTM"),
    "R2": ("Muneer et al. 2023", "81.00% validation / 82.01% training", "InceptionV3 + BiLSTM"),
    "R3": ("Ansari & Singh 2022", "90.26% on 175 synthetic clips", "dual-stream InceptionV3 + LSTM"),
    "R4": ("Muneer et al. 2023", "not stated in retrieved text", "2D-CNN + linear baseline"),
    "R5": ("Muneer et al. 2023", "not stated in retrieved text", "3D-CNN baseline"),
    "R6": ("Kirichenko et al. 2022", "93% accuracy, 0.97 AUC", "MobileNetV3Large + GRU"),
}


def _fmt(value: float) -> str:
    return f"{float(value):.4f}"


def _pair(summary: dict, prefix: str, key: str) -> str:
    return f"{_fmt(summary[prefix][f'{key}_mean'])} ± {_fmt(summary[prefix][f'{key}_std'])}"


def load_summaries(names: tuple[str, ...]) -> dict[str, dict]:
    return {name: summary for name in names if (summary := v2report.load_summary(name)) is not None}


def load_frames(names: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    return {name: frame for name in names if (frame := v2report.fold_frame(name)) is not None}


def build_paired_table(paired: pd.DataFrame) -> pd.DataFrame:
    if paired.empty:
        return paired
    return paired[paired["experiment"].isin(R_EXPERIMENTS)].copy()


def select_best_r(summaries: dict[str, dict]) -> str | None:
    candidates = [name for name in R_EXPERIMENTS if name in summaries and summaries[name].get("n_folds", 0) >= 15]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda name: (summaries[name]["nested"]["accuracy_mean"], summaries[name]["nested"]["f1_macro_mean"]),
    )


def make_lit_report() -> Path:
    all_names = REFERENCE_EXPERIMENTS + R_EXPERIMENTS
    summaries = load_summaries(all_names)
    frames = load_frames(all_names)
    r_summaries = {name: summaries[name] for name in R_EXPERIMENTS if name in summaries}

    comparison = v2report.build_comparison(summaries)
    comparison.to_csv(RESULTS_DIR / "literature_comparison.csv", index=False)
    paired = build_paired_table(v2report.paired_rows(summaries, frames))
    paired.to_csv(RESULTS_DIR / "literature_paired_vs_B0.csv", index=False)

    best = select_best_r(summaries)
    incomplete = [name for name in R_EXPERIMENTS if name in summaries and int(summaries[name].get("n_folds", 0)) < 15]
    missing = [name for name in R_EXPERIMENTS if name not in summaries]

    lines = []
    lines.append("# Literature-baseline report (R-series)")
    lines.append("")
    lines.append("## Scope and honesty")
    lines.append("")
    lines.append("These are re-implementations from paper descriptions, not exact reproductions. We do not have the authors' code, sampled frame indices, preprocessing checkpoints, or split assignments. Paper accuracies below are context only and are never compared as equal-condition numbers.")
    lines.append("")
    lines.append("All R-series results use the frozen v2 pool of 794 videos / 268 source groups, the same `folds.csv`, the same nested threshold rule, GPU training, batch 256, patience 5, and a single inner seed. Repeated group CV is not an untouched final test, and the spent v1 test split was not used for training, tuning, or selection.")
    lines.append("")
    lines.append("## Published pipelines and assumptions")
    lines.append("")
    header = ["Run", "Paper", "Reported result (context only)", "Pipeline style", "Our controlled factor"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for name in R_EXPERIMENTS:
        paper, reported, style = PAPER_CONTEXT[name]
        summary = summaries.get(name)
        spec = summary.get("spec", {}) if summary else {}
        factor = spec.get("head", "unknown")
        if spec.get("motion_feature"):
            factor += " + motion stream"
        lines.append(f"| {name} | {paper} | {reported} | {style} | {factor} |")
    lines.append("")
    lines.append("Frame counts, input resolution, recurrent widths, optimizer details, augmentation, and split designs differ from the papers where the paper did not specify them or where our controlled protocol required equality. Details are in `experiments/v2/reports/literature_reimplementation_notes.md` and each saved feature config.")
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append("Values are mean ± standard deviation over 15 outer fold scores (5 folds x 3 repeats). The nested threshold is fitted only on inner group-disjoint OOF probabilities. Full metric tables are in `experiments/v2/results/literature_comparison.csv` and `experiments/v2/results/metrics_R*.json`.")
    lines.append("")
    header = ["Run", "Folds", "Accuracy", "Macro F1", "ROC-AUC", "Balanced acc", "Group error", "Threshold", "Runtime s"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for name in R_EXPERIMENTS:
        summary = r_summaries.get(name)
        if summary is None:
            lines.append(f"| {name} | unavailable | - | - | - | - | - | - | - |")
            continue
        nested = summary["nested"]
        lines.append(
            f"| {name} | {int(summary.get('n_folds', 0))} | "
            f"{_pair(summary, 'nested', 'accuracy')} | {_pair(summary, 'nested', 'f1_macro')} | "
            f"{_pair(summary, 'nested', 'roc_auc')} | {_pair(summary, 'nested', 'balanced_accuracy')} | "
            f"{_pair(summary, 'nested', 'group_balanced_error')} | "
            f"{_fmt(nested['threshold_mean'])} | {float(summary.get('runtime_seconds', 0.0)):.1f} |"
        )
    lines.append("")
    if missing:
        lines.append(f"Missing summaries: {', '.join(missing)}.")
    if incomplete:
        lines.append(f"Incomplete screen-only summaries: {', '.join(incomplete)}. These are not full 5x3 results.")
    lines.append("")
    lines.append("## Same-protocol reference points")
    lines.append("")
    header = ["Run", "Description", "Nested accuracy", "Nested macro F1", "Nested ROC-AUC"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    reference_labels = {
        "B0": "v2 baseline ResNet50-32f + GRU/attention",
        "E5_ensemble": "v2 ensemble of B0, E1a, E1b, E1c",
    }
    for name in list(REFERENCE_EXPERIMENTS) + [best] if best else list(REFERENCE_EXPERIMENTS):
        summary = summaries.get(name)
        if summary is None:
            lines.append(f"| {name} | {reference_labels.get(name, 'best R-series')} | - | - | - |")
            continue
        lines.append(
            f"| {name} | {reference_labels.get(name, 'best R-series by nested accuracy')} | "
            f"{_pair(summary, 'nested', 'accuracy')} | {_pair(summary, 'nested', 'f1_macro')} | "
            f"{_pair(summary, 'nested', 'roc_auc')} |"
        )
    lines.append("")
    lines.append("## Paired comparison against B0")
    lines.append("")
    if paired.empty:
        lines.append("Paired comparison unavailable because B0 or R-series fold metrics are incomplete.")
    else:
        lines.append("Differences are R-series minus B0 on identical folds. The 15 folds are correlated because repeats reuse videos and groups; p-values are descriptive only.")
        lines.append("")
        header = ["Run", "Metric", "Mean diff", "Std diff", "Paired t p", "Wilcoxon p"]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(["---"] * len(header)) + "|")
        for row in paired.itertuples(index=False):
            lines.append(
                f"| {row.experiment} | {row.metric} | {row.mean_difference:+.4f} | {row.std_difference:.4f} | "
                f"{row.paired_t_p} | {row.wilcoxon_p} |"
            )
    lines.append("")
    lines.append("## Conclusion")
    lines.append("")
    if best is None:
        lines.append("No completed 15-fold R-series result is available.")
    else:
        best_summary = summaries[best]
        best_acc = best_summary["nested"]["accuracy_mean"]
        lines.append(f"Best R-series run by nested OOF accuracy is **{best}**: {_fmt(best_acc)} accuracy, {_fmt(best_summary['nested']['f1_macro_mean'])} macro F1, and {_fmt(best_summary['nested']['roc_auc_mean'])} ROC-AUC.")
        e5 = summaries.get("E5_ensemble")
        if e5 is not None:
            delta = best_acc - e5["nested"]["accuracy_mean"]
            lines.append(f"Relative to E5 ensemble nested accuracy of {_fmt(e5['nested']['accuracy_mean'])}, the delta is {delta:+.4f}.")
        if best_acc >= 0.85:
            lines.append("The 85% target was reached under repeated group CV, but this remains not an untouched held-out test result.")
        else:
            lines.append("The 85% target was NOT reached under repeated group CV. No paper's reported score was assumed to transfer to this dataset or split.")
    lines.append("")
    lines.append("Feature extraction failures were logged with exact errors. The invalid initial MobileNet feature file was replaced before final R6 training; final metrics use the corrected cached features only.")
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    lines.append("- `experiments/v2/reports/literature_reimplementation_notes.md`")
    lines.append("- `experiments/v2/results/specs/literature_specs.json`")
    lines.append("- `experiments/v2/results/literature_comparison.csv`")
    lines.append("- `experiments/v2/results/literature_paired_vs_B0.csv`")
    lines.append("- `experiments/v2/results/metrics_R*.json` and `fold_metrics_R*.csv`")
    lines.append("- `experiments/v2/results/logs/R_features.log`, `R_feature_failures.jsonl`, and per-run logs")
    lines.append("")

    path = REPORTS_DIR / "literature_baselines_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    path = make_lit_report()
    print(f"REPORT={path}", flush=True)


if __name__ == "__main__":
    main()
