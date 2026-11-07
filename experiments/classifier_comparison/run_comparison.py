from pathlib import Path
import json
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RANDOM_SEED
from src.train import (
    load_authoritative_data,
    build_candidates,
    fit_and_evaluate,
    select_best,
)

OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    data = load_authoritative_data()
    candidates = build_candidates(RANDOM_SEED)
    results = []

    for candidate in candidates:
        result, _, _, _ = fit_and_evaluate(candidate, data)
        results.append(result)
        metrics = result["metrics"]
        print(
            f'{result["name"]}: '
            f'macro F1={metrics["f1_macro"]:.4f}, '
            f'balanced accuracy={metrics["balanced_accuracy"]:.4f}'
        )

    best, selection = select_best(results)
    rows = []
    for result in results:
        metrics = result["metrics"]
        rows.append({
            "name": result["name"],
            "family": result["family"],
            "C": result["params"].get("C"),
            "class_weight": result["params"].get("class_weight"),
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
            "f1_macro": metrics["f1_macro"],
            "f1_weighted": metrics["f1_weighted"],
            "false_positive": metrics["false_positive"],
            "false_negative": metrics["false_negative"],
            "false_positive_rate": metrics["false_positive_rate"],
            "false_negative_rate": metrics["false_negative_rate"],
            "fit_seconds": result["fit_seconds"],
            "selected": result["name"] == best["name"],
        })

    table = pd.DataFrame(rows).sort_values(
        ["f1_macro", "balanced_accuracy"],
        ascending=False,
    )
    table.to_csv(OUTPUT_DIR / "validation_comparison.csv", index=False)

    summary = {
        "purpose": "Isolated classifier comparison using training and validation data only",
        "test_used_for_selection": False,
        "baseline_preserved": True,
        "selected_candidate": best["name"],
        "results": results,
    }
    (OUTPUT_DIR / "validation_comparison.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nComparison saved to:", OUTPUT_DIR)
    print("\nBest validation candidate:", best["name"])
    print("Macro F1:", round(best["metrics"]["f1_macro"], 4))
    print("Balanced accuracy:", round(best["metrics"]["balanced_accuracy"], 4))
    print("The baseline model was not replaced.")


if __name__ == "__main__":
    main()
