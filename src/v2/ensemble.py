from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from src.v2 import metrics as v2metrics
from src.v2 import threshold as v2threshold
from src.v2.experiments import save_spec
from src.v2.paths import MODELS_DIR, N_REPEATS, N_SPLITS, RESULTS_DIR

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


def _load_fold(exp: str, repeat: int, fold: int) -> dict:
    path = MODELS_DIR / exp / f"fold_{repeat}_{fold}.npz"
    if not path.exists():
        raise FileNotFoundError(f"missing ensemble member prediction: {path}")
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def run_ensemble(name: str, members: list[str]) -> tuple[pd.DataFrame, dict]:
    if len(members) < 2:
        raise ValueError("an ensemble needs at least two members")
    spec = {
        "feature": "ensemble",
        "transform": "ensemble",
        "weighting": "n/a",
        "members": members,
        "notes": "Probability average over completed members; fold threshold is the mean of member inner-OOF thresholds",
    }
    save_spec(name, spec)
    directory = MODELS_DIR / name
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for repeat in range(N_REPEATS):
        for fold in range(N_SPLITS):
            first = _load_fold(members[0], repeat, fold)
            eval_indices = np.asarray(first["eval_indices"], dtype=np.int64)
            eval_y = np.asarray(first["eval_y"], dtype=np.int64)
            eval_groups = np.asarray([str(value) for value in first["eval_groups"]], dtype=object)
            eval_paths = np.asarray([str(value) for value in first["eval_paths"]], dtype=object)
            probabilities = [np.asarray(first["eval_probabilities"], dtype=np.float32)]
            thresholds = [float(np.asarray(first["threshold"]).item())]
            temperatures = [float(np.asarray(first["temperature"]).item())]
            for member in members[1:]:
                data = _load_fold(member, repeat, fold)
                if not np.array_equal(np.asarray(data["eval_indices"], dtype=np.int64), eval_indices):
                    raise ValueError(f"fold mismatch for {member} r{repeat} f{fold}")
                if not np.array_equal(np.asarray(data["eval_y"], dtype=np.int64), eval_y):
                    raise ValueError(f"label mismatch for {member} r{repeat} f{fold}")
                probabilities.append(np.asarray(data["eval_probabilities"], dtype=np.float32))
                thresholds.append(float(np.asarray(data["threshold"]).item()))
                temperatures.append(float(np.asarray(data["temperature"]).item()))
            combined = v2threshold.ensemble_probabilities(probabilities)
            threshold = float(np.mean(thresholds))
            temperature = float(np.mean(temperatures))
            metrics_half = v2metrics.metrics_from_probabilities(eval_y, combined, eval_groups, 0.5)
            metrics_nested = v2metrics.metrics_from_probabilities(eval_y, combined, eval_groups, threshold)
            row = {
                "experiment": name,
                "repeat": repeat,
                "fold": fold,
                "threshold": threshold,
                "temperature": temperature,
                "epochs": 0,
                "seconds": 0.0,
            }
            for key in PRIMARY_KEYS:
                row[f"half_{key}"] = metrics_half[key]
                row[f"nested_{key}"] = metrics_nested[key]
            for prefix, item in (("half", metrics_half), ("nested", metrics_nested)):
                row[f"{prefix}_confusion_matrix"] = json.dumps(item["confusion_matrix"])
                for key in ("true_negative", "false_positive", "false_negative", "true_positive"):
                    row[f"{prefix}_{key}"] = item[key]
            rows.append(row)
            np.savez_compressed(
                directory / f"fold_{repeat}_{fold}.npz",
                eval_probabilities=combined,
                eval_logits=v2threshold.logits_from_probabilities(combined),
                eval_y=eval_y,
                eval_groups=eval_groups,
                eval_paths=eval_paths,
                eval_indices=eval_indices,
                threshold=np.asarray(threshold),
                temperature=np.asarray(temperature),
                members=np.asarray(members),
            )
    frame = pd.DataFrame(rows)
    fold_csv = RESULTS_DIR / f"fold_metrics_{name}.csv"
    frame.to_csv(fold_csv, index=False, lineterminator="\n")
    summary = {
        "experiment": name,
        "spec": spec,
        "n_folds": len(frame),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": 0.0,
    }
    for prefix in ("half", "nested"):
        fold_rows = [
            {key: float(frame[f"{prefix}_{key}"].iloc[index]) for key in PRIMARY_KEYS}
            for index in range(len(frame))
        ]
        summary[prefix] = v2metrics.summarize(fold_rows, PRIMARY_KEYS)
        confusion = np.zeros((2, 2), dtype=np.int64)
        for value in frame[f"{prefix}_confusion_matrix"]:
            confusion += np.asarray(json.loads(str(value)), dtype=np.int64)
        summary[prefix]["pooled_confusion_matrix"] = confusion.tolist()
        for key in ("true_negative", "false_positive", "false_negative", "true_positive"):
            summary[prefix][f"pooled_{key}"] = int(frame[f"{prefix}_{key}"].sum())
        summary[prefix]["threshold_mean"] = float(frame["threshold"].mean())
    summary["thresholds"] = [float(value) for value in frame["threshold"]]
    summary_path = RESULTS_DIR / f"metrics_{name}.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return frame, summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="E5_ensemble")
    parser.add_argument("--members", required=True, help="comma-separated experiment names")
    args = parser.parse_args(argv)
    members = [value.strip() for value in args.members.split(",") if value.strip()]
    _, summary = run_ensemble(args.exp, members)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"DEVICE={device}", flush=True)
    print(f"RESULT={RESULTS_DIR / f'metrics_{args.exp}.json'}", flush=True)
    print(f"NESTED_ACC={summary['nested']['accuracy_mean']:.4f}", flush=True)


if __name__ == "__main__":
    main()
