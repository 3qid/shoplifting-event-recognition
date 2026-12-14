from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.v2 import data as v2data
from src.v2 import folds as v2folds
from src.v2 import metrics as v2metrics
from src.v2 import model as v2model
from src.v2 import threshold as v2threshold
from src.v2.experiments import get_spec, save_spec
from src.v2.paths import (
    BATCH_SIZE,
    BASELINE_FEATURES,
    EPOCHS,
    FOLDS_CSV,
    INNER_EPOCHS,
    MODELS_DIR,
    N_REPEATS,
    N_SPLITS,
    PATIENCE,
    RESULTS_DIR,
    SEED,
)


def ensure_folds(pool: dict) -> None:
    if FOLDS_CSV.exists():
        frame = v2folds.load_folds(FOLDS_CSV)
        v2folds.verify_folds(frame, pool["groups"])
        return
    frame = v2folds.repeated_group_folds(pool["y"], pool["groups"], pool["paths"])
    v2folds.save_folds(frame)


def fold_paths(exp: str, repeat: int, fold: int) -> tuple[Path, Path]:
    directory = MODELS_DIR / exp
    return directory / f"fold_{repeat}_{fold}.npz", directory / f"fold_{repeat}_{fold}.pt"


def run_experiment(exp: str, device: torch.device, max_folds: int = 0, overwrite: bool = False) -> Path:
    started = time.perf_counter()
    spec = get_spec(exp)
    feature_name = spec["feature"]
    if not feature_name.endswith(".npz"):
        feature_name += ".npz"
    feature_path = v2data.FEATURES_DIR / feature_name
    if not feature_path.exists():
        feature_path = Path(BASELINE_FEATURES).parent / feature_name
    pool = v2data.load_npz(feature_path)
    ensure_folds(pool)
    fold_frame = v2folds.load_folds(FOLDS_CSV)
    X, mask = v2data.transform_features(pool["X"], spec.get("transform", "raw"))
    lengths = mask.sum(axis=1).astype(np.int64)
    groups = pool["groups"]
    y = pool["y"]
    if spec.get("weighting") == "groupdro" and int(np.sum(lengths)) == 0:
        raise ValueError("no valid frames")
    MODELS_DIR.joinpath(exp).mkdir(parents=True, exist_ok=True)
    metrics_csv = RESULTS_DIR / f"fold_metrics_{exp}.csv"
    completed = []
    if metrics_csv.exists() and not overwrite:
        import pandas as pd
        existing = pd.read_csv(metrics_csv)
        if len(existing):
            completed = list(zip(existing["repeat"].astype(int), existing["fold"].astype(int)))

    import pandas as pd
    tasks = []
    for repeat in range(N_REPEATS):
        for fold in range(N_SPLITS):
            if (repeat, fold) in completed:
                continue
            tasks.append((repeat, fold))
    if max_folds > 0:
        tasks = tasks[:max_folds]
    print(f"{exp}: {len(tasks)} fold tasks, feature={feature_path.name}, X={X.shape}", flush=True)

    selected_thresholds = []
    recorded_keys = [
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
    for repeat, fold in tasks:
        fold_started = time.perf_counter()
        train_idx, eval_idx = v2folds.fold_indices(fold_frame, repeat, fold)
        seed = SEED + repeat * 1000 + fold
        inner_splits = v2folds.inner_group_folds(train_idx, y, groups, seed)
        inner_probs = np.zeros((len(train_idx), 2), dtype=np.float32)
        inner_logits = np.zeros((len(train_idx), 2), dtype=np.float32)
        best_epochs = []
        for inner_train, inner_val in inner_splits:
            result = v2model.train_model(
                X, y, lengths, inner_train, inner_val, seed + len(best_epochs) * 7, device,
                groups=groups, weighting=spec.get("weighting", "balanced"),
                epochs=INNER_EPOCHS, patience=PATIENCE,
            )
            probabilities, logits = v2model.predict_model(result["model"], X, lengths, inner_val, device)
            positions = np.asarray([int(np.where(train_idx == index)[0][0]) for index in inner_val])
            inner_probs[positions] = probabilities
            inner_logits[positions] = logits
            best_epochs.append(int(result["best_epoch"]))
            del result
            torch.cuda.empty_cache() if device.type == "cuda" else None
        threshold = v2threshold.choose_threshold(y[train_idx], inner_probs)
        temperature = v2threshold.fit_temperature(inner_logits, y[train_idx])
        epochs = int(np.clip(round(float(np.median(best_epochs))), 3, EPOCHS))
        final = v2model.train_model(
            X, y, lengths, train_idx, None, seed + 91, device,
            groups=groups, weighting=spec.get("weighting", "balanced"),
            epochs=epochs, patience=PATIENCE,
        )
        eval_probs, eval_logits = v2model.predict_model(final["model"], X, lengths, eval_idx, device)
        selected_thresholds.append(threshold)
        metrics_half = v2metrics.metrics_from_probabilities(y[eval_idx], eval_probs, groups[eval_idx], 0.5)
        metrics_nested = v2metrics.metrics_from_probabilities(y[eval_idx], eval_probs, groups[eval_idx], threshold)
        row = {"experiment": exp, "repeat": repeat, "fold": fold, "threshold": threshold, "temperature": temperature, "epochs": epochs, "seconds": time.perf_counter() - fold_started}
        for key in recorded_keys:
            row[f"half_{key}"] = metrics_half[key]
            row[f"nested_{key}"] = metrics_nested[key]
        row.update({
            "half_confusion_matrix": json.dumps(metrics_half["confusion_matrix"]),
            "nested_confusion_matrix": json.dumps(metrics_nested["confusion_matrix"]),
            "half_true_negative": metrics_half["true_negative"],
            "half_false_positive": metrics_half["false_positive"],
            "half_false_negative": metrics_half["false_negative"],
            "half_true_positive": metrics_half["true_positive"],
            "nested_true_negative": metrics_nested["true_negative"],
            "nested_false_positive": metrics_nested["false_positive"],
            "nested_false_negative": metrics_nested["false_negative"],
            "nested_true_positive": metrics_nested["true_positive"],
        })
        pd.DataFrame([row]).to_csv(metrics_csv, mode="a", header=not metrics_csv.exists(), index=False, lineterminator="\n")
        npz_path, checkpoint_path = fold_paths(exp, repeat, fold)
        np.savez_compressed(
            npz_path,
            eval_probabilities=eval_probs,
            eval_logits=eval_logits,
            eval_y=y[eval_idx],
            eval_groups=groups[eval_idx],
            eval_paths=pool["paths"][eval_idx],
            eval_indices=eval_idx,
            inner_oof_probabilities=inner_probs,
            inner_oof_logits=inner_logits,
            inner_y=y[train_idx],
            inner_indices=train_idx,
            threshold=np.asarray(threshold),
            temperature=np.asarray(temperature),
        )
        torch.save(
            {
                "state_dict": final["state_dict"],
                "input_dim": final["input_dim"],
                "scaler_mean": final["scaler_mean"],
                "scaler_scale": final["scaler_scale"],
                "transform": spec.get("transform", "raw"),
                "config": spec,
                "fold": fold,
                "repeat": repeat,
                "best_epoch": epochs,
            },
            checkpoint_path,
        )
        print(
            f"  {exp} r{repeat} f{fold} nested_acc={metrics_nested['accuracy']:.4f} "
            f"f1={metrics_nested['f1_macro']:.4f} auc={metrics_nested['roc_auc']:.4f} "
            f"thr={threshold:.3f} seconds={row['seconds']:.1f}",
            flush=True,
        )

    frame = pd.read_csv(metrics_csv) if metrics_csv.exists() else pd.DataFrame()
    if len(frame) == N_REPEATS * N_SPLITS:
        summary = {"experiment": exp, "spec": spec, "n_folds": len(frame), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        for prefix in ("half", "nested"):
            fold_rows = [{key: float(frame[f"{prefix}_{key}"].iloc[index]) for key in recorded_keys} for index in range(len(frame))]
            summary[prefix] = v2metrics.summarize(fold_rows, recorded_keys)
            confusion = np.zeros((2, 2), dtype=np.int64)
            for value in frame[f"{prefix}_confusion_matrix"]:
                confusion += np.asarray(json.loads(str(value)), dtype=np.int64)
            summary[prefix]["pooled_confusion_matrix"] = confusion.tolist()
            for key in ("true_negative", "false_positive", "false_negative", "true_positive"):
                summary[prefix][f"pooled_{key}"] = int(frame[f"{prefix}_{key}"].sum())
            summary[prefix]["threshold_mean"] = float(frame["threshold"].mean())
        summary["runtime_seconds"] = float(frame["seconds"].sum())
        summary["thresholds"] = [float(value) for value in frame["threshold"]]
        if exp == "B0":
            save_spec(exp, spec)
        path = RESULTS_DIR / f"metrics_{exp}.json"
        path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return path
    return metrics_csv


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    path = run_experiment(args.exp, device, args.max_folds, args.overwrite)
    print(f"RESULT={path}", flush=True)


if __name__ == "__main__":
    main()
