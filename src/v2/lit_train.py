from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.v2 import data as v2data
from src.v2 import folds as v2folds
from src.v2 import metrics as v2metrics
from src.v2 import model as v2model
from src.v2 import threshold as v2threshold
from src.v2.lit_models import MeanLinearClassifier, RSequenceClassifier
from src.v2.paths import (
    BASELINE_FEATURES,
    EPOCHS,
    FEATURES_DIR,
    FOLDS_CSV,
    LR,
    MODELS_DIR,
    N_REPEATS,
    N_SPLITS,
    RESULTS_DIR,
    SEED,
    WEIGHT_DECAY,
)

LIT_SPECS_PATH = RESULTS_DIR / "specs" / "literature_specs.json"
R_BATCH_SIZE = 256
R_PATIENCE = 5
R_HIDDEN_DIM = 128
RECORDED_KEYS = [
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


def default_literature_specs() -> dict[str, dict]:
    return {
        "R1": {
            "feature": BASELINE_FEATURES.name,
            "head": "lstm",
            "pooling": "attention",
            "source": "Ansari & Singh 2023 single-stream style",
        },
        "R2": {
            "feature": "inceptionv3_32f_PENDING.npz",
            "head": "bilstm",
            "pooling": "attention",
            "source": "Muneer et al. 2023 InceptionV3 + BiLSTM style",
        },
        "R3": {
            "feature": BASELINE_FEATURES.name,
            "motion_feature": "motion_resnet50_farneback_PENDING.npz",
            "head": "lstm",
            "pooling": "attention",
            "source": "Ansari & Singh 2022 dual-stream style",
        },
        "R4": {
            "feature": BASELINE_FEATURES.name,
            "head": "mean_linear",
            "pooling": "mean",
            "source": "Muneer et al. 2023 2D-CNN + linear baseline style",
        },
        "R5": {
            "feature": "r2plus1d_16f_PENDING.npz",
            "head": "mean_mlp",
            "pooling": "mean",
            "source": "Muneer et al. 2023 3D-CNN baseline style",
        },
        "R6": {
            "feature": "mobilenetv3_32f_PENDING.npz",
            "head": "gru",
            "pooling": "attention",
            "source": "Kirichenko et al. 2022 CNN + GRU style",
        },
    }


def ensure_literature_specs() -> dict[str, dict]:
    LIT_SPECS_PATH.parent.mkdir(parents=True, exist_ok=True)
    specs = default_literature_specs()
    if LIT_SPECS_PATH.exists():
        specs.update(json.loads(LIT_SPECS_PATH.read_text(encoding="utf-8")))
    else:
        LIT_SPECS_PATH.write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")
    return specs


def get_literature_spec(exp: str) -> dict:
    specs = ensure_literature_specs()
    if exp not in specs:
        raise KeyError(f"Unknown literature experiment {exp}; known: {sorted(specs)}")
    return specs[exp]


def save_literature_spec(exp: str, spec: dict) -> None:
    specs = ensure_literature_specs()
    specs[exp] = spec
    LIT_SPECS_PATH.write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")


def _feature_path(filename: str) -> Path:
    path = FEATURES_DIR / filename
    if path.exists():
        return path
    fallback = BASELINE_FEATURES.parent / filename
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"feature file not found: {filename}")


def _load_features(exp: str) -> dict:
    spec = get_literature_spec(exp)
    pool = v2data.load_pool(_feature_path(spec["feature"]))
    if spec.get("motion_feature"):
        motion_path = _feature_path(spec["motion_feature"])
        motion = v2data.load_npz(motion_path)
        if not np.array_equal(motion["paths"], pool["paths"]):
            raise ValueError("motion and appearance feature row order differs")
        if not np.array_equal(motion["y"], pool["y"]):
            raise ValueError("motion and appearance labels differ")
        if motion["X"].shape[:2] != pool["X"].shape[:2]:
            raise ValueError("motion and appearance frame counts differ")
        pool["X"] = np.concatenate([pool["X"], motion["X"]], axis=2).astype(np.float32)
        pool["name"] = f"{pool['name']}+{motion_path.stem}"
    return pool


def _make_model(input_dim: int, head: str, device: torch.device) -> nn.Module:
    if head == "mean_linear":
        model = MeanLinearClassifier(input_dim, mlp=False)
    elif head == "mean_mlp":
        model = MeanLinearClassifier(input_dim, mlp=True)
    else:
        model = RSequenceClassifier(input_dim, head, hidden_dim=R_HIDDEN_DIM)
    return model.to(device)


def _augment(
    x: torch.Tensor,
    mask: torch.Tensor,
    targets: torch.Tensor | None,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    x = x + torch.randn(x.shape, device=x.device, generator=generator) * 0.02
    drop = (torch.rand(x.shape[:2], device=x.device, generator=generator) < 0.1) & mask
    x = x.masked_fill(drop.unsqueeze(-1), 0.0)
    shift = torch.rand(x.shape[0], device=x.device, generator=generator) < 0.5
    rolled = torch.roll(x, shifts=1, dims=1)
    x = torch.where(shift.view(-1, 1, 1), rolled, x)
    if targets is not None and len(x) > 1:
        lam = float(0.5 + 0.5 * torch.rand((), device=x.device, generator=generator).item())
        permutation = torch.randperm(len(x), device=x.device, generator=generator)
        x = lam * x + (1.0 - lam) * x[permutation]
        targets = lam * targets + (1.0 - lam) * targets[permutation]
    return x, mask, targets


def _one_hot(y: torch.Tensor, device: torch.device) -> torch.Tensor:
    return torch.nn.functional.one_hot(y.long(), num_classes=2).to(dtype=torch.float32, device=device)


def _train_model(
    X: torch.Tensor,
    mask: torch.Tensor,
    Y: torch.Tensor,
    train_idx: np.ndarray,
    val_idx: np.ndarray | None,
    head: str,
    device: torch.device,
    epochs: int,
    seed: int,
) -> dict:
    torch.manual_seed(int(seed))
    generator = torch.Generator(device=device).manual_seed(int(seed))
    model = _make_model(int(X.shape[2]), head, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(int(epochs), 1))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    train_tensor = torch.as_tensor(np.asarray(train_idx).copy(), dtype=torch.long, device=device)
    best_state = None
    best_key = (-1.0, -1.0)
    best_epoch = 1
    bad_epochs = 0
    history = []
    for epoch in range(1, int(epochs) + 1):
        model.train()
        order = train_tensor[torch.randperm(len(train_tensor), generator=generator, device=device)]
        total_loss = 0.0
        batches = 0
        for start in range(0, len(order), R_BATCH_SIZE):
            indices = order[start : start + R_BATCH_SIZE]
            xb, mb, targets = _augment(X[indices], mask[indices], _one_hot(Y[indices], device), generator)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb, mb)
            loss = criterion(logits, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
            batches += 1
        scheduler.step()
        record = {"epoch": epoch, "train_loss": round(total_loss / max(batches, 1), 6)}
        if val_idx is not None:
            probabilities, _ = _predict(model, X, mask, val_idx, device)
            predicted = (probabilities[:, 1] >= 0.5).astype(np.int64)
            val_tensor = torch.as_tensor(np.asarray(val_idx).copy(), dtype=torch.long, device=device)
            val_y = Y[val_tensor].cpu().numpy()
            accuracy = float(np.mean(predicted == val_y))
            from sklearn.metrics import f1_score
            f1 = float(f1_score(val_y, predicted, average="macro", zero_division=0))
            key = (round(accuracy, 10), round(f1, 10))
            record.update({"val_accuracy": round(accuracy, 6), "val_f1_macro": round(f1, 6)})
            if key > best_key:
                best_key = key
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                best_epoch = epoch
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= R_PATIENCE:
                    history.append(record)
                    break
        else:
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            best_epoch = epoch
        history.append(record)
    model.load_state_dict(best_state)
    return {"model": model, "state_dict": best_state, "best_epoch": best_epoch, "history": history}


def _predict(model: nn.Module, X: torch.Tensor, mask: torch.Tensor, indices: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    index_tensor = torch.as_tensor(np.asarray(indices).copy(), dtype=torch.long, device=device)
    probabilities = []
    logits_out = []
    with torch.inference_mode():
        for start in range(0, len(index_tensor), R_BATCH_SIZE):
            batch_index = index_tensor[start : start + R_BATCH_SIZE]
            logits = model(X[batch_index], mask[batch_index])
            probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            logits_out.append(logits.float().cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(logits_out)


def _write_summary(exp: str, spec: dict, frame: pd.DataFrame, expected_folds: int) -> Path | None:
    if len(frame) != expected_folds:
        return None
    summary = {
        "experiment": exp,
        "spec": spec,
        "n_folds": len(frame),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    for prefix in ("half", "nested"):
        fold_rows = [
            {key: float(frame[f"{prefix}_{key}"].iloc[index]) for key in RECORDED_KEYS}
            for index in range(len(frame))
        ]
        summary[prefix] = v2metrics.summarize(fold_rows, RECORDED_KEYS)
        confusion = np.zeros((2, 2), dtype=np.int64)
        for value in frame[f"{prefix}_confusion_matrix"]:
            confusion += np.asarray(json.loads(str(value)), dtype=np.int64)
        summary[prefix]["pooled_confusion_matrix"] = confusion.tolist()
        for key in ("true_negative", "false_positive", "false_negative", "true_positive"):
            summary[prefix][f"pooled_{key}"] = int(frame[f"{prefix}_{key}"].sum())
        summary[prefix]["threshold_mean"] = float(frame["threshold"].mean())
    summary["runtime_seconds"] = float(frame["seconds"].sum())
    summary["thresholds"] = [float(value) for value in frame["threshold"]]
    path = RESULTS_DIR / f"metrics_{exp}.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return path


def run_r_experiment(exp: str, device: torch.device, screen: bool = False) -> Path:
    print(f"DEVICE={device} cuda_available={torch.cuda.is_available()}", flush=True)
    spec = get_literature_spec(exp)
    pool = _load_features(exp)
    full_folds = v2folds.load_folds(FOLDS_CSV)
    v2folds.verify_folds(full_folds, pool["groups"])
    n_repeats = 1 if screen else N_REPEATS
    fold_frame = full_folds[full_folds["repeat"] < n_repeats].copy()
    expected_folds = n_repeats * N_SPLITS
    summary_path = RESULTS_DIR / f"metrics_{exp}.json"
    if summary_path.exists():
        existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if int(existing_summary.get("n_folds", 0)) >= expected_folds and not screen:
            print(f"SKIP {exp}: completed summary exists", flush=True)
            return summary_path
    X_raw, y, groups, paths = pool["X"], pool["y"], pool["groups"], pool["paths"]
    lengths = np.full(len(y), X_raw.shape[1], dtype=np.int64)
    directory = MODELS_DIR / exp
    directory.mkdir(parents=True, exist_ok=True)
    metrics_csv = RESULTS_DIR / f"fold_metrics_{exp}.csv"
    completed = []
    if metrics_csv.exists():
        existing = pd.read_csv(metrics_csv)
        if len(existing):
            completed = list(zip(existing["repeat"].astype(int), existing["fold"].astype(int)))
    tasks = [
        (repeat, fold)
        for repeat in range(n_repeats)
        for fold in range(N_SPLITS)
        if (repeat, fold) not in completed
    ]
    print(
        f"R_START {exp} screen={screen} tasks={len(tasks)} feature={pool['name']} "
        f"X={X_raw.shape} head={spec['head']} batch={R_BATCH_SIZE} patience={R_PATIENCE}",
        flush=True,
    )
    for repeat, fold in tasks:
        started = time.perf_counter()
        train_idx, eval_idx = v2folds.fold_indices(fold_frame, repeat, fold)
        inner_splits = v2folds.inner_group_folds(train_idx, y, groups, SEED)
        inner_probabilities = np.zeros((len(train_idx), 2), dtype=np.float32)
        inner_logits = np.zeros((len(train_idx), 2), dtype=np.float32)
        best_epochs = []
        for inner_train, inner_val in inner_splits:
            mean, scale = v2model.fit_scaler(X_raw, lengths, inner_train)
            X_scaled = v2model.scale_sequences(X_raw, lengths, mean, scale)
            tensor = torch.from_numpy(X_scaled).to(device)
            tensor_mask = torch.zeros((len(y), X_scaled.shape[1]), dtype=torch.bool, device=device)
            positions = torch.arange(X_scaled.shape[1], device=device).unsqueeze(0)
            tensor_mask = positions < torch.as_tensor(lengths, device=device).unsqueeze(1)
            Y = torch.from_numpy(y).to(device)
            result = _train_model(tensor, tensor_mask, Y, inner_train, inner_val, spec["head"], device, EPOCHS, SEED)
            probabilities, logits = _predict(result["model"], tensor, tensor_mask, inner_val, device)
            positions_in_train = np.asarray([int(np.where(train_idx == index)[0][0]) for index in inner_val])
            inner_probabilities[positions_in_train] = probabilities
            inner_logits[positions_in_train] = logits
            best_epochs.append(int(result["best_epoch"]))
            del result, tensor
            if device.type == "cuda":
                torch.cuda.empty_cache()
        threshold = v2threshold.choose_threshold(y[train_idx], inner_probabilities)
        temperature = v2threshold.fit_temperature(inner_logits, y[train_idx])
        epochs = int(np.clip(round(float(np.median(best_epochs))), 3, EPOCHS))
        mean, scale = v2model.fit_scaler(X_raw, lengths, train_idx)
        X_scaled = v2model.scale_sequences(X_raw, lengths, mean, scale)
        tensor = torch.from_numpy(X_scaled).to(device)
        positions = torch.arange(X_scaled.shape[1], device=device).unsqueeze(0)
        tensor_mask = positions < torch.as_tensor(lengths, device=device).unsqueeze(1)
        Y = torch.from_numpy(y).to(device)
        final = _train_model(tensor, tensor_mask, Y, train_idx, None, spec["head"], device, epochs, SEED)
        eval_probabilities, eval_logits = _predict(final["model"], tensor, tensor_mask, eval_idx, device)
        metrics_half = v2metrics.metrics_from_probabilities(y[eval_idx], eval_probabilities, groups[eval_idx], 0.5)
        metrics_nested = v2metrics.metrics_from_probabilities(y[eval_idx], eval_probabilities, groups[eval_idx], threshold)
        row = {
            "experiment": exp,
            "repeat": repeat,
            "fold": fold,
            "threshold": threshold,
            "temperature": temperature,
            "epochs": epochs,
            "seconds": time.perf_counter() - started,
        }
        for key in RECORDED_KEYS:
            row[f"half_{key}"] = metrics_half[key]
            row[f"nested_{key}"] = metrics_nested[key]
        row["half_confusion_matrix"] = json.dumps(metrics_half["confusion_matrix"])
        row["nested_confusion_matrix"] = json.dumps(metrics_nested["confusion_matrix"])
        for key in ("true_negative", "false_positive", "false_negative", "true_positive"):
            row[f"half_{key}"] = metrics_half[key]
            row[f"nested_{key}"] = metrics_nested[key]
        pd.DataFrame([row]).to_csv(metrics_csv, mode="a", header=not metrics_csv.exists(), index=False, lineterminator="\n")
        np.savez_compressed(
            directory / f"fold_{repeat}_{fold}.npz",
            eval_probabilities=eval_probabilities,
            eval_logits=eval_logits,
            eval_y=y[eval_idx],
            eval_groups=groups[eval_idx],
            eval_paths=paths[eval_idx],
            eval_indices=eval_idx,
            inner_oof_probabilities=inner_probabilities,
            inner_oof_logits=inner_logits,
            inner_y=y[train_idx],
            inner_indices=train_idx,
            threshold=np.asarray(threshold),
            temperature=np.asarray(temperature),
        )
        torch.save(
            {
                "state_dict": final["state_dict"],
                "input_dim": int(X_scaled.shape[2]),
                "head": spec["head"],
                "scaler_mean": mean,
                "scaler_scale": scale,
                "spec": spec,
                "fold": fold,
                "repeat": repeat,
            },
            directory / f"fold_{repeat}_{fold}.pt",
        )
        print(
            f"  {exp} r{repeat} f{fold} nested_acc={metrics_nested['accuracy']:.4f} "
            f"f1={metrics_nested['f1_macro']:.4f} auc={metrics_nested['roc_auc']:.4f} "
            f"thr={threshold:.3f} seconds={row['seconds']:.1f}",
            flush=True,
        )
        del tensor, final
        if device.type == "cuda":
            torch.cuda.empty_cache()
    frame = pd.read_csv(metrics_csv) if metrics_csv.exists() else pd.DataFrame()
    summary_path = _write_summary(exp, spec, frame, expected_folds)
    if summary_path is not None:
        print(f"RESULT={summary_path}", flush=True)
    else:
        print(f"SCREEN_PARTIAL={metrics_csv} rows={len(frame)}", flush=True)
    return summary_path or metrics_csv


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--screen", action="store_true", help="5 folds x 1 repeat only")
    args = parser.parse_args(argv)
    device = torch.device(f"cuda:{torch.cuda.current_device()}" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    run_r_experiment(args.exp, device, args.screen)


if __name__ == "__main__":
    main()
