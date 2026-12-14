"""Phase 9: train group-aware temporal classifiers on per-frame features.

Protocol:
- Only the training split is used for cross-validation and model selection.
- Folds are grouped by ``source_group`` so clips from one recording cannot leak
  across a fold boundary.
- Each fold uses an inner group split for early stopping, then refits on the full
  outer training fold. The outer validation fold is used only for OOF scoring.
- The locked validation split is evaluated once after the architecture and
  hyperparameters have been selected from OOF results.
- The test split is never loaded into a model, metric, or selection rule.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    StratifiedGroupKFold,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import preprocess as pp  # noqa: E402
from src.config import (  # noqa: E402
    CLASS_NAMES,
    RANDOM_SEED,
    SPLIT_NAMES,
    TEMPORAL_FEATURES_NPZ,
    TEMPORAL_FRAME_DIM,
    TEMPORAL_GROUP_FOLDS_CSV,
    TEMPORAL_MANIFEST,
    TEMPORAL_MODEL_METADATA,
    TEMPORAL_MODEL_PATH,
    TEMPORAL_OOF_PREDICTIONS_CSV,
    TEMPORAL_SCALER_PATH,
    TEMPORAL_TRAINING_REPORT_MD,
    TEMPORAL_VALIDATION_PREDICTIONS_CSV,
    TEMPORAL_VALIDATION_RESULTS_CSV,
    TEMPORAL_VALIDATION_RESULTS_JSON,
    relative_posix,
)
from src.temporal_features import resolve_device  # noqa: E402
from src.temporal_model import build_temporal_model, count_parameters  # noqa: E402
from src.train import (  # noqa: E402
    compute_metrics,
    json_default,
    package_versions,
    read_json,
    sha256_file,
    utc_now,
)


class TemporalFeatureDataset(Dataset):
    """Sequence dataset with optional frame dropout and feature noise."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        mask: np.ndarray,
        augment: bool = False,
        noise_std: float = 0.0,
        frame_dropout: float = 0.0,
    ):
        self.X = X
        self.y = y
        self.mask = mask
        self.augment = augment
        self.noise_std = float(noise_std)
        self.frame_dropout = float(frame_dropout)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, index: int):
        x = torch.from_numpy(np.array(self.X[index], copy=True))
        mask = torch.from_numpy(np.array(self.mask[index], copy=True))
        label = torch.tensor(int(self.y[index]), dtype=torch.long)

        if self.augment and self.frame_dropout > 0:
            drop = torch.rand(mask.shape[0]) < self.frame_dropout
            kept = mask & ~drop
            if kept.any():
                mask = kept
                x[~mask] = 0.0

        if self.augment and self.noise_std > 0:
            noise = torch.randn_like(x) * self.noise_std
            x = x + noise * mask.unsqueeze(-1).to(dtype=x.dtype)
            x[~mask] = 0.0

        return x, mask, label


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_temporal_data() -> dict:
    if not TEMPORAL_FEATURES_NPZ.exists():
        raise FileNotFoundError(
            f"Missing temporal features: {TEMPORAL_FEATURES_NPZ}\n"
            "Run: python -m src.temporal_features"
        )
    if not TEMPORAL_MANIFEST.exists():
        raise FileNotFoundError(f"Missing temporal feature manifest: {TEMPORAL_MANIFEST}")

    with np.load(TEMPORAL_FEATURES_NPZ, allow_pickle=False) as data:
        required = {
            "X",
            "mask",
            "lengths",
            "y",
            "video_paths",
            "splits",
            "groups",
            "config_hash",
            "frame_dim",
            "frames_per_video",
        }
        missing = sorted(required.difference(data.files))
        if missing:
            raise ValueError(f"temporal_features.npz is missing arrays: {missing}")

        X = np.asarray(data["X"], dtype=np.float32)
        mask = np.asarray(data["mask"], dtype=bool)
        lengths = np.asarray(data["lengths"], dtype=np.int32)
        y = np.asarray(data["y"]).astype(str)
        paths = np.asarray(data["video_paths"]).astype(str)
        splits = np.asarray(data["splits"]).astype(str)
        groups = np.asarray(data["groups"]).astype(str)
        feature_config_hash = str(data["config_hash"].item())
        frame_dim = int(data["frame_dim"].item())
        frames_per_video = int(data["frames_per_video"].item())

    manifest = read_json(TEMPORAL_MANIFEST)
    labels, split_manifest, _ = pp.load_manifests()

    if not manifest.get("test_set_locked"):
        raise ValueError("Temporal feature manifest does not lock the test set")
    if not split_manifest["test_set"]["locked"]:
        raise ValueError("splits.json does not lock the test set")
    if feature_config_hash != manifest["config_hash"]:
        raise ValueError("Temporal feature config hash does not match its manifest")
    if frame_dim != TEMPORAL_FRAME_DIM:
        raise ValueError(f"Expected frame dim {TEMPORAL_FRAME_DIM}, got {frame_dim}")
    if X.ndim != 3 or X.shape[1:] != (frames_per_video, frame_dim):
        raise ValueError(f"Unexpected temporal feature shape: {X.shape}")
    if mask.shape != X.shape[:2] or lengths.shape != (X.shape[0],):
        raise ValueError("Mask or lengths shape does not match temporal features")
    if not np.array_equal(mask.sum(axis=1), lengths):
        raise ValueError("Frame mask does not match sequence lengths")
    if not np.isfinite(X).all():
        raise ValueError("Temporal feature matrix contains non-finite values")
    if len(set(paths)) != len(paths):
        raise ValueError("Temporal features contain duplicate video paths")
    if set(y) != set(CLASS_NAMES):
        raise ValueError(f"Unexpected class labels: {sorted(set(y))}")
    if not set(splits).issubset(set(SPLIT_NAMES)):
        raise ValueError(f"Unexpected split labels: {sorted(set(splits))}")

    label_map = dict(zip(labels["video_path"], labels["label"]))
    split_map = dict(zip(labels["video_path"], labels["split"]))
    group_map = dict(zip(labels["video_path"], labels["source_group"]))
    for path, label, split_name, group in zip(paths, y, splits, groups):
        if path not in label_map:
            raise ValueError(f"Temporal path missing from labels.csv: {path}")
        if label_map[path] != label:
            raise ValueError(f"Label mismatch for {path}")
        if split_map[path] != split_name:
            raise ValueError(f"Split mismatch for {path}")
        if str(group_map[path]).lower() != group.lower():
            raise ValueError(f"Group mismatch for {path}")

    if int(manifest["dataset"]["n_successful"]) != len(paths):
        raise ValueError("Temporal manifest successful-video count does not match arrays")

    test_mask = splits == "test"
    if int(test_mask.sum()) != int(manifest["test_rows_included"]):
        raise ValueError("Temporal manifest test-row count does not match the arrays")
    test_paths = set(paths[test_mask])
    development_paths = set(paths[splits != "test"])
    if test_paths & development_paths:
        raise ValueError("Test rows overlap development rows")

    indices = {name: np.where(splits == name)[0] for name in SPLIT_NAMES}
    train_indices = indices["train"]
    validation_indices = indices["validation"]
    if len(train_indices) == 0 or len(validation_indices) == 0:
        raise ValueError("Training and validation splits must both be non-empty")

    train_groups = set(groups[train_indices])
    validation_groups = set(groups[validation_indices])
    test_groups = set(groups[indices["test"]])
    if train_groups & validation_groups:
        raise ValueError("Train and validation groups overlap")
    if train_groups & test_groups or validation_groups & test_groups:
        raise ValueError("Test groups overlap development groups")

    y_index = np.zeros(len(y), dtype=np.int64)
    for class_index, class_name in enumerate(CLASS_NAMES):
        y_index[y == class_name] = class_index

    check = {
        "features_npz": relative_posix(TEMPORAL_FEATURES_NPZ),
        "features_sha256": sha256_file(TEMPORAL_FEATURES_NPZ),
        "feature_config_hash": feature_config_hash,
        "n_videos": int(len(y)),
        "frames_per_video": int(frames_per_video),
        "frame_dim": int(frame_dim),
        "shape": list(X.shape),
        "all_features_finite": True,
        "paths_unique": True,
        "mask_matches_lengths": True,
        "class_counts": {cls: int(np.sum(y == cls)) for cls in CLASS_NAMES},
        "split_counts": {name: int(len(indices[name])) for name in SPLIT_NAMES},
        "split_class_counts": {
            name: {cls: int(np.sum(y[indices[name]] == cls)) for cls in CLASS_NAMES}
            for name in SPLIT_NAMES
        },
        "split_groups": {name: int(len(set(groups[indices[name]]))) for name in SPLIT_NAMES},
        "test_rows_included": int(test_mask.sum()),
        "test_rows_used_for_training_or_selection": 0,
        "test_set_locked": True,
    }

    return {
        "X": X,
        "mask": mask,
        "lengths": lengths,
        "y": y,
        "y_index": y_index,
        "paths": paths,
        "splits": splits,
        "groups": groups,
        "indices": indices,
        "frames_per_video": frames_per_video,
        "frame_dim": frame_dim,
        "manifest": manifest,
        "check": check,
    }


def make_group_folds(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    strategy: str,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if len(set(groups)) < n_splits:
        raise ValueError(
            f"Cannot make {n_splits} folds from {len(set(groups))} groups"
        )

    if strategy == "group":
        splitter = GroupKFold(n_splits=n_splits)
        folds = list(splitter.split(np.zeros(len(y)), y, groups))
    elif strategy == "stratified_group":
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
        folds = list(splitter.split(np.zeros(len(y)), y, groups))
    else:
        raise ValueError(f"Unknown fold strategy: {strategy}")

    checked = []
    for fold_index, (train_positions, validation_positions) in enumerate(folds):
        train_groups = set(groups[train_positions])
        validation_groups = set(groups[validation_positions])
        if train_groups & validation_groups:
            raise ValueError(f"Fold {fold_index} has group leakage")
        if len(np.unique(y[train_positions])) < len(CLASS_NAMES):
            raise ValueError(f"Fold {fold_index} training rows miss a class")
        if len(validation_positions) == 0:
            raise ValueError(f"Fold {fold_index} has no validation rows")
        checked.append(
            (
                np.asarray(train_positions, dtype=np.int64),
                np.asarray(validation_positions, dtype=np.int64),
            )
        )
    return checked


def split_inner_validation(
    indices: np.ndarray,
    y_index: np.ndarray,
    groups: np.ndarray,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(indices) < 4:
        raise ValueError("Not enough rows for an inner validation split")
    for offset in range(20):
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=validation_fraction,
            random_state=seed + offset,
        )
        inner_train, inner_validation = next(
            splitter.split(indices, y_index[indices], groups[indices])
        )
        train_rows = indices[inner_train]
        validation_rows = indices[inner_validation]
        if len(validation_rows) == 0:
            continue
        if len(np.unique(y_index[train_rows])) < len(CLASS_NAMES):
            continue
        if set(groups[train_rows]) & set(groups[validation_rows]):
            continue
        return train_rows, validation_rows
    raise ValueError("Could not create a group-disjoint inner validation split")


def fit_scaler(X: np.ndarray, mask: np.ndarray, indices: np.ndarray) -> StandardScaler:
    frames = X[indices][mask[indices]]
    if frames.size == 0:
        raise ValueError("Cannot fit scaler without valid frames")
    scaler = StandardScaler()
    scaler.fit(frames)
    return scaler


def transform_subset(
    X: np.ndarray,
    mask: np.ndarray,
    indices: np.ndarray,
    scaler: StandardScaler,
) -> tuple[np.ndarray, np.ndarray]:
    subset = np.array(X[indices], dtype=np.float32, copy=True)
    subset_mask = np.array(mask[indices], dtype=bool, copy=True)
    flat = scaler.transform(subset.reshape(-1, subset.shape[-1]))
    transformed = flat.reshape(subset.shape).astype(np.float32)
    transformed[~subset_mask] = 0.0
    return transformed, subset_mask


def make_loader(
    X: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    batch_size: int,
    seed: int,
    shuffle: bool,
    augment: bool,
    noise_std: float,
    frame_dropout: float,
) -> DataLoader:
    dataset = TemporalFeatureDataset(
        X,
        y,
        mask,
        augment=augment,
        noise_std=noise_std,
        frame_dropout=frame_dropout,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_rows = 0
    for x, mask, labels in loader:
        x = x.to(device)
        mask = mask.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, mask=mask)
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += float(loss.detach()) * len(labels)
        total_rows += len(labels)
    return total_loss / max(total_rows, 1)


@torch.inference_mode()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    probabilities = []
    labels = []
    total_loss = 0.0
    total_rows = 0
    for x, mask, batch_labels in loader:
        x = x.to(device)
        mask = mask.to(device)
        batch_labels = batch_labels.to(device)
        logits = model(x, mask=mask)
        loss = criterion(logits, batch_labels)
        probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
        labels.append(batch_labels.cpu().numpy())
        total_loss += float(loss) * len(batch_labels)
        total_rows += len(batch_labels)
    return (
        np.concatenate(probabilities, axis=0),
        np.concatenate(labels, axis=0),
        total_loss / max(total_rows, 1),
    )


def group_balanced_error(
    y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray
) -> float:
    errors = []
    for group in np.unique(groups):
        group_mask = groups == group
        errors.append(float(np.mean(y_true[group_mask] != y_pred[group_mask])))
    return float(np.mean(errors)) if errors else 0.0


def metrics_from_probabilities(
    y_index: np.ndarray,
    probabilities: np.ndarray,
    groups: np.ndarray,
) -> tuple[dict, np.ndarray]:
    class_names = np.asarray(CLASS_NAMES)
    predicted_index = probabilities.argmax(axis=1)
    y_true = class_names[y_index]
    y_pred = class_names[predicted_index]
    metrics = compute_metrics(y_true, y_pred)
    metrics["group_balanced_error"] = group_balanced_error(y_true, y_pred, groups)
    metrics["group_balanced_accuracy"] = 1.0 - metrics["group_balanced_error"]
    return metrics, predicted_index


def selection_key(metrics: dict) -> tuple[float, float, float]:
    return (
        round(metrics["f1_macro"], 12),
        -round(metrics["group_balanced_error"], 12),
        round(metrics["balanced_accuracy"], 12),
    )


def train_fold(
    data: dict,
    train_indices: np.ndarray,
    eval_indices: np.ndarray,
    config: dict,
    seed: int,
    args,
    device: torch.device,
) -> dict:
    set_seed(seed)
    X = data["X"]
    mask = data["mask"]
    y_index = data["y_index"]
    groups = data["groups"]

    inner_train, inner_validation = split_inner_validation(
        train_indices,
        y_index,
        groups,
        args.validation_fraction,
        seed,
    )

    inner_scaler = fit_scaler(X, mask, inner_train)
    X_inner_train, mask_inner_train = transform_subset(
        X, mask, inner_train, inner_scaler
    )
    X_inner_validation, mask_inner_validation = transform_subset(
        X, mask, inner_validation, inner_scaler
    )

    model = build_temporal_model(
        architecture=config["architecture"],
        input_dim=data["frame_dim"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        num_classes=len(CLASS_NAMES),
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1)
    )

    inner_loader = make_loader(
        X_inner_train,
        y_index[inner_train],
        mask_inner_train,
        args.batch_size,
        seed,
        shuffle=True,
        augment=args.augment,
        noise_std=args.noise_std,
        frame_dropout=args.frame_dropout,
    )
    inner_validation_loader = make_loader(
        X_inner_validation,
        y_index[inner_validation],
        mask_inner_validation,
        args.batch_size,
        seed,
        shuffle=False,
        augment=False,
        noise_std=0.0,
        frame_dropout=0.0,
    )

    best_epoch = 1
    best_key = (-1.0, -1.0, -1.0)
    bad_epochs = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, inner_loader, optimizer, criterion, device)
        scheduler.step()
        probabilities, labels, validation_loss = predict_loader(
            model, inner_validation_loader, criterion, device
        )
        metrics, _ = metrics_from_probabilities(
            labels, probabilities, groups[inner_validation]
        )
        key = selection_key(metrics)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "inner_validation_loss": round(validation_loss, 6),
                "inner_f1_macro": round(metrics["f1_macro"], 6),
                "inner_group_balanced_error": round(
                    metrics["group_balanced_error"], 6
                ),
                "learning_rate": round(optimizer.param_groups[0]["lr"], 8),
            }
        )
        if key > best_key:
            best_key = key
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break

    scaler = fit_scaler(X, mask, train_indices)
    X_train, mask_train = transform_subset(X, mask, train_indices, scaler)
    X_eval, mask_eval = transform_subset(X, mask, eval_indices, scaler)

    final_model = build_temporal_model(
        architecture=config["architecture"],
        input_dim=data["frame_dim"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        num_classes=len(CLASS_NAMES),
    ).to(device)
    final_optimizer = torch.optim.AdamW(
        final_model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    final_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        final_optimizer, T_max=max(best_epoch, 1)
    )
    train_loader = make_loader(
        X_train,
        y_index[train_indices],
        mask_train,
        args.batch_size,
        seed + 17,
        shuffle=True,
        augment=args.augment,
        noise_std=args.noise_std,
        frame_dropout=args.frame_dropout,
    )
    for _ in range(best_epoch):
        train_epoch(final_model, train_loader, final_optimizer, criterion, device)
        final_scheduler.step()

    eval_loader = make_loader(
        X_eval,
        y_index[eval_indices],
        mask_eval,
        args.batch_size,
        seed,
        shuffle=False,
        augment=False,
        noise_std=0.0,
        frame_dropout=0.0,
    )
    probabilities, labels, eval_loss = predict_loader(
        final_model, eval_loader, criterion, device
    )
    metrics, predicted_index = metrics_from_probabilities(
        labels, probabilities, groups[eval_indices]
    )

    return {
        "model": final_model,
        "scaler": scaler,
        "best_epoch": int(best_epoch),
        "history": history,
        "probabilities": probabilities,
        "predicted_index": predicted_index,
        "true_index": labels,
        "metrics": metrics,
        "eval_loss": float(eval_loss),
    }


def run_group_cv(
    data: dict,
    train_indices: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    config: dict,
    seeds: list[int],
    args,
    device: torch.device,
) -> dict:
    oof_probabilities = np.zeros(
        (len(train_indices), len(CLASS_NAMES)), dtype=np.float32
    )
    fold_records = []
    for seed in seeds:
        for fold_index, (train_positions, validation_positions) in enumerate(folds):
            result = train_fold(
                data,
                train_indices[train_positions],
                train_indices[validation_positions],
                config,
                seed + fold_index * 1009,
                args,
                device,
            )
            oof_probabilities[validation_positions] += result["probabilities"]
            fold_records.append(
                {
                    "seed": int(seed),
                    "fold": int(fold_index),
                    "n_train": int(len(train_positions)),
                    "n_validation": int(len(validation_positions)),
                    "best_epoch": result["best_epoch"],
                    "eval_loss": round(result["eval_loss"], 6),
                    "metrics": result["metrics"],
                }
            )

    oof_probabilities /= float(len(seeds))
    groups = data["groups"][train_indices]
    metrics, predicted_index = metrics_from_probabilities(
        data["y_index"][train_indices], oof_probabilities, groups
    )
    return {
        "config": config,
        "seeds": seeds,
        "oof_probabilities": oof_probabilities,
        "oof_predicted_index": predicted_index,
        "metrics": metrics,
        "folds": fold_records,
    }


def build_configs(args) -> list[dict]:
    architectures = parse_strings(args.architectures)
    hidden_dims = parse_ints(args.hidden_dims)
    dropouts = parse_floats(args.dropouts)
    configs = []
    for architecture in architectures:
        for hidden_dim in hidden_dims:
            for dropout in dropouts:
                configs.append(
                    {
                        "architecture": architecture,
                        "hidden_dim": int(hidden_dim),
                        "num_layers": int(args.layers),
                        "dropout": float(dropout),
                        "lr": float(args.lr),
                        "weight_decay": float(args.weight_decay),
                        "batch_size": int(args.batch_size),
                    }
                )
    return configs


def parse_strings(value: str) -> list[str]:
    values = [part.strip() for part in value.split(",") if part.strip()]
    if not values:
        raise ValueError("Expected at least one value")
    return values


def parse_ints(value: str) -> list[int]:
    return [int(part) for part in parse_strings(value)]


def parse_floats(value: str) -> list[float]:
    return [float(part) for part in parse_strings(value)]


def write_group_folds(
    data: dict,
    train_indices: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> None:
    rows = []
    for fold_index, (train_positions, validation_positions) in enumerate(folds):
        for role, positions in (
            ("train", train_positions),
            ("validation", validation_positions),
        ):
            for position in positions:
                row_index = train_indices[position]
                rows.append(
                    {
                        "fold": fold_index,
                        "role": role,
                        "video_path": data["paths"][row_index],
                        "label": data["y"][row_index],
                        "source_group": data["groups"][row_index],
                    }
                )
    frame = pd.DataFrame(rows).sort_values(
        ["fold", "role", "video_path"]
    ).reset_index(drop=True)
    TEMPORAL_GROUP_FOLDS_CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TEMPORAL_GROUP_FOLDS_CSV, index=False, lineterminator="\n")


def save_checkpoint(
    models: list[nn.Module],
    scalers: list[StandardScaler],
    best_config: dict,
    data: dict,
    seeds: list[int],
    best_epochs: list[int],
) -> None:
    TEMPORAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "phase": 9,
        "architecture": best_config["architecture"],
        "input_dim": int(data["frame_dim"]),
        "hidden_dim": int(best_config["hidden_dim"]),
        "num_layers": int(best_config["num_layers"]),
        "dropout": float(best_config["dropout"]),
        "num_classes": len(CLASS_NAMES),
        "class_names": list(CLASS_NAMES),
        "frames_per_video": int(data["frames_per_video"]),
        "seeds": [int(seed) for seed in seeds],
        "best_epochs": [int(epoch) for epoch in best_epochs],
        "state_dicts": [
            {key: value.detach().cpu() for key, value in model.state_dict().items()}
            for model in models
        ],
    }
    torch.save(checkpoint, TEMPORAL_MODEL_PATH)
    joblib.dump(scalers, TEMPORAL_SCALER_PATH)


def write_results_csv(results: list[dict]) -> None:
    rows = []
    for result in results:
        config = result["config"]
        metrics = result["metrics"]
        rows.append(
            {
                "architecture": config["architecture"],
                "hidden_dim": config["hidden_dim"],
                "num_layers": config["num_layers"],
                "dropout": config["dropout"],
                "lr": config["lr"],
                "weight_decay": config["weight_decay"],
                "cv_seeds": ",".join(str(seed) for seed in result["seeds"]),
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "f1_macro": metrics["f1_macro"],
                "false_positive_rate": metrics["false_positive_rate"],
                "false_negative_rate": metrics["false_negative_rate"],
                "group_balanced_error": metrics["group_balanced_error"],
            }
        )
    TEMPORAL_VALIDATION_RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        TEMPORAL_VALIDATION_RESULTS_CSV, index=False, lineterminator="\n"
    )


def write_oof_predictions(
    data: dict, train_indices: np.ndarray, best: dict
) -> None:
    frame = pd.DataFrame(
        {
            "video_path": data["paths"][train_indices],
            "true_label": data["y"][train_indices],
            "predicted_label": np.asarray(CLASS_NAMES)[
                best["oof_predicted_index"]
            ],
            "prob_Normal": best["oof_probabilities"][:, 0],
            "prob_Shoplifting": best["oof_probabilities"][:, 1],
            "source_group": data["groups"][train_indices],
        }
    )
    TEMPORAL_OOF_PREDICTIONS_CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TEMPORAL_OOF_PREDICTIONS_CSV, index=False, lineterminator="\n")


def write_validation_predictions(
    data: dict,
    validation_indices: np.ndarray,
    probabilities: np.ndarray,
    predicted_index: np.ndarray,
) -> None:
    frame = pd.DataFrame(
        {
            "video_path": data["paths"][validation_indices],
            "true_label": data["y"][validation_indices],
            "predicted_label": np.asarray(CLASS_NAMES)[predicted_index],
            "prob_Normal": probabilities[:, 0],
            "prob_Shoplifting": probabilities[:, 1],
            "source_group": data["groups"][validation_indices],
        }
    )
    TEMPORAL_VALIDATION_PREDICTIONS_CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        TEMPORAL_VALIDATION_PREDICTIONS_CSV, index=False, lineterminator="\n"
    )


def write_report(
    data: dict,
    args,
    best: dict,
    final_metrics: dict,
    final_records: list[dict],
) -> None:
    config = best["config"]
    train_counts = data["check"]["split_class_counts"]["train"]
    validation_counts = data["check"]["split_class_counts"]["validation"]
    lines = [
        "# Temporal Classifier Training Report",
        "",
        f"Generated: `{utc_now()}`",
        "",
        "## Selected model",
        "",
        f"- Architecture: **{config['architecture']}**",
        f"- Hidden dimension: **{config['hidden_dim']}**",
        f"- Layers: **{config['num_layers']}**",
        f"- Dropout: **{config['dropout']}**",
        f"- Learning rate: **{config['lr']}**",
        f"- Weight decay: **{config['weight_decay']}**",
        f"- Final seeds: **{', '.join(str(seed) for seed in args.final_seeds)}**",
        f"- Final best epochs: **{', '.join(str(r['best_epoch']) for r in final_records)}**",
        "",
        "## Leakage protocol",
        "",
        "- Model selection used grouped OOF predictions on the training split only.",
        "- Each outer fold used a group-disjoint inner split for early stopping, then "
        "refit on the full outer training fold.",
        "- The validation split was evaluated once after OOF selection.",
        f"- Test rows used for training or selection: **0** "
        f"(test rows cached: {data['check']['test_rows_included']})",
        "",
        "## Data",
        "",
        f"- Training videos: **{data['check']['split_counts']['train']}** "
        f"({train_counts['Normal']} Normal, {train_counts['Shoplifting']} Shoplifting)",
        f"- Validation videos: **{data['check']['split_counts']['validation']}** "
        f"({validation_counts['Normal']} Normal, "
        f"{validation_counts['Shoplifting']} Shoplifting)",
        f"- Frames per video: **{data['frames_per_video']}**",
        f"- Frame feature dimension: **{data['frame_dim']}**",
        "",
        "## Grouped OOF metrics",
        "",
        f"- Accuracy: **{best['metrics']['accuracy']:.4f}**",
        f"- Balanced accuracy: **{best['metrics']['balanced_accuracy']:.4f}**",
        f"- Macro F1: **{best['metrics']['f1_macro']:.4f}**",
        f"- Group-balanced error: **{best['metrics']['group_balanced_error']:.4f}**",
        "",
        "## Locked validation metrics",
        "",
        f"- Accuracy: **{final_metrics['accuracy']:.4f}**",
        f"- Balanced accuracy: **{final_metrics['balanced_accuracy']:.4f}**",
        f"- Macro F1: **{final_metrics['f1_macro']:.4f}**",
        f"- Group-balanced error: **{final_metrics['group_balanced_error']:.4f}**",
        f"- False positives: **{final_metrics['false_positive']}**",
        f"- False negatives: **{final_metrics['false_negative']}**",
        "",
        "## Per-class validation metrics",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for class_name in CLASS_NAMES:
        info = final_metrics["per_class"][class_name]
        lines.append(
            f"| {class_name} | {info['precision']:.4f} | {info['recall']:.4f} | "
            f"{info['f1']:.4f} | {info['support']} |"
        )

    lines += [
        "",
        "## Outputs",
        "",
        f"- Model checkpoint: `{relative_posix(TEMPORAL_MODEL_PATH)}`",
        f"- Scaler: `{relative_posix(TEMPORAL_SCALER_PATH)}`",
        f"- Metadata: `{relative_posix(TEMPORAL_MODEL_METADATA)}`",
        f"- OOF predictions: `{relative_posix(TEMPORAL_OOF_PREDICTIONS_CSV)}`",
        f"- Validation predictions: `{relative_posix(TEMPORAL_VALIDATION_PREDICTIONS_CSV)}`",
        f"- Group folds: `{relative_posix(TEMPORAL_GROUP_FOLDS_CSV)}`",
        "",
        "## Caveats",
        "",
        "- Labels are video-level folder labels, not independently verified "
        "frame-level annotations.",
        "- The validation split is small, so metric differences may be unstable.",
        "- Test performance is intentionally not computed in this phase.",
        "",
    ]
    TEMPORAL_TRAINING_REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    TEMPORAL_TRAINING_REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--fold-strategy",
        choices=("group", "stratified_group"),
        default="group",
    )
    parser.add_argument(
        "--architectures", default="attention_mil,gru,tcn"
    )
    parser.add_argument("--hidden-dims", default="256")
    parser.add_argument("--dropouts", default="0.2")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-3)
    parser.add_argument("--cv-seeds", default="0")
    parser.add_argument("--final-seeds", default="0,1,2")
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--frame-dropout", type=float, default=0.1)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args(argv)

    args.cv_seeds = parse_ints(args.cv_seeds)
    args.final_seeds = parse_ints(args.final_seeds)
    args.augment = not args.no_augment
    if not 0.0 < args.validation_fraction < 0.5:
        raise ValueError("--validation-fraction must be between 0 and 0.5")
    if args.epochs < 1:
        raise ValueError("--epochs must be positive")

    started = time.perf_counter()
    set_seed(args.seed)
    device = resolve_device(args.device)
    data = load_temporal_data()
    check = data["check"]

    print("Temporal training data verification")
    print(f"  Videos: {check['n_videos']}")
    print(f"  Train/validation/test: {check['split_counts']}")
    print(f"  Frames per video: {check['frames_per_video']}")
    print(f"  Frame dim: {check['frame_dim']}")
    print(f"  Test rows used for training or selection: 0")
    print(f"  Device: {device}")

    train_indices = data["indices"]["train"]
    validation_indices = data["indices"]["validation"]
    folds = make_group_folds(
        data["y_index"][train_indices],
        data["groups"][train_indices],
        args.folds,
        args.fold_strategy,
        args.seed,
    )
    write_group_folds(data, train_indices, folds)

    configs = build_configs(args)
    print(
        f"\nSearching {len(configs)} config(s) with "
        f"{args.folds} grouped folds and seeds {args.cv_seeds}"
    )

    results = []
    for config in configs:
        result = run_group_cv(
            data, train_indices, folds, config, args.cv_seeds, args, device
        )
        results.append(result)
        metrics = result["metrics"]
        print(
            f"  {config['architecture']:<14} "
            f"hidden={config['hidden_dim']:<4} "
            f"dropout={config['dropout']:<4} "
            f"OOF macroF1={metrics['f1_macro']:.4f} "
            f"groupErr={metrics['group_balanced_error']:.4f}"
        )

    best = max(results, key=lambda result: selection_key(result["metrics"]))
    print(
        "\nSelected config: "
        f"{best['config']['architecture']} hidden={best['config']['hidden_dim']} "
        f"dropout={best['config']['dropout']}"
    )

    final_models = []
    final_scalers = []
    final_probabilities = []
    final_records = []
    for seed in args.final_seeds:
        result = train_fold(
            data,
            train_indices,
            validation_indices,
            best["config"],
            seed,
            args,
            device,
        )
        final_models.append(result["model"])
        final_scalers.append(result["scaler"])
        final_probabilities.append(result["probabilities"])
        final_records.append(
            {
                "seed": int(seed),
                "best_epoch": result["best_epoch"],
                "eval_loss": round(result["eval_loss"], 6),
                "metrics": result["metrics"],
            }
        )
        print(
            f"  final seed={seed} epoch={result['best_epoch']} "
            f"val macroF1={result['metrics']['f1_macro']:.4f}"
        )

    ensemble_probabilities = np.mean(np.stack(final_probabilities), axis=0)
    final_metrics, final_predicted_index = metrics_from_probabilities(
        data["y_index"][validation_indices],
        ensemble_probabilities,
        data["groups"][validation_indices],
    )

    save_checkpoint(
        final_models,
        final_scalers,
        best["config"],
        data,
        args.final_seeds,
        [record["best_epoch"] for record in final_records],
    )
    write_oof_predictions(data, train_indices, best)
    write_validation_predictions(
        data,
        validation_indices,
        ensemble_probabilities,
        final_predicted_index,
    )
    write_results_csv(results)
    write_report(
        data,
        args,
        best,
        final_metrics,
        final_records,
    )

    payload = {
        "phase": 9,
        "created_utc": utc_now(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "device": str(device),
        "random_seed": int(args.seed),
        "fold_strategy": args.fold_strategy,
        "n_folds": int(args.folds),
        "data_check": check,
        "training_protocol": {
            "selection_split": "training-only grouped OOF",
            "early_stopping": "group-disjoint inner validation within each outer fold",
            "refit": "full outer training fold for selected best epoch",
            "final_evaluation": "locked validation split, evaluated once",
            "test_set_used": False,
            "test_rows_used_for_training_or_selection": 0,
        },
        "search_space": configs,
        "selected_config": best["config"],
        "selected_config_oof_metrics": best["metrics"],
        "cv_results": results,
        "final_ensemble": {
            "seeds": [int(seed) for seed in args.final_seeds],
            "members": final_records,
            "metrics": final_metrics,
        },
        "features": {
            "temporal_features_npz": check["features_npz"],
            "temporal_features_sha256": check["features_sha256"],
            "feature_config_hash": check["feature_config_hash"],
            "frames_per_video": check["frames_per_video"],
            "frame_dim": check["frame_dim"],
        },
        "outputs": {
            "model": relative_posix(TEMPORAL_MODEL_PATH),
            "scaler": relative_posix(TEMPORAL_SCALER_PATH),
            "metadata": relative_posix(TEMPORAL_MODEL_METADATA),
            "oof_predictions": relative_posix(TEMPORAL_OOF_PREDICTIONS_CSV),
            "validation_predictions": relative_posix(
                TEMPORAL_VALIDATION_PREDICTIONS_CSV
            ),
            "group_folds": relative_posix(TEMPORAL_GROUP_FOLDS_CSV),
            "report": relative_posix(TEMPORAL_TRAINING_REPORT_MD),
        },
        "test_set_locked": True,
        "test_predictions_computed": False,
        "package_versions": package_versions(),
    }

    TEMPORAL_VALIDATION_RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    temporary = TEMPORAL_VALIDATION_RESULTS_JSON.with_name(
        TEMPORAL_VALIDATION_RESULTS_JSON.name + ".tmp"
    )
    temporary.write_text(
        json.dumps(payload, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(TEMPORAL_VALIDATION_RESULTS_JSON)

    TEMPORAL_MODEL_METADATA.parent.mkdir(parents=True, exist_ok=True)
    temporary = TEMPORAL_MODEL_METADATA.with_name(
        TEMPORAL_MODEL_METADATA.name + ".tmp"
    )
    temporary.write_text(
        json.dumps(payload, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(TEMPORAL_MODEL_METADATA)

    print("\nLocked validation metrics")
    print(f"  Accuracy: {final_metrics['accuracy']:.4f}")
    print(f"  Balanced accuracy: {final_metrics['balanced_accuracy']:.4f}")
    print(f"  Macro F1: {final_metrics['f1_macro']:.4f}")
    print(f"  Group-balanced error: {final_metrics['group_balanced_error']:.4f}")
    print(f"  Test rows used: 0")
    print(f"  Model: {relative_posix(TEMPORAL_MODEL_PATH)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
