from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.v2.paths import FOLDS_CSV, N_REPEATS, N_SPLITS, SEED


def repeated_group_folds(y: np.ndarray, groups: np.ndarray, paths: np.ndarray | None = None, n_splits: int = N_SPLITS, n_repeats: int = N_REPEATS, seed: int = SEED) -> pd.DataFrame:
    y = np.asarray(y, dtype=np.int64)
    groups = np.asarray([str(value) for value in groups], dtype=object)
    if len(y) != len(groups):
        raise ValueError("y and groups length mismatch")
    if paths is not None and len(paths) != len(y):
        raise ValueError("paths and y length mismatch")
    rows = []
    for repeat in range(n_repeats):
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed) + repeat)
        for fold, (train_idx, eval_idx) in enumerate(splitter.split(np.zeros(len(y)), y, groups)):
            train_groups = set(groups[train_idx].tolist())
            eval_groups = set(groups[eval_idx].tolist())
            overlap = train_groups & eval_groups
            if overlap:
                raise AssertionError(f"repeat {repeat} fold {fold} has {len(overlap)} overlapping groups")
            for index in train_idx:
                rows.append(
                    {
                        "repeat": repeat,
                        "fold": fold,
                        "row_index": int(index),
                        "role": "train",
                        "y": int(y[index]),
                        "group": groups[index],
                        "video_path": str(paths[index]) if paths is not None else "",
                    }
                )
            for index in eval_idx:
                rows.append(
                    {
                        "repeat": repeat,
                        "fold": fold,
                        "row_index": int(index),
                        "role": "eval",
                        "y": int(y[index]),
                        "group": groups[index],
                        "video_path": str(paths[index]) if paths is not None else "",
                    }
                )
    frame = pd.DataFrame(rows)
    for repeat in range(n_repeats):
        subset = frame[frame["repeat"] == repeat]
        if len(subset) != len(y) * n_splits:
            raise AssertionError(f"repeat {repeat} has incorrect assignment count")
        for index in range(len(y)):
            count = int(np.sum((subset["row_index"] == index) & (subset["role"] == "eval").to_numpy()))
            if count != 1:
                raise AssertionError(f"repeat {repeat} row {index} evaluated {count} times")
    return frame


def verify_folds(frame: pd.DataFrame, groups: np.ndarray, n_splits: int = N_SPLITS, n_repeats: int = N_REPEATS) -> None:
    groups = np.asarray([str(value) for value in groups], dtype=object)
    for (repeat, fold), part in frame.groupby(["repeat", "fold"], sort=True):
        train_groups = set(part.loc[part["role"] == "train", "group"].tolist())
        eval_groups = set(part.loc[part["role"] == "eval", "group"].tolist())
        if train_groups & eval_groups:
            raise AssertionError(f"repeat {repeat} fold {fold} leaks groups")
        expected = set(groups[part.loc[part["role"] == "eval", "row_index"].to_numpy()].tolist())
        if expected != eval_groups:
            raise AssertionError(f"repeat {repeat} fold {fold} group mismatch")
    if frame["repeat"].nunique() != n_repeats or frame["fold"].nunique() != n_splits:
        raise AssertionError("unexpected repeat or fold count")


def save_folds(frame: pd.DataFrame, path=FOLDS_CSV) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")
    return path


def load_folds(path=FOLDS_CSV) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["repeat"] = frame["repeat"].astype(int)
    frame["fold"] = frame["fold"].astype(int)
    frame["row_index"] = frame["row_index"].astype(int)
    frame["y"] = frame["y"].astype(int)
    frame["role"] = frame["role"].astype(str)
    frame["group"] = frame["group"].astype(str)
    if "video_path" in frame.columns:
        frame["video_path"] = frame["video_path"].astype(str)
    return frame


def fold_indices(frame: pd.DataFrame, repeat: int, fold: int) -> tuple[np.ndarray, np.ndarray]:
    part = frame[(frame["repeat"] == repeat) & (frame["fold"] == fold)]
    train = part.loc[part["role"] == "train", "row_index"].to_numpy(dtype=np.int64)
    evaluation = part.loc[part["role"] == "eval", "row_index"].to_numpy(dtype=np.int64)
    return train, evaluation


def inner_group_folds(train_idx: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int, n_splits: int = 3):
    train_idx = np.asarray(train_idx, dtype=np.int64)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    result = []
    for inner_train, inner_val in splitter.split(np.zeros(len(train_idx)), y[train_idx], groups[train_idx]):
        inner_train_idx = train_idx[inner_train]
        inner_val_idx = train_idx[inner_val]
        if set(groups[inner_train_idx].tolist()) & set(groups[inner_val_idx].tolist()):
            raise AssertionError("inner fold leaks groups")
        result.append((inner_train_idx, inner_val_idx))
    return result
