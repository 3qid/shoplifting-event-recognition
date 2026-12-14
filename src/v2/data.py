from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import PROJECT_ROOT, source_group_from_filename
from src.v2.paths import BASELINE_FEATURES, FEATURES_DIR


def _as_str_array(values) -> np.ndarray:
    return np.asarray([str(value) for value in values], dtype=object)


def npz_path(name: str) -> Path:
    return FEATURES_DIR / f"{name}.npz"


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as data:
        required = {"X", "y", "groups", "paths"}
        missing = sorted(required - set(data.files))
        if missing:
            raise ValueError(f"Feature file {path.name} is missing keys: {missing}")
        out = {
            "X": np.asarray(data["X"], dtype=np.float32),
            "y": np.asarray(data["y"], dtype=np.int64),
            "groups": _as_str_array(data["groups"]),
            "paths": _as_str_array(data["paths"]),
        }
        if "splits" in data.files:
            out["splits"] = _as_str_array(data["splits"])
        if "config_hash" in data.files:
            out["config_hash"] = str(np.asarray(data["config_hash"]).item())
        else:
            out["config_hash"] = ""
        if "frames_per_video" in data.files:
            out["frames_per_video"] = int(np.asarray(data["frames_per_video"]).item())
        else:
            out["frames_per_video"] = int(out["X"].shape[1])
    if out["X"].ndim != 3:
        raise ValueError(f"X must be (n, frames, dim), got {out['X'].shape}")
    n = len(out["y"])
    if out["X"].shape[0] != n or len(out["groups"]) != n or len(out["paths"]) != n:
        raise ValueError("Feature arrays have inconsistent row counts")
    if len(set(out["paths"])) != n:
        raise ValueError("Feature paths contain duplicates")
    if not set(np.unique(out["y"])).issubset({0, 1}):
        raise ValueError("Labels must be 0/1")
    derived = np.asarray([source_group_from_filename(str(value)) for value in out["paths"]])
    if not np.array_equal(derived, out["groups"]):
        bad = int(np.sum(derived != out["groups"]))
        raise ValueError(f"Group derivation mismatch for {bad} rows in {path.name}")
    return out


def load_pool(path: Path | None = None) -> dict:
    data = load_npz(path or BASELINE_FEATURES)
    data["name"] = (path or BASELINE_FEATURES).stem
    return data


def _stack_frames(values: list[np.ndarray]) -> np.ndarray:
    lengths = [int(value.shape[0]) for value in values]
    frames = int(max(lengths))
    dim = int(values[0].shape[1])
    padded = np.zeros((len(values), frames, dim), dtype=np.float32)
    mask = np.zeros((len(values), frames), dtype=bool)
    for index, value in enumerate(values):
        length = lengths[index]
        padded[index, :length] = value[:length]
        mask[index, :length] = True
    return padded, mask


def transform_features(X: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    if mode == "raw":
        return X, np.ones(X.shape[:2], dtype=bool)
    centered = X - X.mean(axis=1, keepdims=True)
    if mode == "center":
        return centered, np.ones(X.shape[:2], dtype=bool)
    if mode == "diff":
        differences = np.diff(X, axis=1)
        return _stack_frames([differences[index] for index in range(len(X))])
    if mode == "center_diff":
        differences = np.zeros_like(centered)
        differences[:, :-1] = np.diff(X, axis=1)
        mask = np.ones(X.shape[:2], dtype=bool)
        mask[:, -1] = False
        return np.concatenate([centered, differences], axis=2), mask
    raise ValueError(f"Unknown transform: {mode}")


def save_features(name: str, X: np.ndarray, y: np.ndarray, groups: np.ndarray, paths: np.ndarray, config: dict) -> Path:
    payload = {
        "X": np.asarray(X, dtype=np.float32),
        "y": np.asarray(y, dtype=np.int64),
        "groups": _as_str_array(groups),
        "paths": _as_str_array(paths),
        "feature_dim": np.asarray(X.shape[2], dtype=np.int64),
        "frames_per_video": np.asarray(X.shape[1], dtype=np.int64),
        "config": np.asarray(str(config), dtype=object),
    }
    path = npz_path(name)
    np.savez_compressed(path, **payload)
    return path
