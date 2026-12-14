from __future__ import annotations

import numpy as np

from src.v2 import folds as v2folds
from src.v2.paths import FOLDS_CSV


def test_repeated_folds_have_zero_group_overlap():
    groups = np.asarray([f"g{index // 3}" for index in range(30)])
    y = np.asarray([index % 2 for index in range(30)], dtype=np.int64)
    paths = np.asarray([f"v{index}.mp4" for index in range(30)])
    frame = v2folds.repeated_group_folds(y, groups, paths, n_splits=5, n_repeats=3, seed=42)
    v2folds.verify_folds(frame, groups)
    for (repeat, fold), part in frame.groupby(["repeat", "fold"]):
        train_groups = set(part.loc[part["role"] == "train", "group"])
        eval_groups = set(part.loc[part["role"] == "eval", "group"])
        assert train_groups.isdisjoint(eval_groups), (repeat, fold)
        assert len(part) == 30


def test_saved_folds_match_pool_when_available():
    if not FOLDS_CSV.exists():
        return
    frame = v2folds.load_folds(FOLDS_CSV)
    groups = np.empty(int(frame["row_index"].max()) + 1, dtype=object)
    for row in frame.itertuples(index=False):
        groups[row.row_index] = row.group
    v2folds.verify_folds(frame, groups)
    for repeat in sorted(frame["repeat"].unique()):
        part = frame[frame["repeat"] == repeat]
        counts = part[part["role"] == "eval"].groupby("row_index").size()
        assert set(counts.index) == set(range(794))
        assert (counts == 1).all()


def test_inner_folds_are_group_disjoint():
    groups = np.asarray([f"g{index // 4}" for index in range(24)])
    y = np.asarray([index % 2 for index in range(24)])
    train_idx = np.arange(24)
    for inner_train, inner_val in v2folds.inner_group_folds(train_idx, y, groups, seed=7):
        assert set(groups[inner_train]).isdisjoint(set(groups[inner_val]))
        assert len(inner_train) + len(inner_val) == len(train_idx)
