from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_stage0 import (  # noqa: E402
    N_FOLDS,
    build_clean_validation,
    build_component_map,
    build_corrected_folds,
    check_clean_design,
)


def make_metadata() -> pd.DataFrame:
    rows = []
    for group_index in range(20):
        label = "Normal" if group_index < 10 else "Shoplifting"
        for video_index in range(5):
            rows.append(
                {
                    "video_path": f"video_{group_index}_{video_index}.mp4",
                    "label": label,
                    "split": "train",
                    "source_group": f"g{group_index}",
                    "cache_file": f"{group_index}_{video_index}.npz",
                }
            )
    return pd.DataFrame(rows)


def test_component_map_merges_cross_split_pair_and_uses_minimum_root():
    metadata = pd.DataFrame(
        {
            "video_path": ["a.mp4", "b.mp4", "c.mp4"],
            "label": ["Normal", "Normal", "Shoplifting"],
            "split": ["train", "validation", "train"],
            "source_group": ["g2", "g1", "g3"],
            "cache_file": ["a.npz", "b.npz", "c.npz"],
        }
    )
    pairs = pd.DataFrame(
        {
            "video_a": ["a.mp4"],
            "video_b": ["b.mp4"],
            "label_a": ["Normal"],
            "label_b": ["Normal"],
            "split_a": ["train"],
            "split_b": ["validation"],
            "source_group_a": ["g2"],
            "source_group_b": ["g1"],
            "cosine": [0.999],
        }
    )
    component_map, enriched = build_component_map(metadata, pairs)
    assert component_map["g1"] == "g1"
    assert component_map["g2"] == "g1"
    assert component_map["g3"] == "g3"
    assert bool(enriched.loc[0, "cross_split"])
    assert bool(enriched.loc[0, "cross_source_group"])


def test_corrected_folds_keep_component_purity():
    metadata = make_metadata()
    component_map = {group: group for group in metadata["source_group"].unique()}
    folds = build_corrected_folds(metadata, component_map)
    assert set(folds["fold"].unique()) == set(range(N_FOLDS))
    assert len(folds) == len(metadata)
    for _, component_frame in folds.groupby("component_id"):
        assert component_frame["fold"].nunique() == 1
    for _, fold_frame in folds.groupby("fold"):
        assert set(fold_frame["label"].unique()) == {"Normal", "Shoplifting"}


def test_clean_validation_excludes_component_with_training_video():
    metadata = pd.DataFrame(
        {
            "video_path": ["train_a.mp4", "val_a.mp4", "val_b.mp4"],
            "label": ["Normal", "Normal", "Shoplifting"],
            "split": ["train", "validation", "validation"],
            "source_group": ["g1", "g1", "g2"],
            "cache_file": ["a.npz", "b.npz", "c.npz"],
        }
    )
    component_map = {"g1": "g1", "g2": "g2"}
    train_folds = pd.DataFrame(
        {
            "component_id": ["g1"],
            "fold": [0],
        }
    )
    clean = build_clean_validation(
        metadata[metadata["split"] == "validation"].copy(),
        component_map,
        set(train_folds["component_id"]),
    )
    values = clean.set_index("video_path")["included"].to_dict()
    assert values == {"val_a.mp4": False, "val_b.mp4": True}


def test_clean_design_detects_component_overlap_and_pair_crossing():
    metadata = make_metadata()
    component_map = {group: group for group in metadata["source_group"].unique()}
    folds = build_corrected_folds(metadata, component_map)
    validation = pd.DataFrame(
        {
            "video_path": ["val_a.mp4", "val_b.mp4"],
            "label": ["Normal", "Shoplifting"],
            "split": ["validation", "validation"],
            "source_group": ["g0", "g19"],
            "cache_file": ["d.npz", "e.npz"],
        }
    )
    clean = build_clean_validation(
        validation, component_map, set(folds["component_id"])
    )
    assert not clean["included"].any()
    clean.loc[:, "included"] = True
    clean.loc[:, "reason"] = "manually included for overlap check"
    pairs = pd.DataFrame(
        {
            "video_a": ["video_0_0.mp4"],
            "video_b": ["val_a.mp4"],
            "label_a": ["Normal"],
            "label_b": ["Normal"],
            "split_a": ["train"],
            "split_b": ["validation"],
            "source_group_a": ["g0"],
            "source_group_b": ["g0"],
            "cosine": [0.999],
        }
    )
    checks = check_clean_design(folds, clean, pairs)
    assert not checks["no_component_overlap"]
    assert checks["component_overlap_train_clean_validation"] == ["g0", "g19"]
    assert not checks["no_detected_pair_crossing"]
    assert len(checks["detected_pair_crossings_train_clean_validation"]) == 1


def test_clean_design_passes_when_validation_component_is_disjoint():
    metadata = make_metadata()
    component_map = {group: group for group in metadata["source_group"].unique()}
    folds = build_corrected_folds(metadata, component_map)
    validation = pd.DataFrame(
        {
            "video_path": ["val_new.mp4"],
            "label": ["Normal"],
            "split": ["validation"],
            "source_group": ["g_new"],
            "cache_file": ["new.npz"],
        }
    )
    component_map["g_new"] = "g_new"
    clean = build_clean_validation(
        validation, component_map, set(folds["component_id"])
    )
    pairs = pd.DataFrame(
        {
            "video_a": ["video_0_0.mp4"],
            "video_b": ["video_1_0.mp4"],
            "label_a": ["Normal"],
            "label_b": ["Normal"],
            "split_a": ["train"],
            "split_b": ["train"],
            "source_group_a": ["g0"],
            "source_group_b": ["g1"],
            "cosine": [0.999],
        }
    )
    checks = check_clean_design(folds, clean, pairs)
    assert checks["no_component_overlap"]
    assert checks["no_detected_pair_crossing"]
    assert clean["included"].all()
