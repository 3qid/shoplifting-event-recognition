from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.config import (
    PHASE6_ANALYSIS_JSON,
    PHASE6_GROUP_SUMMARY_CSV,
    PHASE6_REPORT_MD,
    PHASE6_VIDEO_METRICS_CSV,
    TEST_ERROR_CSV,
    VALIDATION_ERROR_CSV,
)
from src.error_analysis import (
    ERROR_COLUMNS,
    load_and_verify_predictions,
    metric_agreement,
    video_observable_metrics,
)


@pytest.fixture(scope="session")
def loaded():
    return load_and_verify_predictions()


@pytest.mark.skipif(not VALIDATION_ERROR_CSV.exists(), reason="Phase 6 has not been run")
def test_phase6_verification_and_error_tables(loaded):
    validation = pd.read_csv(VALIDATION_ERROR_CSV)
    test = pd.read_csv(TEST_ERROR_CSV)

    assert len(validation) == 25
    assert len(test) == 31
    assert validation["error_type"].value_counts().to_dict() == {
        "false_negative": 16,
        "false_positive": 9,
    }
    assert test["error_type"].value_counts().to_dict() == {
        "false_positive": 17,
        "false_negative": 14,
    }
    for frame, split, prefix in (
        (validation, "validation", "val"),
        (test, "test", "test"),
    ):
        assert list(frame.columns) == ERROR_COLUMNS
        assert frame["video_path"].is_unique
        assert (frame["split"] == split).all()
        assert (frame["true_label"] != frame["predicted_label"]).all()
        assert frame["source_group"].notna().all()
        assert frame["error_id"].str.startswith(f"{prefix}_").all()
        assert frame["abs_decision_score"].notna().all()
        assert (frame["abs_decision_score"] == frame["decision_score"].abs()).all()
        for error_type in ("false_positive", "false_negative"):
            scores = frame.loc[frame["error_type"] == error_type, "abs_decision_score"]
            assert scores.is_monotonic_decreasing

    assert loaded["metadata"]["selected_candidate"] == "linsvc_c0.0001"
    assert loaded["test_evaluation"]["model_version"] == loaded["metadata"]["model_version"]


@pytest.mark.skipif(not PHASE6_ANALYSIS_JSON.exists(), reason="Phase 6 has not been run")
def test_phase6_json_consistency(loaded):
    payload = json.loads(PHASE6_ANALYSIS_JSON.read_text(encoding="utf-8"))
    validation = pd.read_csv(VALIDATION_ERROR_CSV)
    test = pd.read_csv(TEST_ERROR_CSV)
    metrics = pd.read_csv(PHASE6_VIDEO_METRICS_CSV)
    groups = pd.read_csv(PHASE6_GROUP_SUMMARY_CSV)

    assert payload["phase"] == 6
    assert payload["model_version"] == loaded["metadata"]["model_version"]
    assert payload["selected_candidate"] == loaded["metadata"]["selected_candidate"]
    assert payload["verification"] == {
        "phase4_validation_metrics_match": True,
        "phase5_test_metrics_match": True,
        "phase5_model_hash_match": True,
        "model_pipeline": "models/baseline_pipeline.joblib",
        "features_npz": "data/processed/features.npz",
    }
    assert payload["counts"]["validation"] == {
        "n_videos": 114,
        "errors": 25,
        "false_positives": 9,
        "false_negatives": 16,
    }
    assert payload["counts"]["test"] == {
        "n_videos": 118,
        "errors": 31,
        "false_positives": 17,
        "false_negatives": 14,
    }
    assert all(value is False for value in payload["guardrails"].values())
    assert payload["outputs"]["validation_errors_csv"] == "reports/validation_error_analysis.csv"
    assert payload["outputs"]["test_errors_csv"] == "reports/test_error_analysis.csv"
    assert payload["outputs"]["video_metrics_csv"] == "reports/phase6_video_metrics.csv"
    assert payload["outputs"]["group_summary_csv"] == "reports/phase6_group_summary.csv"
    assert payload["outputs"]["review_dir"] == "reports/error_review"

    assert len(metrics) == 232
    assert metrics["video_path"].is_unique
    assert (metrics["frames_decoded"] > 0).all()
    for column in (
        "brightness_mean",
        "contrast_std",
        "blur_laplacian_var",
        "edge_density",
        "colorfulness",
        "motion_mean",
        "motion_max",
    ):
        assert np.isfinite(metrics[column]).all()

    validation_ids = set(validation["video_path"])
    test_ids = set(test["video_path"])
    assert validation_ids.isdisjoint(test_ids)
    assert validation_ids | test_ids == set(metrics.loc[metrics["error_type"] != "correct", "video_path"])

    assert groups.groupby("split")["errors"].sum().to_dict() == {
        "test": 31,
        "validation": 25,
    }
    assert payload["group_counts"]["validation"]["groups_with_errors"] == 15
    assert payload["group_counts"]["test"]["groups_with_errors"] == 16


@pytest.mark.skipif(not PHASE6_ANALYSIS_JSON.exists(), reason="Phase 6 has not been run")
def test_phase6_metric_and_feature_summaries_are_sane():
    payload = json.loads(PHASE6_ANALYSIS_JSON.read_text(encoding="utf-8"))
    score_rows = {(row["split"], row["error_type"]): row for row in payload["score_summary"]}
    feature_rows = {
        (row["split"], row["error_type"]): row for row in payload["feature_summary"]
    }

    assert score_rows[("validation", "correct")]["n"] == 89
    assert score_rows[("validation", "false_positive")]["n"] == 9
    assert score_rows[("validation", "false_negative")]["n"] == 16
    assert score_rows[("test", "correct")]["n"] == 87
    assert score_rows[("test", "false_positive")]["n"] == 17
    assert score_rows[("test", "false_negative")]["n"] == 14
    for row in score_rows.values():
        assert 0.0 <= row["min_abs_score"] <= row["max_abs_score"]
        assert 0 <= row["at_or_below_0_10"] <= row["at_or_below_0_20"] <= row["n"]
    for row in feature_rows.values():
        assert 0 <= row["nearest_train_matches_true"] <= row["n"]
        assert 0 <= row["nearest_train_matches_predicted"] <= row["n"]
        assert 0 <= row["centroid_points_to_true_class"] <= row["n"]
        assert 0.0 <= row["median_nearest_train_similarity"] <= 1.0


@pytest.mark.skipif(not PHASE6_VIDEO_METRICS_CSV.exists(), reason="Phase 6 has not been run")
def test_observable_metrics_recompute_for_one_error_video():
    metrics = pd.read_csv(PHASE6_VIDEO_METRICS_CSV)
    row = metrics[metrics["error_type"] == "false_negative"].iloc[0]
    recomputed = video_observable_metrics(row["video_path"])

    assert recomputed["frames_decoded"] == 8
    for column in (
        "brightness_mean",
        "contrast_std",
        "blur_laplacian_var",
        "edge_density",
        "colorfulness",
        "motion_mean",
        "motion_max",
    ):
        assert np.isfinite(recomputed[column])
        assert recomputed[column] == pytest.approx(row[column], rel=1e-6, abs=1e-8)


def test_metric_agreement_reports_mismatches():
    saved = {
        "accuracy": 1.0,
        "balanced_accuracy": 1.0,
        "precision_macro": 1.0,
        "recall_macro": 1.0,
        "f1_macro": 1.0,
        "precision_weighted": 1.0,
        "recall_weighted": 1.0,
        "f1_weighted": 1.0,
        "false_positive_rate": 0.0,
        "false_negative_rate": 0.0,
        "confusion_matrix": [[1, 0], [0, 1]],
    }
    computed = {**saved, "confusion_matrix": [[1, 0], [0, 1]]}
    ok, mismatches = metric_agreement(saved, computed)
    assert ok is True
    assert mismatches == []

    computed["accuracy"] = 0.5
    computed["confusion_matrix"] = [[0, 1], [1, 0]]
    ok, mismatches = metric_agreement(saved, computed)
    assert ok is False
    assert set(mismatches) == {"accuracy", "confusion_matrix"}


@pytest.mark.skipif(not PHASE6_REPORT_MD.exists(), reason="Phase 6 report has not been written")
def test_phase6_report_contains_required_sections():
    text = PHASE6_REPORT_MD.read_text(encoding="utf-8")
    for heading in (
        "# Phase 6",
        "## 1. Guardrails and integrity",
        "## 2. Data analysed",
        "## 4. Error counts and score proximity",
        "## 5. Errors cluster by recording group",
        "## 6. Mixed-label groups have much higher error rates",
        "## 7. Feature-space behaviour",
        "## 9. Local review artifacts",
        "## 11. Recommended next step",
    ):
        assert heading in text
    assert "Current test result:" in text
    assert "passed" in text
