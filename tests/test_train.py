from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    CLASS_NAMES,
    FEATURE_DIM,
    LABELS_CSV,
    MODEL_METADATA,
    MODEL_PIPELINE,
    RANDOM_SEED,
    SPLITS_JSON,
    VALIDATION_PREDICTIONS_CSV,
    VALIDATION_RESULTS_JSON,
)
from src.train import (
    build_candidates,
    candidate_scores,
    compute_metrics,
    load_authoritative_data,
)


@pytest.fixture(scope="session")
def data():
    return load_authoritative_data()


def test_training_data_integrity(data):
    check = data["check"]
    assert data["X"].shape == (794, FEATURE_DIM)
    assert np.isfinite(data["X"]).all()
    assert check["n_videos"] == 794
    assert check["n_features"] == FEATURE_DIM
    assert check["split_counts"] == {"train": 562, "validation": 114, "test": 118}
    assert check["class_counts"] == {"Normal": 363, "Shoplifting": 431}
    assert set(data["y"]) == set(CLASS_NAMES)
    assert check["all_features_finite"] is True
    assert check["paths_unique"] is True
    assert check["test_set_locked"] is True
    assert check["test_rows_used_for_training_or_selection"] == 0
    assert check["features_sha256"]
    assert check["labels_sha256"]


def test_training_rows_match_authoritative_manifests(data):
    labels = pd.read_csv(LABELS_CSV)
    split_manifest = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))

    label_map = dict(zip(labels["video_path"], labels["label"]))
    expected_split_map = {}
    for split_name in ("train", "validation", "test"):
        for path in split_manifest["splits"][split_name]["videos"]:
            expected_split_map[path] = split_name

    for path, label, split_name in zip(data["paths"], data["y"], data["splits"]):
        assert label_map[path] == label
        assert expected_split_map[path] == split_name


def test_split_isolation(data):
    train_paths = set(data["train"]["paths"])
    validation_paths = set(data["validation"]["paths"])
    test_paths = set(data["test"]["paths"])
    train_groups = set(data["groups"][data["train"]["indices"]])
    validation_groups = set(data["groups"][data["validation"]["indices"]])
    test_groups = set(data["groups"][data["test"]["indices"]])

    assert not train_paths & validation_paths
    assert not train_paths & test_paths
    assert not validation_paths & test_paths
    assert not train_groups & validation_groups
    assert not train_groups & test_groups
    assert not validation_groups & test_groups
    assert len(data["train"]["indices"]) == 562
    assert len(data["validation"]["indices"]) == 114
    assert len(data["test"]["indices"]) == 118


def test_candidates_are_unfitted_scaler_pipelines():
    candidates = build_candidates(RANDOM_SEED)
    assert len(candidates) == 16
    assert len({candidate["name"] for candidate in candidates}) == len(candidates)
    for candidate in candidates:
        pipeline = candidate["pipeline"]
        assert isinstance(pipeline, Pipeline)
        assert list(pipeline.named_steps) == ["scaler", "classifier"]
        scaler = pipeline.named_steps["scaler"]
        assert isinstance(scaler, StandardScaler)
        assert not hasattr(scaler, "mean_")


def test_scaler_is_fitted_on_training_split_only(data):
    candidate = next(c for c in build_candidates(RANDOM_SEED) if c["name"] == "logreg_c0.001")
    pipeline = candidate["pipeline"]
    pipeline.fit(data["train"]["X"], data["train"]["y"])
    scaler = pipeline.named_steps["scaler"]

    assert scaler.n_samples_seen_ == len(data["train"]["indices"])
    assert_allclose(
        scaler.mean_,
        data["train"]["X"].mean(axis=0),
        rtol=1e-5,
        atol=1e-6,
    )
    assert not np.allclose(scaler.mean_, data["X"].mean(axis=0), rtol=1e-5, atol=1e-6)


def test_confusion_matrix_and_error_rate_math():
    y_true = np.array(["Normal", "Normal", "Shoplifting", "Shoplifting"])
    y_pred = np.array(["Normal", "Shoplifting", "Normal", "Shoplifting"])
    metrics = compute_metrics(y_true, y_pred)

    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["balanced_accuracy"] == pytest.approx(0.5)
    assert metrics["false_positive_rate"] == pytest.approx(0.5)
    assert metrics["false_negative_rate"] == pytest.approx(0.5)
    assert metrics["per_class"]["Normal"]["precision"] == pytest.approx(0.5)
    assert metrics["per_class"]["Shoplifting"]["recall"] == pytest.approx(0.5)


def test_prediction_consistency_after_fit(data):
    for name in ("logreg_c0.001", "linsvc_c0.0001"):
        candidate = next(c for c in build_candidates(RANDOM_SEED) if c["name"] == name)
        pipeline = candidate["pipeline"]
        pipeline.fit(data["train"]["X"], data["train"]["y"])

        first_predictions = pipeline.predict(data["validation"]["X"])
        second_predictions = pipeline.predict(data["validation"]["X"])
        first_scores = candidate_scores(
            pipeline, data["validation"]["X"], candidate["score_type"]
        )
        second_scores = candidate_scores(
            pipeline, data["validation"]["X"], candidate["score_type"]
        )

        assert_array_equal(first_predictions, second_predictions)
        assert_allclose(first_scores, second_scores, rtol=1e-6, atol=1e-8)


def test_model_serialization_round_trip(data, tmp_path):
    candidate = next(c for c in build_candidates(RANDOM_SEED) if c["name"] == "linsvc_c0.0001")
    pipeline = candidate["pipeline"]
    pipeline.fit(data["train"]["X"], data["train"]["y"])

    model_path = tmp_path / "model.joblib"
    joblib.dump(pipeline, model_path)
    loaded = joblib.load(model_path)

    assert_array_equal(
        loaded.predict(data["validation"]["X"]),
        pipeline.predict(data["validation"]["X"]),
    )
    assert_allclose(
        candidate_scores(loaded, data["validation"]["X"], candidate["score_type"]),
        candidate_scores(pipeline, data["validation"]["X"], candidate["score_type"]),
        rtol=1e-6,
        atol=1e-8,
    )


@pytest.mark.skipif(not MODEL_PIPELINE.exists(), reason="baseline model has not been trained")
def test_saved_model_matches_validation_outputs(data):
    metadata = json.loads(MODEL_METADATA.read_text(encoding="utf-8"))
    pipeline = joblib.load(MODEL_PIPELINE)
    predictions = pd.read_csv(VALIDATION_PREDICTIONS_CSV)

    expected_predictions = pipeline.predict(data["validation"]["X"])
    expected_scores = candidate_scores(
        pipeline, data["validation"]["X"], metadata["score_type"]
    )

    assert list(predictions["video_path"]) == list(data["validation"]["paths"])
    assert_array_equal(predictions["predicted_label"].to_numpy(), expected_predictions)
    assert_allclose(predictions["score"].to_numpy(), expected_scores, rtol=1e-6, atol=1e-8)
    assert metadata["selected_candidate"] == "linsvc_c0.0001"


@pytest.mark.skipif(
    not VALIDATION_RESULTS_JSON.exists(), reason="validation results have not been generated"
)
def test_saved_metadata_declares_test_set_locked():
    metadata = json.loads(MODEL_METADATA.read_text(encoding="utf-8"))
    results = json.loads(VALIDATION_RESULTS_JSON.read_text(encoding="utf-8"))

    assert metadata["test_set_locked"] is True
    assert metadata["test_set_used_for_selection"] is False
    assert metadata["test_metrics_computed"] is False
    assert metadata["selection_used_validation_only"] is True
    assert metadata["random_seed"] == RANDOM_SEED
    assert metadata["pipeline_classes"] == list(CLASS_NAMES)
    assert results["test_set_locked"] is True
    assert results["test_metrics_computed"] is False
    assert results["candidate_count"] == len(results["candidates"])
    assert all(result["metrics"]["per_class"]["Normal"]["support"] == 52 for result in results["candidates"])
