from __future__ import annotations

import json

import joblib
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from src.config import (
    MODEL_PIPELINE,
    TEST_EVALUATION_JSON,
    TEST_PREDICTIONS_CSV,
)
from src.evaluate import verify_integrity
from src.train import compute_metrics


@pytest.fixture(scope="session")
def context():
    return verify_integrity()


def test_evaluation_integrity_checks_pass(context):
    integrity = context["integrity"]
    assert integrity["all_passed"] is True
    assert integrity["n_checks"] == len(integrity["checks"])
    assert all(item["passed"] for item in integrity["checks"])
    assert context["metadata"]["selected_candidate"] == "linsvc_c0.0001"
    assert float(context["metadata"]["hyperparameters"]["C"]) == 0.0001


def test_test_split_was_not_used_before_evaluation(context):
    metadata = context["metadata"]
    check = context["data"]["check"]
    scaler = context["pipeline"].named_steps["scaler"]

    assert metadata["test_set_used_for_selection"] is False
    assert metadata["selection_used_validation_only"] is True
    assert metadata["test_metrics_computed"] is False
    assert check["test_rows_used_for_training_or_selection"] == 0
    assert scaler.n_samples_seen_ == check["split_counts"]["train"]
    assert check["split_counts"] == {"train": 562, "validation": 114, "test": 118}
    assert check["path_overlap"] == {
        "train_vs_validation": 0,
        "train_vs_test": 0,
        "validation_vs_test": 0,
    }
    assert check["group_overlap"] == {
        "train_vs_validation": 0,
        "train_vs_test": 0,
        "validation_vs_test": 0,
    }


@pytest.mark.skipif(
    not TEST_EVALUATION_JSON.exists(), reason="final test evaluation has not been run"
)
def test_saved_test_evaluation_is_consistent():
    evaluation = json.loads(TEST_EVALUATION_JSON.read_text(encoding="utf-8"))
    predictions = pd.read_csv(TEST_PREDICTIONS_CSV)

    assert len(predictions) == 118
    assert predictions["true_label"].value_counts().to_dict() == {
        "Shoplifting": 64,
        "Normal": 54,
    }
    assert evaluation["test_set"]["n_videos"] == 118
    assert evaluation["test_set"]["class_counts"] == {
        "Normal": 54,
        "Shoplifting": 64,
    }
    assert evaluation["model_retrained"] is False
    assert evaluation["decision_threshold_changed"] is False
    assert evaluation["hyperparameters_tuned_on_test"] is False
    assert evaluation["test_set_used_for_training_or_selection"] is False

    recomputed = compute_metrics(
        predictions["true_label"].to_numpy(),
        predictions["predicted_label"].to_numpy(),
    )
    saved = evaluation["test_metrics"]
    for key in (
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "false_positive_rate",
        "false_negative_rate",
    ):
        assert recomputed[key] == pytest.approx(saved[key])
    assert recomputed["confusion_matrix"] == saved["confusion_matrix"]


@pytest.mark.skipif(
    not TEST_PREDICTIONS_CSV.exists(), reason="final test evaluation has not been run"
)
def test_saved_test_predictions_match_saved_model(context):
    predictions = pd.read_csv(TEST_PREDICTIONS_CSV)
    pipeline = joblib.load(MODEL_PIPELINE)
    data = context["data"]
    test_indices = data["indices"]["test"]

    expected_predictions = pipeline.predict(data["X"][test_indices])
    expected_scores = pipeline.decision_function(data["X"][test_indices])

    assert list(predictions["video_path"]) == list(data["paths"][test_indices])
    assert_array_equal(predictions["predicted_label"].to_numpy(), expected_predictions)
    assert_allclose(
        predictions["decision_score"].to_numpy(),
        expected_scores,
        rtol=1e-6,
        atol=1e-8,
    )
