from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.svm import LinearSVC

from src.config import (
    CLASS_NAMES,
    FEATURES_NPZ,
    LABELS_CSV,
    MODEL_METADATA,
    MODEL_PIPELINE,
    PHASE7_BASELINE_ARTIFACTS_JSON,
    PHASE7_BOOTSTRAP_CSV,
    PHASE7_COMPARISON_CSV,
    PHASE7_COMPARISON_JSON,
    PHASE7_CONFUSION_PNG,
    PHASE7_FEATURE_DIM,
    PHASE7_PLAN_MD,
    PHASE7_PREDICTIONS_CSV,
    PHASE7_REPORT_MD,
    PHASE7_TEMPORAL_FEATURES_NPZ,
    PHASE7_TEMPORAL_MANIFEST,
    PROJECT_ROOT,
    SPLITS_JSON,
    TEST_EVALUATION_JSON,
    TEST_PREDICTIONS_CSV,
    relative_posix,
)
from src.phase7_experiment import build_experiment_pipeline
from src.train import (
    compute_metrics,
    load_authoritative_data,
    read_json,
    sha256_file,
)


def load_temporal_arrays() -> dict:
    with np.load(PHASE7_TEMPORAL_FEATURES_NPZ, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def test_phase7_baseline_artifacts_are_unchanged():
    snapshot = read_json(PHASE7_BASELINE_ARTIFACTS_JSON)
    assert snapshot["all_passed"] is True
    assert snapshot["checks"]

    for relative_path, record in snapshot["artifacts"].items():
        current = sha256_file(PROJECT_ROOT / Path(relative_path))
        assert current == record["sha256"], relative_path

    metadata = read_json(MODEL_METADATA)
    test_evaluation = read_json(TEST_EVALUATION_JSON)
    model_hash = sha256_file(MODEL_PIPELINE)
    assert model_hash == metadata["pipeline_sha256"]
    assert model_hash == test_evaluation["integrity"]["model_pipeline_sha256"]
    assert sha256_file(FEATURES_NPZ) == metadata["feature"]["features_sha256"]
    assert sha256_file(LABELS_CSV) == metadata["labels_sha256"]
    assert sha256_file(SPLITS_JSON) == test_evaluation["integrity"]["splits_sha256"]
    assert sha256_file(TEST_PREDICTIONS_CSV) == snapshot["artifacts"][
        relative_posix(TEST_PREDICTIONS_CSV)
    ]["sha256"]


def test_temporal_cache_contains_only_train_and_validation_rows():
    data = load_authoritative_data()
    arrays = load_temporal_arrays()
    expected_indices = np.concatenate(
        [data["indices"]["train"], data["indices"]["validation"]]
    )
    expected_paths = data["paths"][expected_indices]
    expected_y = data["y"][expected_indices]
    expected_groups = data["groups"][expected_indices]
    expected_splits = data["splits"][expected_indices]

    assert np.array_equal(arrays["video_paths"].astype(str), expected_paths)
    assert np.array_equal(arrays["y"].astype(str), expected_y)
    assert np.array_equal(arrays["groups"].astype(str), expected_groups)
    assert np.array_equal(arrays["splits"].astype(str), expected_splits)
    assert set(arrays["splits"].astype(str)) == {"train", "validation"}
    assert set(expected_paths).isdisjoint(set(data["test"]["paths"]))

    max_features = arrays["max_features"].astype(np.float32)
    mean_features = arrays["mean_features"].astype(np.float32)
    std_features = arrays["std_features"].astype(np.float32)
    baseline_features = data["X"][expected_indices]
    experiment_features = np.concatenate(
        [baseline_features, max_features], axis=1
    )

    assert max_features.shape == (len(expected_paths), 512)
    assert experiment_features.shape == (len(expected_paths), PHASE7_FEATURE_DIM)
    assert experiment_features.dtype == np.float32
    assert np.isfinite(max_features).all()
    assert np.array_equal(arrays["frames_used"], np.full(len(expected_paths), 8))
    assert arrays["frame_indices"].shape == (len(expected_paths), 8)
    np.testing.assert_allclose(mean_features, baseline_features[:, :512], atol=1e-6)
    np.testing.assert_allclose(std_features, baseline_features[:, 512:], atol=1e-6)

    manifest = read_json(PHASE7_TEMPORAL_MANIFEST)
    assert manifest["test_rows_included"] == 0
    assert manifest["test_predictions_computed"] is False
    assert manifest["test_metrics_computed"] is False
    assert manifest["n_videos"] == len(expected_paths)
    assert manifest["split_counts"] == {"train": 562, "validation": 114, "test": 0}
    assert manifest["config"]["pooling"].startswith("per-dimension temporal maximum")
    assert manifest["config_hash"] == str(arrays["config_hash"].item())


def test_experiment_pipeline_fits_on_training_rows_only():
    data = load_authoritative_data()
    arrays = load_temporal_arrays()
    train_mask = arrays["splits"].astype(str) == "train"
    validation_mask = arrays["splits"].astype(str) == "validation"
    X_train = np.concatenate(
        [data["train"]["X"], arrays["max_features"][train_mask]], axis=1
    )
    X_validation = np.concatenate(
        [data["validation"]["X"], arrays["max_features"][validation_mask]], axis=1
    )

    pipeline = build_experiment_pipeline()
    pipeline.fit(X_train, data["train"]["y"])
    scaler = pipeline.named_steps["scaler"]
    classifier = pipeline.named_steps["classifier"]

    assert scaler.n_samples_seen_ == len(data["train"]["y"]) == 562
    assert scaler.mean_.shape[0] == PHASE7_FEATURE_DIM
    assert isinstance(classifier, LinearSVC)
    assert classifier.C == 0.0001
    assert classifier.class_weight is None

    predictions = pipeline.predict(X_validation)
    metrics = compute_metrics(data["validation"]["y"], predictions)
    comparison = read_json(PHASE7_COMPARISON_JSON)
    saved = comparison["experiment"]["metrics"]

    for key in (
        "accuracy",
        "balanced_accuracy",
        "f1_macro",
        "false_positive_rate",
        "false_negative_rate",
    ):
        assert np.isclose(metrics[key], saved[key], atol=1e-12)
    assert metrics["confusion_matrix"] == saved["confusion_matrix"]
    assert np.array_equal(predictions, (
        pd.read_csv(PHASE7_PREDICTIONS_CSV)["experiment_predicted_label"].to_numpy()
    ))


def test_phase7_outputs_are_validation_only_and_consistent():
    comparison = read_json(PHASE7_COMPARISON_JSON)
    data = load_authoritative_data()
    predictions = pd.read_csv(PHASE7_PREDICTIONS_CSV)
    summary = pd.read_csv(PHASE7_COMPARISON_CSV)
    bootstrap = pd.read_csv(PHASE7_BOOTSTRAP_CSV)

    isolation = comparison["data_isolation"]
    assert isolation["test_rows_in_temporal_cache"] == 0
    assert isolation["test_rows_used_for_training_or_selection"] == 0
    assert isolation["test_predictions_computed"] is False
    assert isolation["test_metrics_computed"] is False
    assert isolation["test_metrics_used_for_selection"] is False
    assert isolation["split_unchanged"] is True
    assert isolation["phase5_model_unchanged"] is True
    assert isolation["temporal_rows"] == 676
    assert isolation["validation_videos"] == 114
    assert isolation["validation_groups"] == 40

    assert len(predictions) == 114
    assert predictions["source_group"].nunique() == 40
    assert set(predictions["video_path"]) == set(data["validation"]["paths"])
    assert set(predictions["video_path"]).isdisjoint(set(data["test"]["paths"]))
    assert set(predictions["true_label"]).issubset(set(CLASS_NAMES))
    assert set(predictions["baseline_predicted_label"]).issubset(set(CLASS_NAMES))
    assert set(predictions["experiment_predicted_label"]).issubset(set(CLASS_NAMES))
    assert predictions["baseline_correct"].sum() == 89
    assert predictions["experiment_correct"].sum() == 85

    assert set(summary["model"]) == {"baseline", "temporal_max"}
    assert len(summary) == 2
    baseline_row = summary.set_index("model").loc["baseline"]
    experiment_row = summary.set_index("model").loc["temporal_max"]
    for key in ("accuracy", "balanced_accuracy", "f1_macro"):
        assert np.isclose(
            baseline_row[key], comparison["baseline"]["metrics"][key], atol=1e-12
        )
        assert np.isclose(
            experiment_row[key], comparison["experiment"]["metrics"][key], atol=1e-12
        )

    deltas = comparison["deltas_experiment_minus_baseline"]
    assert np.isclose(
        deltas["f1_macro"],
        comparison["experiment"]["metrics"]["f1_macro"]
        - comparison["baseline"]["metrics"]["f1_macro"],
        atol=1e-12,
    )
    assert comparison["bootstrap"]["valid_replicates"] == 2000
    assert set(bootstrap["metric"]) == {
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "false_positive_rate",
        "false_negative_rate",
    }
    assert (bootstrap["ci_lower"] <= bootstrap["ci_upper"]).all()

    changes = comparison["error_changes"]
    assert changes["baseline_false_positive"] == comparison["baseline"]["metrics"]["false_positive"]
    assert changes["baseline_false_negative"] == comparison["baseline"]["metrics"]["false_negative"]
    assert changes["experiment_false_positive"] == comparison["experiment"]["metrics"]["false_positive"]
    assert changes["experiment_false_negative"] == comparison["experiment"]["metrics"]["false_negative"]
    assert changes["correct_to_correct"] + changes["correct_to_error"] == 89
    assert changes["error_to_error"] + changes["error_to_correct"] == 25
    assert changes["net_correct_change"] == -4

    decision = comparison["decision"]
    assert decision["status"] in {"supported", "inconclusive", "not_supported"}
    assert decision["test_data_used"] is False
    assert decision["status"] == "not_supported"
    assert "test_metrics" not in comparison

    report = PHASE7_REPORT_MD.read_text(encoding="utf-8")
    for heading in (
        "## Decision summary",
        "## Phase 6 finding addressed",
        "## Pre-registered hypothesis",
        "## Artifact integrity",
        "## Data isolation",
        "## Validation comparison",
        "## Per-class validation metrics",
        "## FP/FN trade-off",
        "## Uncertainty",
        "## Limitations",
    ):
        assert heading in report
    assert "0.7373" not in report
    assert "0.7341" not in report
    assert "Test predictions or metrics computed: **False**" in report
    assert PHASE7_CONFUSION_PNG.exists()
    assert PHASE7_PLAN_MD.exists()
    assert "temporal maximum" in PHASE7_PLAN_MD.read_text(encoding="utf-8")
