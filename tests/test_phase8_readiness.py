import json
from pathlib import Path

import pytest

from src.config import (
    PHASE7_BASELINE_ARTIFACTS_JSON,
    PHASE7_COMPARISON_JSON,
    PHASE8_READINESS_JSON,
    PHASE8_READINESS_REPORT_MD,
    TEST_EVALUATION_JSON,
)
from src.demo import DEMO_WARNING, SCORE_EXPLANATION, sha256_file
from src.phase8_readiness import read_text_auto, verify

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_readiness_verification_passes_all_checks():
    payload = verify()
    assert payload["status"] == "ready"
    assert payload["all_passed"] is True
    assert payload["n_checks"] == len(payload["checks"])
    assert payload["n_checks"] >= 55
    assert all(item["passed"] for item in payload["checks"])


def test_readiness_preserves_frozen_model_and_frozen_test_result():
    payload = verify()
    model = payload["official_model"]
    frozen = load_json(TEST_EVALUATION_JSON)

    assert model["selected_candidate"] == "linsvc_c0.0001"
    assert model["test_set_locked"] is True
    assert model["test_evaluated_once"] is True
    assert model["validation_metrics"]["accuracy"] == pytest.approx(0.7807017544)
    assert model["validation_metrics"]["f1_macro"] == pytest.approx(0.7805497805)
    assert model["test_metrics_frozen"] == frozen["test_metrics"]
    assert frozen["model_retrained"] is False
    assert frozen["hyperparameters_tuned_on_test"] is False
    assert frozen["test_set_used_for_training_or_selection"] == 0


def test_readiness_reports_phase7_as_not_supported():
    payload = verify()
    comparison = load_json(PHASE7_COMPARISON_JSON)
    phase7 = payload["phase7"]

    assert phase7["status"] == "not_supported"
    assert phase7["adopted"] is False
    assert phase7["test_data_used"] is False
    assert phase7["baseline_macro_f1"] == comparison["baseline"]["metrics"]["f1_macro"]
    assert phase7["experiment_macro_f1"] == comparison["experiment"]["metrics"]["f1_macro"]
    assert phase7["false_positive_fixed"] == 0
    assert phase7["false_positive_introduced"] == 2
    assert phase7["false_negative_fixed"] == 0
    assert phase7["false_negative_introduced"] == 2
    assert phase7["net_correct_change"] == -4


def test_phase4_and_phase5_artifacts_are_unchanged():
    snapshot = load_json(PHASE7_BASELINE_ARTIFACTS_JSON)
    payload = load_json(PHASE8_READINESS_JSON) if PHASE8_READINESS_JSON.exists() else None

    for relative_path, record in snapshot["artifacts"].items():
        path = PROJECT_ROOT / Path(relative_path)
        assert path.exists(), relative_path
        assert sha256_file(path) == record["sha256"], relative_path
        if payload is not None:
            assert payload["artifact_hashes"][relative_path] == record["sha256"]


def test_demo_contract_is_safe_and_non_probabilistic():
    payload = verify()
    demo = payload["demo"]

    assert demo["warning"] == DEMO_WARNING
    assert "not proof of theft" in demo["warning"]
    assert demo["score_explanation"] == SCORE_EXPLANATION
    assert "not a calibrated probability" in demo["score_explanation"]
    assert demo["smoke_is_probability"] is False
    assert demo["smoke_labels_used"] is False
    assert demo["smoke_frames_used"] == 8
    assert demo["smoke_video"].endswith(".mp4")
    assert (PROJECT_ROOT / demo["smoke_video"]).exists()


def test_report_and_json_are_consistent_and_disclose_limits():
    payload = load_json(PHASE8_READINESS_JSON)
    report = PHASE8_READINESS_REPORT_MD.read_text(encoding="utf-8")

    assert payload["status"] == "ready"
    assert payload["all_passed"] is True
    assert f"All **{payload['n_checks']}** Phase 8 readiness checks passed." in report
    assert payload["official_model"]["pipeline_sha256"] in report
    assert "not recomputed" in report
    assert "Do not run the Phase 5 test evaluation again." in report
    assert "not proof of theft" in report
    assert "not calibrated" in report
    assert "Local demonstration" in report
    assert "Full test-suite record:" in report


def test_phase8_outputs_and_demo_files_exist():
    assert PHASE8_READINESS_JSON.exists()
    assert PHASE8_READINESS_REPORT_MD.exists()
    assert (PROJECT_ROOT / "src" / "demo.py").exists()
    assert (PROJECT_ROOT / "src" / "demo_app.py").exists()
    assert (PROJECT_ROOT / "src" / "phase8_readiness.py").exists()


def test_read_text_auto_handles_powershell_utf16_output(tmp_path):
    path = tmp_path / 'pytest.txt'
    path.write_bytes('49 passed, 1 warning in 9.48s\n'.encode('utf-16'))
    assert read_text_auto(path).startswith('49 passed')
