from __future__ import annotations

import numpy as np

from src.v2 import ensemble as v2ensemble


def _write_member(path, probabilities, threshold, temperature):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        eval_probabilities=np.asarray(probabilities, dtype=np.float32),
        eval_y=np.asarray([0, 1], dtype=np.int64),
        eval_groups=np.asarray(["a", "b"], dtype=object),
        eval_paths=np.asarray(["a.mp4", "b.mp4"], dtype=object),
        eval_indices=np.asarray([0, 1], dtype=np.int64),
        threshold=np.asarray(threshold),
        temperature=np.asarray(temperature),
    )


def test_ensemble_averages_probabilities_and_inner_thresholds(tmp_path, monkeypatch):
    models = tmp_path / "models"
    results = tmp_path / "results"
    results.mkdir()
    monkeypatch.setattr(v2ensemble, "MODELS_DIR", models)
    monkeypatch.setattr(v2ensemble, "RESULTS_DIR", results)
    monkeypatch.setattr(v2ensemble, "N_REPEATS", 1)
    monkeypatch.setattr(v2ensemble, "N_SPLITS", 1)
    monkeypatch.setattr(v2ensemble, "save_spec", lambda name, spec: None)
    _write_member(models / "m1" / "fold_0_0.npz", [[0.8, 0.2], [0.3, 0.7]], 0.60, 1.0)
    _write_member(models / "m2" / "fold_0_0.npz", [[0.6, 0.4], [0.5, 0.5]], 0.80, 2.0)
    frame, summary = v2ensemble.run_ensemble("E5_test", ["m1", "m2"])
    assert abs(float(frame["threshold"].iloc[0]) - 0.70) < 1.0e-9
    assert abs(float(frame["temperature"].iloc[0]) - 1.50) < 1.0e-9
    with np.load(models / "E5_test" / "fold_0_0.npz", allow_pickle=True) as data:
        combined = np.asarray(data["eval_probabilities"], dtype=np.float32)
    assert np.allclose(combined[:, 1], [0.30, 0.60], atol=1.0e-6)
    assert summary["nested"]["accuracy_mean"] == 0.5
