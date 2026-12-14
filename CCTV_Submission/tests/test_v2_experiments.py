from __future__ import annotations

import json

import numpy as np

from src.v2 import experiments as v2experiments


def test_group_robust_specs_use_best_base_without_touching_project_specs(tmp_path, monkeypatch):
    monkeypatch.setattr(v2experiments, "SPECS_DIR", tmp_path)
    v2experiments.ensure_specs()
    names = v2experiments.add_group_robust_specs("B0")
    assert names == ["E4_B0_gb", "E4_B0_gd"]
    saved = json.loads((tmp_path / "specs.json").read_text(encoding="utf-8"))
    assert saved["E4_B0_gb"]["weighting"] == "group_balanced"
    assert saved["E4_B0_gd"]["weighting"] == "groupdro"
    assert saved["E4_B0_gd"]["base_experiment"] == "B0"
