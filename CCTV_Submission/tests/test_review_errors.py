from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd
import pytest

from src.config import TEST_ERROR_CSV, VALIDATION_ERROR_CSV
from src.review_errors import load_errors, run_review, video_relative


@pytest.mark.skipif(
    not VALIDATION_ERROR_CSV.exists() or not TEST_ERROR_CSV.exists(),
    reason="Phase 6 has not been run",
)
def test_load_all_errors():
    errors = load_errors("all", "all")
    assert len(errors) == 56
    assert errors["error_id"].is_unique
    assert errors["error_type"].value_counts().to_dict() == {
        "false_positive": 26,
        "false_negative": 30,
    }
    assert load_errors("validation", "fp")["error_type"].eq("false_positive").all()
    assert load_errors("test", "false_negative")["error_type"].eq("false_negative").all()


@pytest.mark.skipif(
    not VALIDATION_ERROR_CSV.exists() or not TEST_ERROR_CSV.exists(),
    reason="Phase 6 has not been run",
)
def test_review_gallery_is_local_and_complete(tmp_path):
    output_dir = tmp_path / "error_review"
    manifest = run_review(
        split="validation",
        error_type="false_positive",
        n_frames=2,
        output_dir=output_dir,
        limit=1,
    )

    assert len(manifest) == 1
    row = manifest.iloc[0]
    assert row["split"] == "validation"
    assert row["error_type"] == "false_positive"
    assert row["contact_sheet"] == f"validation/{row['error_id']}_contact.jpg"
    assert row["local_video_link"].endswith(Path(row["video_path"]).name)

    contact_path = output_dir / row["contact_sheet"]
    image = cv2.imread(str(contact_path))
    assert image is not None
    assert image.shape == (296, 1280, 3)
    assert image.mean() > 0

    assert (output_dir / "overview_validation.jpg").exists()
    assert (output_dir / "review_manifest.csv").exists()
    assert (output_dir / "README.md").exists()
    html = (output_dir / "index.html").read_text(encoding="utf-8")
    assert row["error_id"] in html
    assert "<video" in html
    assert "http://" not in html
    assert "https://" not in html
    saved_manifest = pd.read_csv(output_dir / "review_manifest.csv")
    assert saved_manifest.loc[0, "error_id"] == row["error_id"]


def test_video_relative_uses_local_project_path(tmp_path):
    relative = video_relative("normal/normal/main203_Trim9.mp4", tmp_path)
    assert relative.endswith("normal/normal/main203_Trim9.mp4")
    assert "/" in relative
    assert "\\" not in relative
