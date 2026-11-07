from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_experiment import (  # noqa: E402
    FOV_CONFIG,
    PAD_FILL_RGB,
    TARGET_SIZE,
    Letterbox,
    build_fov_transform,
)


def test_landscape_geometry_exact():
    letterbox = Letterbox()
    geometry = letterbox.geometry(640, 352)
    assert geometry == {
        "content_width": 224,
        "content_height": 123,
        "pad_left": 0,
        "pad_top": 50,
        "scale": 0.35,
    }


def test_portrait_geometry_exact():
    geometry = Letterbox().geometry(352, 640)
    assert geometry["content_width"] == 123
    assert geometry["content_height"] == 224
    assert geometry["pad_left"] == 50
    assert geometry["pad_top"] == 0


def test_square_geometry_has_no_padding():
    geometry = Letterbox().geometry(224, 224)
    assert geometry["content_width"] == 224
    assert geometry["content_height"] == 224
    assert geometry["pad_left"] == 0
    assert geometry["pad_top"] == 0


def test_letterbox_returns_rgb_canvas_with_expected_padding():
    image = Image.new("L", (640, 352), 0)
    output = Letterbox()(image)
    assert output.mode == "RGB"
    assert output.size == (TARGET_SIZE, TARGET_SIZE)
    array = np.asarray(output)
    assert tuple(int(value) for value in array[0, 0]) == PAD_FILL_RGB
    assert tuple(int(value) for value in array[-1, 0]) == PAD_FILL_RGB
    assert tuple(int(value) for value in array[TARGET_SIZE // 2, TARGET_SIZE // 2]) == (0, 0, 0)


def test_letterbox_retains_top_left_and_bottom_right_content():
    image = Image.new("RGB", (640, 352), (0, 0, 0))
    image.paste((255, 0, 0), (0, 0, 40, 40))
    image.paste((0, 0, 255), (600, 312, 640, 352))
    output = Letterbox()(image)
    geometry = Letterbox().geometry(640, 352)
    array = np.asarray(output)
    top = geometry["pad_top"]
    left = geometry["pad_left"]
    bottom = top + geometry["content_height"] - 1
    right = left + geometry["content_width"] - 1
    assert array[top, left, 0] > array[top, left, 2]
    assert array[bottom, right, 2] > array[bottom, right, 0]


def test_transform_output_is_finite_normalized_tensor_with_pad_value():
    image = Image.new("RGB", (640, 352), (0, 0, 0))
    tensor = build_fov_transform()(image)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3, TARGET_SIZE, TARGET_SIZE)
    assert tensor.dtype == torch.float32
    assert bool(torch.isfinite(tensor).all())
    expected = torch.tensor(
        [(channel / 255.0 - mean) / std for channel, mean, std in zip(
            PAD_FILL_RGB,
            FOV_CONFIG["normalisation_mean"],
            FOV_CONFIG["normalisation_std"],
        )],
        dtype=torch.float32,
    )
    assert torch.allclose(tensor[:, 0, 0], expected, atol=1e-6)
    assert torch.allclose(tensor[:, -1, 0], expected, atol=1e-6)


def test_invalid_geometry_raises():
    with pytest.raises(ValueError):
        Letterbox()(Image.new("RGB", (0, 10)))
