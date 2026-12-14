from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms
from torchvision.models import video

from src import accuracy_runner as ar
from src.config import IMAGENET_MEAN, IMAGENET_STD, PROJECT_ROOT
from src.v2 import data as v2data
from src.v2.lit_train import get_literature_spec, save_literature_spec
from src.v2.paths import FEATURES_DIR, RESULTS_DIR

FAILURE_LOG = RESULTS_DIR / "logs" / "R_feature_failures.jsonl"


def sha256_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def _output_path(prefix: str, config: dict) -> Path:
    return FEATURES_DIR / f"{prefix}_{sha256_json(config)[:16]}.npz"


def _log_failure(kind: str, error: BaseException) -> None:
    FAILURE_LOG.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "kind": kind,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "error_type": type(error).__name__,
        "error": str(error),
    }
    with FAILURE_LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    print(f"FEATURE_FAILURE {kind}: {type(error).__name__}: {error}", flush=True)


def _save(prefix: str, config: dict, X: np.ndarray, pool: dict) -> Path:
    path = _output_path(prefix, config)
    if path.exists():
        print(f"FEATURE_CACHED={path}", flush=True)
        return path
    if not np.isfinite(X).all():
        raise ValueError("features contain non-finite values")
    if float(X.std()) == 0.0:
        raise ValueError("features are constant")
    v2data.save_features(path.stem, X, pool["y"], pool["groups"], pool["paths"], config)
    print(f"FEATURE_SAVED={path}", flush=True)
    return path


def _register(exp: str, key: str, path: Path) -> None:
    spec = get_literature_spec(exp)
    spec[key] = path.name
    save_literature_spec(exp, spec)


def _image_transform(size: int, mean=None, std=None) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean or IMAGENET_MEAN, std=std or IMAGENET_STD),
        ]
    )


def _iter_tensors(images: list[Image.Image], transform, device: torch.device, batch_size: int):
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            chunk = [transform(image) for image in images[start : start + batch_size]]
            yield torch.stack(chunk).to(device, non_blocking=True)


def _progress(kind: str, index: int, total: int, started: float) -> None:
    if (index + 1) % 50 == 0 or index + 1 == total:
        print(f"  {kind} {index + 1}/{total} elapsed={time.perf_counter() - started:.1f}s", flush=True)


def extract_inception(device: torch.device) -> Path | None:
    config = {
        "kind": "inceptionv3_32f_v1",
        "model": "torchvision.inception_v3",
        "weights": "IMAGENET1K_V1",
        "frames": 32,
        "input_size": 299,
        "normalization": [0.5, 0.5, 0.5],
        "feature_dim": 2048,
        "device": str(device),
    }
    output = _output_path("inceptionv3_32f", config)
    if output.exists():
        print(f"FEATURE_CACHED={output}", flush=True)
        _register("R2", "feature", output)
        return output
    try:
        weights = models.Inception_V3_Weights.IMAGENET1K_V1
        model = models.inception_v3(weights=weights, aux_logits=True).to(device).eval()
        model.aux_logits = False
        model.fc = nn.Identity()
        pool = v2data.load_pool()
        transform = _image_transform(299, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        X = np.zeros((len(pool["paths"]), 32, 2048), dtype=np.float32)
        failures = []
        started = time.perf_counter()
        with torch.inference_mode():
            for index, path in enumerate(pool["paths"]):
                try:
                    frames = ar.decode_uniform_frames(PROJECT_ROOT / str(path), 32)
                    images = [Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("RGB") for frame in frames]
                    chunks = [model(tensor).cpu().numpy() for tensor in _iter_tensors(images, transform, device, 32)]
                    X[index] = np.concatenate(chunks).reshape(32, 2048)
                except Exception as exc:
                    failures.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
                _progress("inception", index, len(pool["paths"]), started)
        config["failures"] = failures
        path = _save("inceptionv3_32f", config, X, pool)
        _register("R2", "feature", path)
        return path
    except Exception as exc:
        _log_failure("R2_inceptionv3", exc)
        return None


def extract_r2plus1d(device: torch.device) -> Path | None:
    config = {
        "kind": "r2plus1d_16f_v1",
        "model": "torchvision.models.video.r2plus1d_18",
        "weights": "KINETICS400_V1",
        "frames": 16,
        "clip_size": 112,
        "normalization": "imagenet",
        "feature_dim": 512,
        "device": str(device),
    }
    output = _output_path("r2plus1d_16f", config)
    if output.exists():
        print(f"FEATURE_CACHED={output}", flush=True)
        _register("R5", "feature", output)
        return output
    try:
        weights = video.R2Plus1D_18_Weights.KINETICS400_V1
        model = video.r2plus1d_18(weights=weights).to(device).eval()
        model.fc = nn.Identity()
        pool = v2data.load_pool()
        mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1, 1)
        X = np.zeros((len(pool["paths"]), 1, 512), dtype=np.float32)
        failures = []
        started = time.perf_counter()
        with torch.inference_mode():
            for index, path in enumerate(pool["paths"]):
                try:
                    frames = ar.decode_uniform_frames(PROJECT_ROOT / str(path), 16)
                    stack = np.stack([cv2.resize(frame, (112, 112), interpolation=cv2.INTER_AREA) for frame in frames])
                    clip = torch.from_numpy(stack).permute(3, 0, 1, 2).float().div_(255.0).unsqueeze(0).to(device)
                    clip = (clip - mean) / std
                    X[index, 0] = model(clip).cpu().numpy().reshape(-1)
                except Exception as exc:
                    failures.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
                _progress("r2plus1d", index, len(pool["paths"]), started)
        config["failures"] = failures
        path = _save("r2plus1d_16f", config, X, pool)
        _register("R5", "feature", path)
        return path
    except Exception as exc:
        _log_failure("R5_r2plus1d", exc)
        return None


def extract_mobilenet(device: torch.device) -> Path | None:
    config = {
        "kind": "mobilenetv3_32f_v2",
        "model": "torchvision.mobilenet_v3_large",
        "feature_layer": "classifier_identity",
        "weights": "IMAGENET1K_V1",
        "frames": 32,
        "input_size": 224,
        "normalization": "imagenet",
        "feature_dim": 960,
        "device": str(device),
    }
    output = _output_path("mobilenetv3_32f", config)
    if output.exists():
        print(f"FEATURE_CACHED={output}", flush=True)
        _register("R6", "feature", output)
        return output
    try:
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1).to(device).eval()
        model.classifier = nn.Identity()
        pool = v2data.load_pool()
        transform = _image_transform(224)
        X = np.zeros((len(pool["paths"]), 32, 960), dtype=np.float32)
        failures = []
        started = time.perf_counter()
        with torch.inference_mode():
            for index, path in enumerate(pool["paths"]):
                try:
                    frames = ar.decode_uniform_frames(PROJECT_ROOT / str(path), 32)
                    images = [Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("RGB") for frame in frames]
                    chunks = [model(tensor).cpu().numpy() for tensor in _iter_tensors(images, transform, device, 32)]
                    X[index] = np.concatenate(chunks).reshape(32, 960)
                except Exception as exc:
                    failures.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
                _progress("mobilenet", index, len(pool["paths"]), started)
        config["failures"] = failures
        path = _save("mobilenetv3_32f", config, X, pool)
        _register("R6", "feature", path)
        return path
    except Exception as exc:
        _log_failure("R6_mobilenetv3", exc)
        return None


def _motion_step(previous_gray, gray):
    if previous_gray is None:
        zeros = np.zeros_like(gray, dtype=np.uint8)
        return zeros, zeros, zeros, np.zeros(6, dtype=np.float32)
    flow = cv2.calcOpticalFlowFarneback(previous_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    flow_x, flow_y = cv2.split(flow)
    magnitude = cv2.cartToPolar(flow_x, flow_y, angleInDegrees=False)[0]
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(sobel_x, sobel_y)
    angle = cv2.phase(sobel_x, sobel_y, angleInDegrees=False)
    flow_x_image = np.clip(np.tanh(flow_x / 16.0) * 127.5 + 127.5, 0, 255).astype(np.uint8)
    flow_y_image = np.clip(np.tanh(flow_y / 16.0) * 127.5 + 127.5, 0, 255).astype(np.uint8)
    gradient_image = np.clip(gradient / 2.0, 0, 255).astype(np.uint8)
    summary = np.asarray(
        [
            float(magnitude.mean()) / 16.0,
            float(magnitude.std()) / 16.0,
            float(gradient.mean()) / 255.0,
            float(gradient.std()) / 255.0,
            float(np.sin(angle).mean()),
            float(np.cos(angle).mean()),
        ],
        dtype=np.float32,
    )
    return flow_x_image, flow_y_image, gradient_image, summary


def extract_motion(device: torch.device) -> Path | None:
    config = {
        "kind": "motion_resnet50_farneback_v1",
        "flow": "cv2.calcOpticalFlowFarneback",
        "flow_size": [160, 120],
        "cnn": "torchvision.resnet50 IMAGENET1K_V1",
        "frames": 32,
        "channels": ["flow_x", "flow_y", "gradient_magnitude"],
        "summary": ["flow_mag_mean", "flow_mag_std", "grad_mag_mean", "grad_mag_std", "grad_sin_mean", "grad_cos_mean"],
        "cnn_dim": 2048,
        "motion_dim": 2054,
        "normalization": "imagenet",
        "device": str(device),
    }
    output = _output_path("motion_resnet50_farneback", config)
    if output.exists():
        print(f"FEATURE_CACHED={output}", flush=True)
        _register("R3", "motion_feature", output)
        return output
    try:
        backbone, _ = ar.build_backbone("resnet50", device)
        backbone.eval()
        pool = v2data.load_pool()
        transform = _image_transform(224)
        X = np.zeros((len(pool["paths"]), 32, 2054), dtype=np.float32)
        failures = []
        started = time.perf_counter()
        with torch.inference_mode():
            for index, path in enumerate(pool["paths"]):
                try:
                    frames = ar.decode_uniform_frames(PROJECT_ROOT / str(path), 32)
                    resized = [cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA) for frame in frames]
                    grays = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in resized]
                    images = []
                    summaries = []
                    previous = None
                    for gray in grays:
                        fx, fy, grad, summary = _motion_step(previous, gray)
                        composite = np.stack([fx, fy, grad], axis=-1)
                        composite = cv2.resize(composite, (224, 224), interpolation=cv2.INTER_LINEAR)
                        images.append(Image.fromarray(composite).convert("RGB"))
                        summaries.append(summary)
                        previous = gray
                    chunks = [backbone(tensor).cpu().numpy() for tensor in _iter_tensors(images, transform, device, 32)]
                    cnn_features = np.concatenate(chunks).reshape(32, 2048)
                    X[index] = np.concatenate([cnn_features, np.stack(summaries)], axis=1)
                except Exception as exc:
                    failures.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
                _progress("motion", index, len(pool["paths"]), started)
        config["failures"] = failures
        path = _save("motion_resnet50_farneback", config, X, pool)
        _register("R3", "motion_feature", path)
        return path
    except Exception as exc:
        _log_failure("R3_motion", exc)
        return None


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True, choices=["inception", "r2plus1d", "mobilenet", "motion", "all"])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    device = torch.device(f"cuda:{torch.cuda.current_device()}" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    print(f"DEVICE={device} cuda_available={torch.cuda.is_available()}", flush=True)
    kinds = ["inception", "r2plus1d", "mobilenet", "motion"] if args.kind == "all" else [args.kind]
    functions = {
        "inception": extract_inception,
        "r2plus1d": extract_r2plus1d,
        "mobilenet": extract_mobilenet,
        "motion": extract_motion,
    }
    for kind in kinds:
        print(f"FEATURE_START {kind}", flush=True)
        functions[kind](device)


if __name__ == "__main__":
    main()
