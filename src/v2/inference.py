from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from src import accuracy_runner as ar
from src.config import IMAGENET_MEAN, IMAGENET_STD, PROJECT_ROOT
from src.v2 import data as v2data
from src.v2 import model as v2model
from src.v2 import metrics as v2metrics
from src.v2.paths import BEST_JSON, FEATURES_DIR, RESULTS_DIR


@lru_cache(maxsize=1)
def load_pipeline() -> dict:
    if not BEST_JSON.exists():
        raise FileNotFoundError("No v2 best pipeline artifact exists yet")
    payload = __import__("json").loads(BEST_JSON.read_text(encoding="utf-8"))
    checkpoint = torch.load(payload["checkpoint"], map_location="cpu", weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = v2model.build_model(int(checkpoint["input_dim"]), 42, device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return {"payload": payload, "checkpoint": checkpoint, "model": model, "device": device}


def _feature_name(pipeline: dict) -> str:
    return Path(pipeline["payload"]["feature_path"]).name


def _resnet_features(video_path: Path, frames: int, device: torch.device) -> np.ndarray:
    model, _ = ar.build_backbone("resnet50", device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    frames_array = ar.decode_uniform_frames(video_path, frames)
    return ar.extract_from_frames(frames_array, model, device, mean, std, batch_size=64).astype(np.float32)[None, ...]


def _videomae_features(video_path: Path, device: torch.device) -> np.ndarray:
    import yaml
    from features.videomae_extractor import VideoMAEFeatureExtractor

    settings = yaml.safe_load((PROJECT_ROOT / "configs" / "videomae.yaml").read_text(encoding="utf-8"))["model"]
    settings["cache_dir"] = "experiments/v2/features/videomae_cache"
    settings["device"] = str(device)
    settings["use_float16"] = bool(device.type == "cuda")
    settings["batch_size"] = 4
    extractor = VideoMAEFeatureExtractor(settings, PROJECT_ROOT)
    result = extractor.extract(str(video_path), 4)
    return np.asarray(result["clips"], dtype=np.float32)[None, ...]


def _clip_features(video_path: Path, device: torch.device, person: bool) -> np.ndarray:
    from transformers import CLIPModel, CLIPProcessor

    model_name = "openai/clip-vit-base-patch16"
    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_name)
    frames = ar.decode_uniform_frames(video_path, 16)
    if person:
        from ultralytics import YOLO
        detector = YOLO(str(PROJECT_ROOT / "yolov8n.pt"))
        crops = []
        for frame in frames:
            results = detector(frame, classes=[0], conf=0.25, verbose=False)
            boxes = results[0].boxes.xyxy.cpu().numpy() if len(results) and results[0].boxes is not None else np.zeros((0, 4))
            if len(boxes):
                x1, y1, x2, y2 = boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()
                height, width = frame.shape[:2]
                x1 = max(0, int(x1 - 0.15 * (x2 - x1)))
                y1 = max(0, int(y1 - 0.15 * (y2 - y1)))
                x2 = min(width, int(x2 + 0.15 * (x2 - x1)))
                y2 = min(height, int(y2 + 0.15 * (y2 - y1)))
                crop = frame[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else frame
            else:
                crop = frame
            crops.append(cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR))
        frames = np.stack(crops)
    images = [Image.fromarray(np.asarray(frame, dtype=np.uint8)) for frame in frames]
    with torch.inference_mode():
        batch = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        features = model.get_image_features(pixel_values=batch)
        features = torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy()
    return features.astype(np.float32)[None, ...]


def extract_video_features(video_path: Path, pipeline: dict) -> np.ndarray:
    name = _feature_name(pipeline)
    device = pipeline["device"]
    if name.startswith("resnet50"):
        frames = int(pipeline["checkpoint"].get("config", {}).get("frames", 32))
        return _resnet_features(video_path, frames, device)
    if name.startswith("videomae"):
        return _videomae_features(video_path, device)
    if name.startswith("person"):
        return _clip_features(video_path, device, person=True)
    if name.startswith("clip"):
        return _clip_features(video_path, device, person=False)
    raise ValueError(f"Unsupported v2 feature file: {name}")


def predict_video_v2(video_path: Path, pipeline: dict) -> tuple[float, str]:
    X, mask = v2data.transform_features(extract_video_features(video_path, pipeline), pipeline["checkpoint"].get("transform", "raw"))
    lengths = mask.sum(axis=1).astype(np.int64)
    mean = np.asarray(pipeline["checkpoint"]["scaler_mean"], dtype=np.float32)
    scale = np.asarray(pipeline["checkpoint"]["scaler_scale"], dtype=np.float32)
    from src.v2 import model as v2model_module
    scaled = v2model_module.scale_sequences(X, lengths, mean, scale)
    probabilities, _ = v2model_module.predict_model(pipeline["model"], scaled, lengths, np.arange(len(X)), pipeline["device"])
    positive = float(v2metrics.positive_probabilities(probabilities)[0])
    threshold = float(pipeline["payload"]["threshold"])
    label = "Shoplifting" if positive >= threshold else "Normal"
    return positive, label
