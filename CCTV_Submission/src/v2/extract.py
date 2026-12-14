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
from transformers import CLIPModel, CLIPProcessor

from src import accuracy_runner as ar
from src.config import PROJECT_ROOT
from src.v2 import data as v2data
from src.v2.experiments import save_spec
from src.v2.paths import FEATURES_DIR, SEED


def sha256_json(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_pool():
    return v2data.load_pool()


def _save(name_prefix: str, config: dict, X: np.ndarray, pool: dict) -> Path:
    digest = sha256_json(config)[:16]
    filename = f"{name_prefix}_{digest}.npz"
    path = v2data.save_features(filename.removesuffix(".npz"), X, pool["y"], pool["groups"], pool["paths"], {**config, "config_hash": sha256_json(config)})
    return path


def extract_videomae(device: torch.device) -> Path:
    import yaml
    from features.videomae_extractor import VideoMAEFeatureExtractor

    settings = yaml.safe_load((PROJECT_ROOT / "configs" / "videomae.yaml").read_text(encoding="utf-8"))["model"]
    settings["cache_dir"] = "experiments/v2/features/videomae_cache"
    settings["device"] = "cuda" if device.type == "cuda" else "cpu"
    settings["use_float16"] = bool(device.type == "cuda")
    settings["batch_size"] = 4
    extractor = VideoMAEFeatureExtractor(settings, PROJECT_ROOT)
    pool = load_pool()
    clips = []
    failures = []
    started = time.perf_counter()
    for index, path in enumerate(pool["paths"]):
        try:
            result = extractor.extract(str(path), 4)
            clips.append(np.asarray(result["clips"], dtype=np.float32))
        except Exception as exc:
            failures.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
            clips.append(np.zeros((4, 768), dtype=np.float32))
        if (index + 1) % 50 == 0 or index + 1 == len(pool["paths"]):
            print(f"  videomae {index + 1}/{len(pool['paths'])} elapsed={time.perf_counter() - started:.1f}s", flush=True)
    X = np.stack(clips)
    config = {
        "kind": "videomae_k4_v2",
        "model": settings["name"],
        "frames_per_clip": 4 * int(settings["frames_per_clip"]),
        "clips": 4,
        "device": str(device),
        "float16": settings["use_float16"],
        "config_hash_full": extractor.config_hash_for_k(4),
        "failures": failures,
    }
    output = _save("videomae_k4_v2", config, X, pool)
    for exp in ("E2_videomae", "E2_videomae_center"):
        from src.v2.experiments import get_spec
        spec = get_spec(exp)
        spec["feature"] = output.name
        save_spec(exp, spec)
    (FEATURES_DIR / "videomae_v2_extraction.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return output


def _clip_embeddings(frames_by_video: list[np.ndarray], model, processor, device: torch.device) -> np.ndarray:
    outputs = []
    with torch.inference_mode():
        for video_frames in frames_by_video:
            images = [Image.fromarray(np.asarray(frame, dtype=np.uint8)) for frame in video_frames]
            batch = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
            features = model.get_image_features(pixel_values=batch)
            features = torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy()
            outputs.append(features.astype(np.float32))
    return np.stack(outputs)


def _person_cache_path(video_path: str, config_hash: str) -> Path:
    return FEATURES_DIR / "yolo_cache" / f"{config_hash[:16]}_{hashlib.sha256(video_path.encode('utf-8')).hexdigest()[:16]}.npz"


def extract_clip(device: torch.device, person: bool = False) -> Path:
    pool = load_pool()
    model_name = "openai/clip-vit-base-patch16"
    config = {
        "kind": "person_clip16_v2" if person else "clip16_v2",
        "model": model_name,
        "frames": 16,
        "person_detector": "yolov8n" if person else None,
        "seed": SEED,
        "device": str(device),
    }
    digest = sha256_json(config)[:16]
    cache_dir = FEATURES_DIR / "clip_cache" / digest
    cache_dir.mkdir(parents=True, exist_ok=True)
    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_name)
    detector = None
    if person:
        from ultralytics import YOLO
        detector = YOLO(str(PROJECT_ROOT / "yolov8n.pt"))
    features = []
    failures = []
    started = time.perf_counter()
    for index, path in enumerate(pool["paths"]):
        cache_file = cache_dir / f"{index:04d}.npy"
        if cache_file.exists():
            frame_features = np.load(cache_file)
        else:
            frames = ar.decode_uniform_frames(PROJECT_ROOT / str(path), 16)
            if detector is not None:
                cache_key = sha256_json({"config": config, "path": str(path)})
                crop_path = _person_cache_path(str(path), cache_key)
                if crop_path.exists():
                    with np.load(crop_path, allow_pickle=False) as data:
                        frames = data["crops"]
                else:
                    crops = []
                    detected = 0
                    for frame in frames:
                        results = detector(frame, classes=[0], conf=0.25, verbose=False)
                        boxes = results[0].boxes.xyxy.cpu().numpy() if len(results) and results[0].boxes is not None else np.zeros((0, 4))
                        if len(boxes):
                            detected += 1
                            x1, y1, x2, y2 = boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()
                            height, width = frame.shape[:2]
                            margin = 0.15
                            pad_x = (x2 - x1) * margin
                            pad_y = (y2 - y1) * margin
                            x1 = max(0, int(x1 - pad_x))
                            y1 = max(0, int(y1 - pad_y))
                            x2 = min(width, int(x2 + pad_x))
                            y2 = min(height, int(y2 + pad_y))
                            crop = frame[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else frame
                        else:
                            crop = frame
                        crops.append(cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR))
                    frames = np.stack(crops)
                    np.savez_compressed(crop_path, crops=frames, detected_frames=np.asarray(detected))
            frame_features = _clip_embeddings([frames], model, processor, device)[0]
            np.save(cache_file, frame_features)
        features.append(frame_features)
        if (index + 1) % 50 == 0 or index + 1 == len(pool["paths"]):
            print(f"  {'person_clip' if person else 'clip'} {index + 1}/{len(pool['paths'])} elapsed={time.perf_counter() - started:.1f}s", flush=True)
    X = np.stack(features)
    config["failures"] = failures
    prefix = "person_clip16_v2" if person else "clip16_v2"
    output = _save(prefix, config, X, pool)
    exp_names = ("E3_person", "E3_person_center") if person else ("E2_clip", "E2_clip_center")
    for exp in exp_names:
        spec = __import__("src.v2.experiments", fromlist=["get_spec"]).get_spec(exp)
        spec["feature"] = output.name
        save_spec(exp, spec)
    (FEATURES_DIR / f"{prefix}_extraction.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return output


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True, choices=["videomae", "clip", "person"])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if args.kind == "videomae":
        path = extract_videomae(device)
    elif args.kind == "clip":
        path = extract_clip(device, person=False)
    else:
        path = extract_clip(device, person=True)
    print(f"FEATURES={path}", flush=True)


if __name__ == "__main__":
    main()
