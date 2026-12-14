from __future__ import annotations

import hashlib
import json
import os
import time
from importlib import metadata
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import VideoMAEImageProcessor, VideoMAEModel


class VideoMAEExtractionError(RuntimeError):
    pass


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def sample_clip_frame_indices(
    frame_count: int,
    k_clips: int,
    frames_per_clip: int,
) -> list[list[int]]:
    if frame_count <= 0:
        raise VideoMAEExtractionError("Video contains no decodable frames")
    if k_clips <= 0 or frames_per_clip <= 0:
        raise VideoMAEExtractionError("k_clips and frames_per_clip must be positive")

    boundaries = np.linspace(0.0, float(frame_count), num=k_clips + 1)
    clips: list[list[int]] = []
    for index in range(k_clips):
        start = int(np.floor(boundaries[index]))
        end = int(np.floor(boundaries[index + 1]))
        start = min(max(start, 0), frame_count - 1)
        end = max(min(end, frame_count), start + 1)
        available = list(range(start, end))
        if len(available) >= frames_per_clip:
            positions = np.linspace(0, len(available) - 1, num=frames_per_clip)
            selected = [available[int(round(position))] for position in positions]
        else:
            selected = available + [available[-1]] * (frames_per_clip - len(available))
        clips.append([int(value) for value in selected])
    return clips


def read_video_frames(video_path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise VideoMAEExtractionError(f"Unable to open video: {video_path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if not frames:
        raise VideoMAEExtractionError(f"Video contains no decodable frames: {video_path}")
    return frames


def apply_videomae_qkv_bias_patch(
    model: VideoMAEModel,
    model_name: str,
    revision: str | None,
) -> int:
    weights_path = hf_hub_download(
        repo_id=model_name,
        filename="model.safetensors",
        revision=revision,
    )
    patched = 0
    with safe_open(weights_path, framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        for layer_index, layer in enumerate(model.encoder.layer):
            attention = layer.attention.attention
            prefix = f"videomae.encoder.layer.{layer_index}.attention.attention"
            q_key = f"{prefix}.q_bias"
            v_key = f"{prefix}.v_bias"
            if q_key not in keys or v_key not in keys:
                continue
            if not all(hasattr(attention, name) for name in ("query", "key", "value")):
                continue
            attention.query.bias.data.copy_(handle.get_tensor(q_key))
            attention.key.bias.data.zero_()
            attention.value.bias.data.copy_(handle.get_tensor(v_key))
            patched += 1
    return patched


class VideoMAEFeatureExtractor:
    def __init__(self, settings: dict[str, Any], project_root: Path):
        self.settings = settings
        self.project_root = project_root
        self.model_name = str(settings["name"])
        self.revision = settings.get("revision") or None
        self.frames_per_clip = int(settings.get("frames_per_clip", 16))
        self.batch_size = int(settings.get("batch_size", 2))
        self.cache_schema = int(settings.get("cache_schema_version", 1))
        self.torch_threads = int(settings.get("torch_threads", max(1, os.cpu_count() or 1)))
        self.device = resolve_device(str(settings.get("device", "auto")))
        self.use_float16 = bool(settings.get("use_float16", False)) and self.device.type == "cuda"

        if self.torch_threads > 0:
            torch.set_num_threads(self.torch_threads)

        self.processor = VideoMAEImageProcessor.from_pretrained(
            self.model_name,
            revision=self.revision,
        )
        self.model = VideoMAEModel.from_pretrained(
            self.model_name,
            revision=self.revision,
        )
        self.patched_layers = apply_videomae_qkv_bias_patch(
            self.model,
            self.model_name,
            self.revision,
        )
        self.model.to(self.device)
        self.model.eval()

        self.base_config = {
            "cache_schema_version": self.cache_schema,
            "model": self.model_name,
            "revision": self.revision,
            "frames_per_clip": self.frames_per_clip,
            "frame_sampling": "evenly spaced within contiguous temporal segments covering the full video",
            "resize": dict(self.processor.size),
            "crop_size": dict(self.processor.crop_size),
            "image_mean": list(self.processor.image_mean),
            "image_std": list(self.processor.image_std),
            "torch_version": package_version("torch"),
            "transformers_version": package_version("transformers"),
            "opencv_version": package_version("opencv-python"),
            "qkv_bias_patch": True,
            "qkv_bias_patched_layers": self.patched_layers,
            "float16": self.use_float16,
        }

    def config_hash_for_k(self, k_clips: int) -> str:
        value = dict(self.base_config)
        value["k_clips"] = int(k_clips)
        return sha256_json(value)

    def cache_path(self, video_path: str, k_clips: int) -> Path:
        cache_root = Path(self.settings["cache_dir"])
        if not cache_root.is_absolute():
            cache_root = self.project_root / cache_root
        relative = Path(video_path).as_posix()
        source = self.project_root / relative
        stat = source.stat()
        key = sha256_json(
            {
                "video_path": relative,
                "size_bytes": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
                "config_hash": self.config_hash_for_k(k_clips),
            }
        )
        return cache_root / f"k{k_clips}" / f"{key}.npz"

    def _read_cache(self, path: Path) -> dict[str, Any] | None:
        if not path.exists():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                metadata = json.loads(str(data["metadata"].item()))
                if metadata.get("status") != "ok":
                    return metadata
                return {
                    "metadata": metadata,
                    "mean": data["mean"].astype(np.float32),
                    "std": data["std"].astype(np.float32),
                    "clips": data["clips"].astype(np.float32),
                    "cache_hit": True,
                }
        except Exception:
            return None

    def _write_cache(
        self,
        path: Path,
        metadata: dict[str, Any],
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        clips: np.ndarray | None = None,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.npz")
        payload: dict[str, Any] = {
            "metadata": np.array(json.dumps(metadata, sort_keys=True, default=str)),
        }
        if mean is not None:
            payload["mean"] = mean.astype(np.float32)
        if std is not None:
            payload["std"] = std.astype(np.float32)
        if clips is not None:
            payload["clips"] = clips.astype(np.float32)
        np.savez_compressed(temporary, **payload)
        temporary.replace(path)

    def extract(self, video_path: str, k_clips: int) -> dict[str, Any]:
        cache_path = self.cache_path(video_path, k_clips)
        cached = self._read_cache(cache_path)
        if cached is not None:
            if cached.get("metadata", {}).get("status") == "failed":
                raise VideoMAEExtractionError(cached["metadata"].get("error", "Cached extraction failed"))
            return cached

        source = self.project_root / Path(video_path)
        stat = source.stat()
        started = time.time()
        metadata: dict[str, Any] = {
            "status": "ok",
            "created_utc": utc_now(),
            "video_path": Path(video_path).as_posix(),
            "size_bytes": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
            "k_clips": int(k_clips),
            "frames_per_clip": self.frames_per_clip,
            "config_hash": self.config_hash_for_k(k_clips),
            "cache_hit": False,
            "elapsed_seconds": None,
        }
        try:
            frames = read_video_frames(source)
            metadata["decoded_frame_count"] = len(frames)
            clip_indices = sample_clip_frame_indices(
                len(frames),
                int(k_clips),
                self.frames_per_clip,
            )
            metadata["frame_indices"] = clip_indices

            pixel_batches: list[torch.Tensor] = []
            for indices in clip_indices:
                clip_frames = [frames[index] for index in indices]
                processed = self.processor(clip_frames, return_tensors="pt")
                pixel_batches.append(processed["pixel_values"])

            clip_features: list[np.ndarray] = []
            for start in range(0, len(pixel_batches), self.batch_size):
                batch = torch.cat(pixel_batches[start : start + self.batch_size], dim=0)
                batch = batch.to(self.device)
                if self.use_float16:
                    batch = batch.half()
                with torch.inference_mode():
                    if self.use_float16:
                        with torch.autocast(device_type="cuda", dtype=torch.float16):
                            output = self.model(pixel_values=batch)
                    else:
                        output = self.model(pixel_values=batch)
                features = output.last_hidden_state.mean(dim=1).float().cpu().numpy()
                clip_features.append(features)

            clips = np.concatenate(clip_features, axis=0).astype(np.float32)
            mean = clips.mean(axis=0).astype(np.float32)
            std = clips.std(axis=0, ddof=0).astype(np.float32)
            metadata["feature_dim"] = int(mean.shape[0])
            metadata["elapsed_seconds"] = float(time.time() - started)
            self._write_cache(cache_path, metadata, mean=mean, std=std, clips=clips)
            return {
                "metadata": metadata,
                "mean": mean,
                "std": std,
                "clips": clips,
                "cache_hit": False,
            }
        except Exception as exc:
            metadata["status"] = "failed"
            metadata["error"] = f"{type(exc).__name__}: {exc}"
            metadata["elapsed_seconds"] = float(time.time() - started)
            self._write_cache(cache_path, metadata)
            if isinstance(exc, VideoMAEExtractionError):
                raise
            raise VideoMAEExtractionError(f"Failed to extract {video_path}: {exc}") from exc
