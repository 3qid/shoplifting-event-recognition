"""Accuracy pipeline for leakage-safe video classification experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    ResNet18_Weights,
    ResNet50_Weights,
    convnext_tiny,
    resnet18,
    resnet50,
)
from torchvision.models.video import (
    MViT_V1_B_Weights,
    R3D_18_Weights,
    mvit_v1_b,
    r3d_18,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import preprocess as pp  # noqa: E402
from src.config import (  # noqa: E402
    CLASS_NAMES,
    FRAME_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    RESIZE_SIZE,
    REPORTS_DIR,
)
from src.temporal_model import TemporalVideoClassifier  # noqa: E402
from src.train import compute_metrics, json_default  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "results"
FEATURE_DIR = RESULTS_DIR / "features"
MODEL_DIR = RESULTS_DIR / "models"
PRED_DIR = RESULTS_DIR / "predictions"
FIGURE_DIR = RESULTS_DIR / "figures"
FRAME_CACHE_DIR = PROJECT_ROOT / "experiments" / "finetune_accuracy" / "frames_cache"
EXPERIMENTS_CSV = RESULTS_DIR / "experiments.csv"
SELECTED_JSON = RESULTS_DIR / "selected_model.json"
FINAL_LOCK_JSON = RESULTS_DIR / "final_test_lock.json"
FINAL_METRICS_JSON = RESULTS_DIR / "final_test_metrics.json"
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
for _directory in (RESULTS_DIR, FEATURE_DIR, MODEL_DIR, PRED_DIR, FIGURE_DIR):
    _directory.mkdir(parents=True, exist_ok=True)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_json(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=json_default)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, default=json_default) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def log_experiment(row: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row])
    frame.to_csv(
        EXPERIMENTS_CSV,
        mode="a",
        header=not EXPERIMENTS_CSV.exists(),
        index=False,
        lineterminator="\n",
    )


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def group_balanced_error(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> float:
    errors = []
    for group in np.unique(groups):
        selected = groups == group
        errors.append(float(np.mean(y_true[selected] != y_pred[selected])))
    return float(np.mean(errors)) if errors else 0.0


def positive_probabilities(probabilities: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities)
    return values if values.ndim == 1 else values[:, 1]


def choose_threshold(y_index: np.ndarray, probabilities: np.ndarray) -> float:
    best_threshold = 0.5
    best_score = (-1.0, -1.0, -1.0)
    positive = positive_probabilities(probabilities)
    for threshold in np.linspace(0.05, 0.95, 181):
        predicted = (positive >= threshold).astype(np.int64)
        accuracy = float(np.mean(predicted == y_index))
        report = compute_metrics(
            np.asarray(CLASS_NAMES)[np.asarray(y_index)],
            np.asarray(CLASS_NAMES)[predicted],
        )
        score = (
            round(accuracy, 10),
            round(float(report["f1_macro"]), 10),
            round(float(report["balanced_accuracy"]), 10),
        )
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def indices_for(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    return (positive_probabilities(probabilities) >= float(threshold)).astype(np.int64)


def metrics_with_probabilities(
    y_index: np.ndarray,
    probabilities: np.ndarray,
    groups: np.ndarray,
    threshold: float,
) -> dict:
    predicted = indices_for(probabilities, threshold)
    metrics = compute_metrics(
        np.asarray(CLASS_NAMES)[np.asarray(y_index)],
        np.asarray(CLASS_NAMES)[predicted],
    )
    metrics["roc_auc"] = float(roc_auc_score(y_index, positive_probabilities(probabilities)))
    metrics["group_balanced_error"] = group_balanced_error(
        np.asarray(y_index), predicted, np.asarray(groups)
    )
    return metrics


def print_table(title: str, rows: list[dict], columns: list[str] | None = None) -> None:
    if not rows:
        print(f"\n{title}\n  (no rows)")
        return
    columns = columns or list(rows[0].keys())
    widths = {
        column: max(len(column), max(len(str(row.get(column, ""))) for row in rows))
        for column in columns
    }
    print(f"\n{title}")
    print("  " + " | ".join(column.ljust(widths[column]) for column in columns))
    print("  " + "-+-".join("-" * widths[column] for column in columns))
    for row in rows:
        print("  " + " | ".join(str(row.get(column, "")).ljust(widths[column]) for column in columns))


def find_frame_cache(n_frames: int, paths: np.ndarray) -> tuple[Path, dict]:
    candidates = sorted(FRAME_CACHE_DIR.glob("*.json"))
    wanted = set(paths)
    for metadata_path in candidates:
        metadata = read_json(metadata_path)
        if metadata.get("n_frames") != n_frames:
            continue
        if metadata.get("n_videos") != len(paths):
            continue
        if set(metadata.get("video_paths", [])) != wanted:
            continue
        data_path = metadata_path.with_suffix(".npy")
        if data_path.exists():
            return data_path, metadata
    raise FileNotFoundError(f"No frame cache for {n_frames} frames and {len(paths)} videos")


def decode_uniform_frames(video_path: Path, n_frames: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if count <= 0:
            count = pp.count_frames_sequentially(capture)
        if count <= 0:
            raise RuntimeError(f"Video has no frames: {video_path}")
        indices = set(pp.evenly_spaced_indices(count, n_frames))
        transform = transforms.Compose(
            [
                transforms.Resize(RESIZE_SIZE, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(FRAME_SIZE),
            ]
        )
        frames = []
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        for index in range(count):
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            if index in indices:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(np.asarray(transform(Image.fromarray(rgb)), dtype=np.uint8))
        if not frames:
            raise RuntimeError(f"No frames decoded from {video_path}")
        while len(frames) < n_frames:
            frames.append(frames[-1])
        return np.stack(frames[:n_frames])
    finally:
        capture.release()


def extract_from_frames(
    frames: np.ndarray,
    model: nn.Module,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
    batch_size: int,
) -> np.ndarray:
    flat = torch.from_numpy(frames).permute(0, 1, 4, 2, 3).reshape(-1, 3, FRAME_SIZE, FRAME_SIZE)
    outputs = []
    with torch.inference_mode():
        for start in range(0, flat.shape[0], batch_size):
            batch = flat[start:start + batch_size].to(device, dtype=torch.float32).div_(255.0)
            batch = (batch - mean) / std
            outputs.append(model(batch).cpu().numpy())
    return np.concatenate(outputs).reshape(frames.shape[0], frames.shape[1], -1).astype(np.float32)


def build_video_backbone(backbone: str, device: torch.device) -> tuple[nn.Module, int]:
    if backbone == "r3d_18":
        model = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
        model.fc = nn.Identity()
        feature_dim = 512
    elif backbone == "mvit_v1_b":
        model = mvit_v1_b(weights=MViT_V1_B_Weights.KINETICS400_V1)
        model.head = nn.Identity()
        feature_dim = 768
    else:
        raise ValueError(f"Unsupported video backbone: {backbone}")
    return model.to(device).eval(), feature_dim


def extract_video_clips(
    frames: np.ndarray,
    model: nn.Module,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
    batch_size: int,
    clip_size: int,
) -> np.ndarray:
    videos, n_frames, height, width, _ = frames.shape
    outputs = []
    with torch.inference_mode():
        for start in range(0, videos, batch_size):
            chunk = frames[start:start + batch_size]
            flat = torch.from_numpy(chunk).permute(0, 4, 1, 2, 3).reshape(-1, 3, height, width)
            flat = F.interpolate(
                flat.float().div_(255.0), size=clip_size, mode="bilinear", align_corners=False
            )
            clips = flat.reshape(len(chunk), n_frames, 3, clip_size, clip_size).permute(0, 2, 1, 3, 4)
            clips = (clips - mean.view(1, 3, 1, 1, 1)) / std.view(1, 3, 1, 1, 1)
            outputs.append(model(clips.to(device)).cpu().numpy())
    return np.concatenate(outputs).astype(np.float32)


def build_backbone(backbone: str, device: torch.device) -> tuple[nn.Module, int]:
    if backbone == "resnet50":
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        model.fc = nn.Identity()
        feature_dim = 2048
    elif backbone == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Identity()
        feature_dim = 512
    elif backbone == "convnext_tiny":
        model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        model.classifier[2] = nn.Identity()
        feature_dim = 768
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    model = model.to(device).eval()
    return model, feature_dim


def extract_features(args) -> None:
    started = time.perf_counter()
    labels, split_manifest, split_map = pp.load_manifests()
    paths = labels["video_path"].astype(str).to_numpy()
    y_index = labels["label"].map(CLASS_TO_INDEX).to_numpy(dtype=np.int64)
    splits = labels["split"].astype(str).to_numpy()
    groups = labels["source_group"].astype(str).to_numpy()

    n_frames = int(args.frames)
    device = resolve_device(args.device)
    video_backbone = args.backbone in ("r3d_18", "mvit_v1_b")
    if video_backbone and n_frames != 16:
        raise ValueError(f"{args.backbone} requires exactly 16 frames")
    if video_backbone:
        model, feature_dim = build_video_backbone(args.backbone, device)
    else:
        model, feature_dim = build_backbone(args.backbone, device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def transform_frames(frames: np.ndarray) -> np.ndarray:
        if video_backbone:
            return extract_video_clips(
                frames,
                model,
                device,
                mean.detach().cpu().unsqueeze(-1),
                std.detach().cpu().unsqueeze(-1),
                int(args.batch_size),
                224 if args.backbone == "mvit_v1_b" else 112,
            )
        return extract_from_frames(frames, model, device, mean, std, int(args.batch_size))

    if args.use_cache and n_frames in (8, 16):
        cache_path, metadata = find_frame_cache(n_frames, paths)
        cached = np.load(cache_path, mmap_mode="r")
        order = [metadata["video_paths"].index(path) for path in paths]
        frames = np.asarray(cached[order], dtype=np.uint8)
        if frames.shape != (len(paths), n_frames, FRAME_SIZE, FRAME_SIZE, 3):
            raise ValueError(f"Unexpected frame array shape: {frames.shape}")
        features = transform_frames(frames)
        source = cache_path.name
    else:
        chunks = []
        chunk_size = int(args.chunk_size)
        for start in range(0, len(paths), chunk_size):
            chunk_paths = paths[start:start + chunk_size]
            frames = np.stack(
                [decode_uniform_frames(PROJECT_ROOT / path, n_frames) for path in chunk_paths]
            )
            if frames.shape != (len(chunk_paths), n_frames, FRAME_SIZE, FRAME_SIZE, 3):
                raise ValueError(f"Unexpected frame array shape: {frames.shape}")
            chunks.append(transform_frames(frames))
        features = np.concatenate(chunks, axis=0)
        source = f"decoded_{chunk_size}"
    if video_backbone:
        features = features[:, None, :]
    if features.shape != (len(paths), n_frames if not video_backbone else 1, feature_dim):
        raise ValueError(f"Unexpected feature array shape: {features.shape}")
    if not np.isfinite(features).all():
        raise RuntimeError("Feature extraction produced non-finite values")

    config = {
        "backbone": args.backbone,
        "frames_per_video": n_frames,
        "clips": 1,
        "frame_size": FRAME_SIZE,
        "resize_size": RESIZE_SIZE,
        "feature_dim": feature_dim,
        "frame_source": source,
        "torch_version": importlib_metadata.version("torch").split("+", 1)[0],
        "torchvision_version": importlib_metadata.version("torchvision").split("+", 1)[0],
    }
    config_hash = sha256_json(config)
    output_path = FEATURE_DIR / f"{args.backbone}_{n_frames}f_{config_hash[:16]}.npz"
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        X=features,
        y=y_index,
        splits=splits,
        groups=groups,
        paths=paths,
        feature_dim=np.int64(feature_dim),
        frames_per_video=np.int64(n_frames),
        config_hash=np.array(config_hash),
    )
    summary = {
        "feature_file": output_path.name,
        "videos": len(paths),
        "frames_per_video": n_frames,
        "feature_dim": feature_dim,
        "seconds": round(time.perf_counter() - started, 1),
        "device": str(device),
    }
    print_table("Feature extraction", [summary])


def load_features(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing feature file: {path}")
    with np.load(path, allow_pickle=True) as data:
        payload = {key: np.asarray(data[key]) for key in data.files}
    labels, split_manifest, split_map = pp.load_manifests()
    paths = labels["video_path"].astype(str).to_numpy()
    if not np.array_equal(payload["paths"], paths):
        raise ValueError("Feature row order does not match labels.csv")
    if not np.array_equal(payload["y"], labels["label"].map(CLASS_TO_INDEX).to_numpy()):
        raise ValueError("Feature labels do not match labels.csv")
    if not np.array_equal(payload["splits"], labels["split"].astype(str).to_numpy()):
        raise ValueError("Feature splits do not match the locked split")
    if not np.array_equal(payload["groups"], labels["source_group"].astype(str).to_numpy()):
        raise ValueError("Feature groups do not match labels.csv")
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = set(payload["groups"][payload["splits"] == left]) & set(
            payload["groups"][payload["splits"] == right]
        )
        if overlap:
            raise ValueError(f"Group overlap between {left} and {right}: {len(overlap)}")
    return payload


def pool_features(features: np.ndarray, mode: str) -> np.ndarray:
    if mode == "mean_std":
        return np.concatenate([features.mean(axis=1), features.std(axis=1)], axis=1)
    if mode == "mean_std_max":
        return np.concatenate(
            [features.mean(axis=1), features.std(axis=1), features.max(axis=1)], axis=1
        )
    raise ValueError(f"Unsupported pooling: {mode}")


def fit_linear(args) -> None:
    started = time.perf_counter()
    data = load_features(Path(args.features))
    train = data["splits"] == "train"
    validation = data["splits"] == "validation"
    X_pooled = pool_features(data["X"], args.pooling)
    scaler = StandardScaler().fit(X_pooled[train])
    X_train = scaler.transform(X_pooled[train])
    X_validation = scaler.transform(X_pooled[validation])
    y_train = data["y"][train]
    y_validation = data["y"][validation]
    if args.classifier == "logreg":
        classifier = LogisticRegression(
            C=float(args.c),
            class_weight=args.class_weight,
            max_iter=3000,
            solver="lbfgs",
        )
    else:
        classifier = LinearSVC(
            C=float(args.c),
            class_weight=args.class_weight,
            max_iter=50000,
            dual="auto",
        )
    classifier.fit(X_train, y_train)
    if hasattr(classifier, "predict_proba"):
        probabilities = classifier.predict_proba(X_validation)[:, 1]
    else:
        probabilities = 1.0 / (1.0 + np.exp(-classifier.decision_function(X_validation)))
    threshold = choose_threshold(y_validation, probabilities)
    metrics = metrics_with_probabilities(
        y_validation, probabilities, data["groups"][validation], threshold
    )

    name = args.name
    joblib.dump(
        {"scaler": scaler, "classifier": classifier, "pooling": args.pooling, "threshold": threshold},
        MODEL_DIR / f"{name}.joblib",
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PRED_DIR / f"{name}_validation.npz",
        probabilities=probabilities,
        y=y_validation,
        groups=data["groups"][validation],
        paths=data["paths"][validation],
        threshold=np.array(threshold),
    )
    log_experiment(
        {
            "timestamp": utc_now(),
            "experiment_id": name,
            "stage": "validation",
            "model": args.classifier,
            "features": Path(args.features).name,
            "pooling": args.pooling,
            "architecture": "linear",
            "seed": args.seed,
            "epochs": 0,
            "batch_size": 0,
            "augmentation": "none",
            "mixup": 0.0,
            "class_weight": args.class_weight,
            "threshold": round(threshold, 4),
            "accuracy": round(metrics["accuracy"], 6),
            "balanced_accuracy": round(metrics["balanced_accuracy"], 6),
            "f1_macro": round(metrics["f1_macro"], 6),
            "roc_auc": round(metrics["roc_auc"], 6),
            "group_balanced_error": round(metrics["group_balanced_error"], 6),
            "seconds": round(time.perf_counter() - started, 1),
            "notes": args.notes,
        }
    )
    print_table(
        "Linear validation result",
        [
            {
                "name": name,
                "accuracy": f"{metrics['accuracy']:.4f}",
                "macroF1": f"{metrics['f1_macro']:.4f}",
                "ROC-AUC": f"{metrics['roc_auc']:.4f}",
                "threshold": f"{threshold:.3f}",
                "seconds": f"{time.perf_counter() - started:.1f}",
            }
        ],
    )


class SequenceDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        noise_std: float,
        frame_dropout: float,
        temporal_shift: int,
        augment: bool,
    ):
        self.X = X
        self.y = np.asarray(y, dtype=np.int64)
        self.noise_std = float(noise_std)
        self.frame_dropout = float(frame_dropout)
        self.temporal_shift = int(temporal_shift)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, index: int):
        x = torch.from_numpy(np.array(self.X[index], copy=True))
        if self.augment:
            if self.noise_std > 0:
                x = x + torch.randn_like(x) * self.noise_std
            if self.frame_dropout > 0:
                keep = torch.rand(x.shape[0]) >= self.frame_dropout
                if keep.any():
                    x = x[keep]
            if self.temporal_shift > 0 and x.shape[0] > 2:
                shift = random.randint(-self.temporal_shift, self.temporal_shift)
                x = torch.roll(x, shifts=shift, dims=0)
        return x, torch.tensor(int(self.y[index]), dtype=torch.long)


def collate_sequences(batch):
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    max_len = int(lengths.max())
    dim = sequences[0].shape[1]
    padded = torch.zeros(len(sequences), max_len, dim, dtype=torch.float32)
    mask = torch.zeros(len(sequences), max_len, dtype=torch.bool)
    for index, sequence in enumerate(sequences):
        padded[index, : len(sequence)] = sequence
        mask[index, : len(sequence)] = True
    return padded, mask, torch.stack(labels), lengths


def predict_temporal(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    loader = DataLoader(
        SequenceDataset(X, np.zeros(len(X)), 0.0, 0.0, 0, False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_sequences,
    )
    outputs = []
    model.eval()
    with torch.inference_mode():
        for x, mask, _, lengths in loader:
            logits = model(x.to(device), mask=mask.to(device), lengths=lengths)
            outputs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(outputs)


def train_temporal(args) -> None:
    started = time.perf_counter()
    set_seed(int(args.seed))
    data = load_features(Path(args.features))
    train = data["splits"] == "train"
    validation = data["splits"] == "validation"
    scaler = StandardScaler().fit(data["X"][train].reshape(-1, data["X"].shape[2]))
    X = scaler.transform(data["X"].reshape(-1, data["X"].shape[2])).reshape(data["X"].shape)
    X_train = X[train]
    X_validation = X[validation]
    y_train = data["y"][train]
    y_validation = data["y"][validation]

    device = resolve_device(args.device)
    model = TemporalVideoClassifier(
        input_dim=int(data["X"].shape[2]),
        architecture=args.architecture,
        hidden_dim=int(args.hidden_dim),
        num_layers=int(args.num_layers),
        dropout=float(args.dropout),
    ).to(device)
    dataset = SequenceDataset(
        X_train,
        y_train,
        float(args.noise_std),
        float(args.frame_dropout),
        int(args.temporal_shift),
        True,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=0,
        collate_fn=collate_sequences,
        drop_last=False,
    )
    counts = np.bincount(y_train, minlength=2).astype(np.float64)
    weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=float(args.label_smoothing))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max(int(args.epochs), 1))

    best_key = (-1.0, -1.0)
    best_state = None
    best_epoch = 1
    bad_epochs = 0
    history = []
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        total_loss = 0.0
        for x, mask, y, lengths in loader:
            x = x.to(device)
            mask = mask.to(device)
            y = y.to(device)
            if args.mixup > 0 and len(y) > 1 and random.random() < 0.5:
                lam = float(np.random.beta(args.mixup, args.mixup))
                lam = max(lam, 1.0 - lam)
                permutation = torch.randperm(len(y), device=device)
                x = lam * x + (1.0 - lam) * x[permutation]
                y_permuted = y[permutation]
            else:
                y_permuted = y
                lam = 1.0
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, mask=mask, lengths=lengths)
            loss = lam * criterion(logits, y) + (1.0 - lam) * criterion(logits, y_permuted)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(y)
        scheduler.step()
        probabilities = predict_temporal(model, X_validation, device, int(args.batch_size))
        predicted = indices_for(probabilities, 0.5)
        metrics = compute_metrics(
            np.asarray(CLASS_NAMES)[y_validation], np.asarray(CLASS_NAMES)[predicted]
        )
        key = (round(metrics["accuracy"], 10), round(metrics["f1_macro"], 10))
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(total_loss / len(X_train), 6),
                "val_accuracy": round(metrics["accuracy"], 6),
                "val_f1_macro": round(metrics["f1_macro"], 6),
            }
        )
        print(
            f"  {args.name} epoch {epoch:02d}/{args.epochs} "
            f"loss={total_loss / len(X_train):.4f} "
            f"val_acc={metrics['accuracy']:.4f} val_f1={metrics['f1_macro']:.4f}",
            flush=True,
        )
        if key > best_key:
            best_key = key
            best_state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= int(args.patience):
                break

    model.load_state_dict(best_state)
    probabilities = predict_temporal(model, X_validation, device, int(args.batch_size))
    threshold = choose_threshold(y_validation, probabilities)
    metrics = metrics_with_probabilities(
        y_validation, probabilities, data["groups"][validation], threshold
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "config": vars(args),
            "feature_config_hash": str(data["config_hash"].item()),
            "scaler_mean": scaler.mean_.astype(np.float32),
            "scaler_scale": scaler.scale_.astype(np.float32),
            "threshold": threshold,
        },
        MODEL_DIR / f"{args.name}.pt",
    )
    np.savez_compressed(
        PRED_DIR / f"{args.name}_validation.npz",
        probabilities=probabilities,
        y=y_validation,
        groups=data["groups"][validation],
        paths=data["paths"][validation],
        threshold=np.array(threshold),
    )
    log_experiment(
        {
            "timestamp": utc_now(),
            "experiment_id": args.name,
            "stage": "validation",
            "model": "temporal",
            "features": Path(args.features).name,
            "pooling": "sequence",
            "architecture": args.architecture,
            "seed": args.seed,
            "epochs": best_epoch,
            "batch_size": args.batch_size,
            "augmentation": f"noise={args.noise_std},drop={args.frame_dropout},shift={args.temporal_shift}",
            "mixup": args.mixup,
            "class_weight": "balanced",
            "threshold": round(threshold, 4),
            "accuracy": round(metrics["accuracy"], 6),
            "balanced_accuracy": round(metrics["balanced_accuracy"], 6),
            "f1_macro": round(metrics["f1_macro"], 6),
            "roc_auc": round(metrics["roc_auc"], 6),
            "group_balanced_error": round(metrics["group_balanced_error"], 6),
            "seconds": round(time.perf_counter() - started, 1),
            "notes": args.notes,
        }
    )
    print_table(
        "Temporal validation result",
        [
            {
                "name": args.name,
                "best_epoch": best_epoch,
                "accuracy": f"{metrics['accuracy']:.4f}",
                "macroF1": f"{metrics['f1_macro']:.4f}",
                "ROC-AUC": f"{metrics['roc_auc']:.4f}",
                "threshold": f"{threshold:.3f}",
                "seconds": f"{time.perf_counter() - started:.1f}",
            }
        ],
    )


def run_cv(args) -> None:
    set_seed(int(args.seed))
    data = load_features(Path(args.features))
    train_validation = data["splits"] != "test"
    X = data["X"][train_validation]
    y = data["y"][train_validation]
    groups = data["groups"][train_validation]
    splitter = StratifiedGroupKFold(n_splits=int(args.folds), shuffle=True, random_state=int(args.seed))
    fold_rows = []
    oof_probabilities = np.full((len(y), 2), np.nan, dtype=np.float32)
    for fold, (fit_indices, eval_indices) in enumerate(splitter.split(X, y, groups)):
        scaler = StandardScaler().fit(X[fit_indices].reshape(-1, X.shape[2]))
        scaled = scaler.transform(X.reshape(-1, X.shape[2])).reshape(X.shape)
        device = resolve_device(args.device)
        model = TemporalVideoClassifier(
            input_dim=X.shape[2],
            architecture=args.architecture,
            hidden_dim=int(args.hidden_dim),
            dropout=float(args.dropout),
        ).to(device)
        dataset = SequenceDataset(
            scaled[fit_indices],
            y[fit_indices],
            float(args.noise_std),
            float(args.frame_dropout),
            int(args.temporal_shift),
            True,
        )
        loader = DataLoader(
            dataset,
            batch_size=int(args.batch_size),
            shuffle=True,
            num_workers=0,
            collate_fn=collate_sequences,
        )
        counts = np.bincount(y[fit_indices], minlength=2).astype(np.float64)
        weights = torch.tensor(
            counts.sum() / (2 * np.maximum(counts, 1.0)), dtype=torch.float32, device=device
        )
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=float(args.label_smoothing))
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=max(int(args.epochs), 1))
        for _ in range(int(args.epochs)):
            model.train()
            for x, mask, labels, lengths in loader:
                x, mask, labels = x.to(device), mask.to(device), labels.to(device)
                if args.mixup > 0 and len(labels) > 1 and random.random() < 0.5:
                    lam = float(np.random.beta(args.mixup, args.mixup))
                    lam = max(lam, 1.0 - lam)
                    permutation = torch.randperm(len(labels), device=device)
                    x = lam * x + (1.0 - lam) * x[permutation]
                    labels_permuted = labels[permutation]
                else:
                    labels_permuted = labels
                    lam = 1.0
                optimizer.zero_grad(set_to_none=True)
                logits = model(x, mask=mask, lengths=lengths)
                loss = lam * criterion(logits, labels) + (1.0 - lam) * criterion(
                    logits, labels_permuted
                )
                loss.backward()
                optimizer.step()
            scheduler.step()
        probabilities = predict_temporal(model, scaled[eval_indices], device)
        oof_probabilities[eval_indices] = probabilities
        predicted = indices_for(probabilities, 0.5)
        metrics = compute_metrics(
            np.asarray(CLASS_NAMES)[y[eval_indices]],
            np.asarray(CLASS_NAMES)[predicted],
        )
        fold_rows.append(
            {
                "fold": fold + 1,
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "n": len(eval_indices),
            }
        )
    summary = {
        "fold": "mean±std",
        "accuracy": f"{np.mean([row['accuracy'] for row in fold_rows]):.4f}±{np.std([row['accuracy'] for row in fold_rows]):.4f}",
        "f1_macro": f"{np.mean([row['f1_macro'] for row in fold_rows]):.4f}±{np.std([row['f1_macro'] for row in fold_rows]):.4f}",
        "balanced_accuracy": f"{np.mean([row['balanced_accuracy'] for row in fold_rows]):.4f}±{np.std([row['balanced_accuracy'] for row in fold_rows]):.4f}",
        "n": sum(row["n"] for row in fold_rows),
    }
    print_table("Group-aware CV folds", fold_rows)
    print_table("Group-aware CV summary", [summary])
    write_json(
        RESULTS_DIR / f"cv_{args.name}.json",
        {"features": args.features, "architecture": args.architecture, "folds": fold_rows, "summary": summary},
    )
    np.savez_compressed(
        RESULTS_DIR / f"cv_{args.name}_oof.npz",
        probabilities=oof_probabilities,
        y=y,
        groups=groups,
        splits=data["splits"][train_validation],
    )
    mean_accuracy = float(np.mean([row["accuracy"] for row in fold_rows]))
    mean_f1 = float(np.mean([row["f1_macro"] for row in fold_rows]))
    mean_balanced = float(np.mean([row["balanced_accuracy"] for row in fold_rows]))
    std_accuracy = float(np.std([row["accuracy"] for row in fold_rows]))
    log_experiment(
        {
            "timestamp": utc_now(),
            "experiment_id": args.name,
            "stage": "cv",
            "model": "temporal",
            "features": Path(args.features).name,
            "pooling": "sequence",
            "architecture": args.architecture,
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "augmentation": f"noise={args.noise_std},drop={args.frame_dropout},shift={args.temporal_shift}",
            "mixup": args.mixup,
            "class_weight": "balanced",
            "threshold": 0.5,
            "accuracy": round(mean_accuracy, 6),
            "balanced_accuracy": round(mean_balanced, 6),
            "f1_macro": round(mean_f1, 6),
            "roc_auc": "",
            "group_balanced_error": "",
            "seconds": "",
            "notes": f"{args.folds}-fold group CV; accuracy std={std_accuracy:.4f}; {args.notes}",
        }
    )


def build_ensemble(args) -> None:
    predictions = []
    names = args.models.split(",")
    for name in names:
        payload = np.load(PRED_DIR / f"{name}_validation.npz", allow_pickle=True)
        predictions.append(payload["probabilities"])
    probability = np.mean(np.stack(predictions), axis=0)
    payload = np.load(PRED_DIR / f"{names[0]}_validation.npz", allow_pickle=True)
    y = payload["y"]
    groups = payload["groups"]
    for name in names[1:]:
        other = np.load(PRED_DIR / f"{name}_validation.npz", allow_pickle=True)
        if not np.array_equal(other["y"], y) or not np.array_equal(other["groups"], groups):
            raise ValueError("Ensemble members have incompatible validation rows")
    threshold = choose_threshold(y, probability)
    metrics = metrics_with_probabilities(y, probability, groups, threshold)
    selected = {
        "kind": "ensemble",
        "names": names,
        "threshold": threshold,
        "validation_metrics": metrics,
        "created_utc": utc_now(),
    }
    write_json(SELECTED_JSON, selected)
    np.savez_compressed(
        PRED_DIR / "ensemble_validation.npz",
        probabilities=probability,
        y=y,
        groups=groups,
        paths=payload["paths"],
        threshold=np.array(threshold),
    )
    log_experiment(
        {
            "timestamp": utc_now(),
            "experiment_id": args.name,
            "stage": "validation",
            "model": "ensemble",
            "features": ",".join(names),
            "pooling": "mixed",
            "architecture": "probability_average",
            "seed": "",
            "epochs": "",
            "batch_size": "",
            "augmentation": "",
            "mixup": "",
            "class_weight": "",
            "threshold": round(threshold, 4),
            "accuracy": round(metrics["accuracy"], 6),
            "balanced_accuracy": round(metrics["balanced_accuracy"], 6),
            "f1_macro": round(metrics["f1_macro"], 6),
            "roc_auc": round(metrics["roc_auc"], 6),
            "group_balanced_error": round(metrics["group_balanced_error"], 6),
            "seconds": "",
            "notes": args.notes,
        }
    )
    print_table(
        "Selected ensemble",
        [
            {
                "models": ",".join(names),
                "accuracy": f"{metrics['accuracy']:.4f}",
                "macroF1": f"{metrics['f1_macro']:.4f}",
                "ROC-AUC": f"{metrics['roc_auc']:.4f}",
                "threshold": f"{threshold:.3f}",
            }
        ],
    )


def select_best(args) -> None:
    experiments = pd.read_csv(EXPERIMENTS_CSV)
    experiments = experiments[experiments["stage"] == "validation"].copy()
    experiments = experiments.sort_values(
        ["accuracy", "f1_macro", "roc_auc"], ascending=False
    )
    best = experiments.iloc[0].to_dict()
    selected = {
        "kind": "single",
        "names": [str(best["experiment_id"])],
        "threshold": float(best["threshold"]),
        "validation_metrics": {
            "accuracy": float(best["accuracy"]),
            "f1_macro": float(best["f1_macro"]),
            "balanced_accuracy": float(best["balanced_accuracy"]),
            "roc_auc": float(best["roc_auc"]),
            "group_balanced_error": float(best["group_balanced_error"]),
        },
        "created_utc": utc_now(),
    }
    write_json(SELECTED_JSON, selected)
    print_table(
        "Selected single model",
        [
            {
                "name": best["experiment_id"],
                "accuracy": f"{float(best['accuracy']):.4f}",
                "macroF1": f"{float(best['f1_macro']):.4f}",
                "ROC-AUC": f"{float(best['roc_auc']):.4f}",
            }
        ],
    )


def heuristic_hypothesis(row: pd.Series) -> str:
    notes = []
    if float(row["duration_s"]) < 3.0:
        notes.append("very short clip may omit the decisive action")
    if float(row["confidence"]) < 0.65:
        notes.append("low confidence suggests ambiguous appearance")
    if str(row["source_group"]) in str(row["mixed_label_group"]):
        notes.append("mixed-label recording group suggests visually similar scenes")
    if float(row["frame_brightness"]) < 0.35:
        notes.append("low brightness may hide product interaction")
    return "; ".join(notes) if notes else "possible occlusion, camera angle, or ambiguous behaviour"


def make_frame_strip(video_path: Path, output_path: Path, n_frames: int = 8) -> None:
    frames = decode_uniform_frames(video_path, n_frames)
    figure, axes = plt.subplots(2, 4, figsize=(12, 5))
    for index, axis in enumerate(axes.ravel()):
        axis.imshow(frames[index])
        axis.set_title(f"frame {index + 1}")
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def finalize(args) -> None:
    if FINAL_LOCK_JSON.exists() and not args.force:
        raise RuntimeError(
            f"Final test already evaluated at {read_json(FINAL_LOCK_JSON)['timestamp']}. "
            "Use --force only if a genuinely new frozen protocol is declared."
        )
    selected = read_json(SELECTED_JSON)
    names = selected["names"]
    threshold = float(selected["threshold"])
    features_by_name = {}
    for name in names:
        state_path = MODEL_DIR / f"{name}.pt"
        if state_path.exists():
            state = torch.load(state_path, map_location="cpu", weights_only=False)
            features_by_name[name] = str(state["config"]["features"])
        else:
            model_path = MODEL_DIR / f"{name}.joblib"
            if not model_path.exists():
                raise FileNotFoundError(f"Missing saved model for {name}")
            bundle = joblib.load(model_path)
            features_by_name[name] = None
    feature_names = {value for value in features_by_name.values() if value}
    if len(feature_names) != 1:
        raise RuntimeError("All selected models must use the same feature file for final evaluation")
    feature_path = Path(next(iter(feature_names)))
    data = load_features(feature_path)
    test = data["splits"] == "test"
    device = resolve_device(args.device)
    probabilities = []
    for name in names:
        state_path = MODEL_DIR / f"{name}.pt"
        if state_path.exists():
            state = torch.load(state_path, map_location="cpu", weights_only=False)
            config = state["config"]
            model = TemporalVideoClassifier(
                input_dim=int(data["X"].shape[2]),
                architecture=config["architecture"],
                hidden_dim=int(config["hidden_dim"]),
                num_layers=int(config["num_layers"]),
                dropout=float(config["dropout"]),
            ).to(device)
            model.load_state_dict(state["state_dict"])
            X = data["X"][test].reshape(-1, data["X"].shape[2])
            mean = np.asarray(state["scaler_mean"], dtype=np.float32)
            scale = np.asarray(state["scaler_scale"], dtype=np.float32)
            X = ((X - mean) / scale).reshape(data["X"][test].shape)
            probabilities.append(predict_temporal(model, X, device))
        else:
            bundle = joblib.load(MODEL_DIR / f"{name}.joblib")
            X = pool_features(data["X"][test], bundle["pooling"])
            X = bundle["scaler"].transform(X)
            classifier = bundle["classifier"]
            if hasattr(classifier, "predict_proba"):
                probabilities.append(classifier.predict_proba(X)[:, 1])
            else:
                probabilities.append(1.0 / (1.0 + np.exp(-classifier.decision_function(X))))
    probability = np.mean(np.stack(probabilities), axis=0)
    probability_positive = positive_probabilities(probability)
    metrics = metrics_with_probabilities(
        data["y"][test], probability, data["groups"][test], threshold
    )
    predicted = indices_for(probability, threshold)
    labels, _, _ = pp.load_manifests()
    test_labels = labels[labels["split"] == "test"].reset_index(drop=True)
    prediction_rows = pd.DataFrame(
        {
            "video_path": test_labels["video_path"],
            "true_label": np.asarray(CLASS_NAMES)[data["y"][test]],
            "predicted_label": np.asarray(CLASS_NAMES)[predicted],
            "probability_shoplifting": probability_positive,
            "threshold": threshold,
            "source_group": test_labels["source_group"],
        }
    )
    prediction_rows.to_csv(
        RESULTS_DIR / "final_test_predictions.csv", index=False, lineterminator="\n"
    )

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    confusion = np.asarray(metrics["confusion_matrix"])
    figure, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(confusion, cmap="Blues")
    axis.set_xticks([0, 1], CLASS_NAMES)
    axis.set_yticks([0, 1], CLASS_NAMES)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(confusion[row, column]), ha="center", va="center")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(FIGURE_DIR / "final_confusion_matrix.png", dpi=150)
    plt.close(figure)

    errors = []
    error_indices = np.flatnonzero(predicted != data["y"][test])
    for index in error_indices:
        meta = test_labels.iloc[index]
        confidence = max(
            float(probability_positive[index]), 1.0 - float(probability_positive[index])
        )
        errors.append(
            {
                "video_path": meta["video_path"],
                "true_label": CLASS_NAMES[int(data["y"][test][index])],
                "predicted_label": CLASS_NAMES[int(predicted[index])],
                "confidence": round(confidence, 4),
                "probability_shoplifting": round(float(probability_positive[index]), 4),
                "source_group": meta["source_group"],
                "duration_s": float(meta["duration_s"]),
                "frame_count": int(meta["frame_count"]),
                "frame_brightness": round(
                    float(
                        decode_uniform_frames(
                            PROJECT_ROOT / str(meta["video_path"]), 8
                        ).mean()
                        / 255.0
                    ),
                    4,
                ),
                "mixed_label_group": "",
            }
        )
    mixed_groups = labels.groupby("source_group")["label"].nunique()
    errors_frame = pd.DataFrame(errors)
    if not errors_frame.empty:
        errors_frame["mixed_label_group"] = errors_frame["source_group"].map(
            lambda group: group if mixed_groups.get(group, 0) > 1 else ""
        )
        errors_frame["hypothesis"] = errors_frame.apply(heuristic_hypothesis, axis=1)
        errors_frame.to_csv(RESULTS_DIR / "final_error_analysis.csv", index=False, lineterminator="\n")
        for position, index in enumerate(error_indices[:5]):
            make_frame_strip(
                PROJECT_ROOT / str(test_labels.iloc[index]["video_path"]),
                FIGURE_DIR / f"error_{position + 1}.png",
            )
    write_json(
        FINAL_METRICS_JSON,
        {
            "timestamp": utc_now(),
            "selected": selected,
            "feature_file": feature_path.name,
            "threshold": threshold,
            "metrics": metrics,
            "n_videos": int(test.sum()),
            "n_groups": int(len(set(data["groups"][test]))),
            "test_set_used_for_selection": False,
            "model_retrained_after_test": False,
        },
    )
    write_json(
        FINAL_LOCK_JSON,
        {
            "timestamp": utc_now(),
            "selected": selected,
            "metrics_file": FINAL_METRICS_JSON.name,
            "feature_file": feature_path.name,
        },
    )
    print_table(
        "Final held-out test result (one evaluation)",
        [
            {
                "accuracy": f"{metrics['accuracy']:.4f}",
                "balanced_accuracy": f"{metrics['balanced_accuracy']:.4f}",
                "macroF1": f"{metrics['f1_macro']:.4f}",
                "ROC-AUC": f"{metrics['roc_auc']:.4f}",
                "threshold": f"{threshold:.3f}",
                "errors": len(error_indices),
            }
        ],
    )


def report(args) -> None:
    experiments = pd.read_csv(EXPERIMENTS_CSV)
    print_table("All logged experiments", experiments.to_dict("records"))
    if FINAL_METRICS_JSON.exists():
        metrics = read_json(FINAL_METRICS_JSON)["metrics"]
        print_table(
            "Final test metrics",
            [
                {
                    "accuracy": f"{metrics['accuracy']:.4f}",
                    "balanced_accuracy": f"{metrics['balanced_accuracy']:.4f}",
                    "macroF1": f"{metrics['f1_macro']:.4f}",
                    "ROC-AUC": f"{metrics['roc_auc']:.4f}",
                }
            ],
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract")
    extract.add_argument("--frames", type=int, default=16)
    extract.add_argument(
        "--backbone",
        choices=["resnet18", "resnet50", "convnext_tiny", "r3d_18", "mvit_v1_b"],
        default="resnet50",
    )
    extract.add_argument("--device", default="auto")
    extract.add_argument("--batch-size", type=int, default=128)
    extract.add_argument("--chunk-size", type=int, default=64)
    extract.add_argument("--use-cache", action="store_true")
    extract.set_defaults(func=extract_features)

    linear = subparsers.add_parser("linear")
    linear.add_argument("--name", required=True)
    linear.add_argument("--features", required=True)
    linear.add_argument("--classifier", choices=["logreg", "linsvc"], default="logreg")
    linear.add_argument("--pooling", choices=["mean_std", "mean_std_max"], default="mean_std")
    linear.add_argument("--c", type=float, default=0.01)
    linear.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    linear.add_argument("--seed", type=int, default=42)
    linear.add_argument("--notes", default="")
    linear.set_defaults(func=fit_linear)

    temporal = subparsers.add_parser("temporal")
    temporal.add_argument("--name", required=True)
    temporal.add_argument("--features", required=True)
    temporal.add_argument("--architecture", choices=["attention_mil", "gru", "tcn"], default="gru")
    temporal.add_argument("--hidden-dim", type=int, default=256)
    temporal.add_argument("--num-layers", type=int, default=1)
    temporal.add_argument("--dropout", type=float, default=0.3)
    temporal.add_argument("--epochs", type=int, default=30)
    temporal.add_argument("--patience", type=int, default=10)
    temporal.add_argument("--batch-size", type=int, default=32)
    temporal.add_argument("--lr", type=float, default=0.001)
    temporal.add_argument("--weight-decay", type=float, default=0.0001)
    temporal.add_argument("--label-smoothing", type=float, default=0.05)
    temporal.add_argument("--noise-std", type=float, default=0.02)
    temporal.add_argument("--frame-dropout", type=float, default=0.1)
    temporal.add_argument("--temporal-shift", type=int, default=1)
    temporal.add_argument("--mixup", type=float, default=0.1)
    temporal.add_argument("--seed", type=int, default=42)
    temporal.add_argument("--device", default="auto")
    temporal.add_argument("--notes", default="")
    temporal.set_defaults(func=train_temporal)

    cv = subparsers.add_parser("cv")
    cv.add_argument("--name", required=True)
    cv.add_argument("--features", required=True)
    cv.add_argument("--architecture", choices=["attention_mil", "gru", "tcn"], default="gru")
    cv.add_argument("--hidden-dim", type=int, default=256)
    cv.add_argument("--dropout", type=float, default=0.3)
    cv.add_argument("--epochs", type=int, default=12)
    cv.add_argument("--batch-size", type=int, default=32)
    cv.add_argument("--lr", type=float, default=0.001)
    cv.add_argument("--weight-decay", type=float, default=0.0001)
    cv.add_argument("--label-smoothing", type=float, default=0.05)
    cv.add_argument("--noise-std", type=float, default=0.02)
    cv.add_argument("--frame-dropout", type=float, default=0.1)
    cv.add_argument("--temporal-shift", type=int, default=1)
    cv.add_argument("--mixup", type=float, default=0.1)
    cv.add_argument("--folds", type=int, default=5)
    cv.add_argument("--seed", type=int, default=42)
    cv.add_argument("--device", default="auto")
    cv.add_argument("--notes", default="")
    cv.set_defaults(func=run_cv)

    ensemble = subparsers.add_parser("ensemble")
    ensemble.add_argument("--name", required=True)
    ensemble.add_argument("--models", required=True)
    ensemble.add_argument("--notes", default="")
    ensemble.set_defaults(func=build_ensemble)

    select = subparsers.add_parser("select")
    select.set_defaults(func=select_best)

    final = subparsers.add_parser("final")
    final.add_argument("--device", default="auto")
    final.add_argument("--force", action="store_true")
    final.set_defaults(func=finalize)

    summary = subparsers.add_parser("report")
    summary.set_defaults(func=report)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
