from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import preprocess as pp
from src.config import CLASS_NAMES
from src.train import compute_metrics
from experiments.finetune_accuracy import train_finetune as ft

EXPERIMENT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = EXPERIMENT_DIR / "outputs"
SMOKE_DIR = OUTPUT_DIR / "smoke"
FULL_DIR = OUTPUT_DIR / "full"


class ResNet50VideoModel(nn.Module):
    def __init__(self, backbone, hidden_dim, dropout, num_classes=2):
        super().__init__()
        self.backbone = backbone
        self.frame_norm = nn.LayerNorm(2048)
        self.projection = nn.Sequential(
            nn.Linear(2048, int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.pool = ft.GatedAttentionPool(int(hidden_dim))
        self.head = nn.Sequential(
            nn.LayerNorm(int(hidden_dim)),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), int(num_classes)),
        )

    def forward(self, x, mask):
        batch, frames = x.shape[:2]
        features = self.backbone(x.reshape(batch * frames, *x.shape[2:]))
        features = features.reshape(batch, frames, -1)
        hidden = self.projection(self.frame_norm(features))
        pooled = self.pool(hidden, mask)
        return self.head(pooled)


def build_model(model_cfg, device, unfreeze_layer="layer4"):
    weights = ResNet50_Weights[model_cfg["weights"]]
    backbone = resnet50(weights=weights)
    backbone.fc = nn.Identity()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    layer = getattr(backbone, unfreeze_layer, None)
    if layer is None:
        raise ValueError(f"Unknown ResNet50 layer: {unfreeze_layer}")
    for parameter in layer.parameters():
        parameter.requires_grad_(True)
    for module in backbone.modules():
        if isinstance(module, nn.BatchNorm2d) and all(
            not parameter.requires_grad for parameter in module.parameters()
        ):
            module.eval()
    model = ResNet50VideoModel(
        backbone,
        hidden_dim=int(model_cfg["hidden_dim"]),
        dropout=float(model_cfg["dropout"]),
        num_classes=len(CLASS_NAMES),
    ).to(device)
    return model


def load_frames(labels, data_cfg):
    n_frames = int(data_cfg["frames_per_video"])
    frame_size = int(data_cfg["frame_size"])
    resize_size = int(data_cfg["resize_size"])
    frames = np.zeros((len(labels), n_frames, frame_size, frame_size, 3), dtype=np.uint8)
    started = time.perf_counter()
    for position, row in enumerate(labels.itertuples(index=False)):
        array, _ = ft.decode_frames(
            PROJECT_ROOT / row.video_path, n_frames, resize_size, frame_size
        )
        if array.shape[0] != n_frames:
            raise RuntimeError(f"Expected {n_frames} frames for {row.video_path}")
        frames[position] = array
        if (position + 1) % 100 == 0 or position + 1 == len(labels):
            print(f"  decoded {position + 1}/{len(labels)} training/validation videos", flush=True)
    print(f"  frame decoding seconds: {time.perf_counter() - started:.2f}", flush=True)
    return frames


@torch.inference_mode()
def predict_loader(model, loader, device, tta=False, amp=True):
    model.eval()
    probabilities = []
    labels = []
    for x, mask, y in loader:
        x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=bool(amp) and device.type == "cuda",
        ):
            logits = model(x, mask)
            if tta:
                logits = (logits + model(torch.flip(x, dims=(3,)), mask)) / 2.0
        probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probabilities, axis=0), np.concatenate(labels, axis=0)


def evaluate_probabilities(y_index, probabilities, groups, threshold=0.5):
    predicted = (np.asarray(probabilities)[:, 1] >= float(threshold)).astype(np.int64)
    names = np.asarray(CLASS_NAMES)
    metrics = compute_metrics(names[np.asarray(y_index)], names[predicted])
    metrics["roc_auc"] = float(roc_auc_score(np.asarray(y_index), probabilities[:, 1]))
    metrics["group_balanced_error"] = ft.group_balanced_error(
        np.asarray(y_index), predicted, np.asarray(groups)
    )
    metrics["threshold"] = float(threshold)
    return metrics


def epoch_row(epoch, train_loss, metrics, seconds, memory_mb):
    per_class = metrics["per_class"]
    return {
        "epoch": int(epoch),
        "train_loss": round(float(train_loss), 6),
        "accuracy": round(float(metrics["accuracy"]), 6),
        "balanced_accuracy": round(float(metrics["balanced_accuracy"]), 6),
        "f1_macro": round(float(metrics["f1_macro"]), 6),
        "roc_auc": round(float(metrics["roc_auc"]), 6),
        "precision_Normal": round(float(per_class["Normal"]["precision"]), 6),
        "recall_Normal": round(float(per_class["Normal"]["recall"]), 6),
        "precision_Shoplifting": round(float(per_class["Shoplifting"]["precision"]), 6),
        "recall_Shoplifting": round(float(per_class["Shoplifting"]["recall"]), 6),
        "group_balanced_error": round(float(metrics["group_balanced_error"]), 6),
        "seconds": round(float(seconds), 2),
        "max_gpu_memory_mb": round(float(memory_mb), 1),
    }


def train_model(model_cfg, train_cfg, frames, train_rows, val_rows, y_used, groups_used, seed, device, amp):
    ft.set_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = build_model(model_cfg, device)
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = (
        list(model.frame_norm.parameters())
        + list(model.projection.parameters())
        + list(model.pool.parameters())
        + list(model.head.parameters())
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": float(train_cfg["lr_backbone"])},
            {"params": head_params, "lr": float(train_cfg["lr_head"])},
        ],
        weight_decay=float(train_cfg["weight_decay"]),
    )
    epochs = int(train_cfg["epochs"])
    scheduler = ft.build_scheduler(optimizer, epochs, int(train_cfg.get("warmup_epochs", 0)))
    weights = ft.class_weights(
        y_used, train_rows, len(CLASS_NAMES), device, bool(train_cfg.get("class_weighted", False))
    )
    criterion = nn.CrossEntropyLoss(
        weight=weights, label_smoothing=float(train_cfg["label_smoothing"])
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    augment_cfg = None
    if bool(train_cfg.get("augment", True)):
        augment_cfg = {
            "color_jitter": float(train_cfg.get("color_jitter", 0.0)),
            "random_erasing_prob": float(train_cfg.get("random_erasing_prob", 0.0)),
            "frame_dropout": float(train_cfg.get("frame_dropout", 0.0)),
        }
    train_loader = ft.make_loader(
        frames, train_rows, y_used[train_rows], int(train_cfg["batch_size"]), seed + 11, True, augment_cfg
    )
    val_loader = ft.make_loader(
        frames, val_rows, y_used[val_rows], int(train_cfg["eval_batch_size"]), seed + 13, False, None
    )
    best_key = (-1.0, -1.0, -1.0)
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 1
    best_metrics = None
    bad_epochs = 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_rows = 0
        for x, mask, y in train_loader:
            x = x.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x, mask, y, mixed = ft.mixup_batch(x, mask, y, float(train_cfg.get("mixup_alpha", 0.0)))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp
            ):
                logits = model(x, mask)
                if mixed is None:
                    loss = criterion(logits, y)
                else:
                    y_permuted, lam = mixed
                    loss = lam * criterion(logits, y) + (1.0 - lam) * criterion(logits, y_permuted)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["max_grad_norm"]))
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach()) * len(y)
            total_rows += len(y)
        scheduler.step()
        probabilities, labels = predict_loader(
            model, val_loader, device, tta=bool(train_cfg.get("tta", False)), amp=amp
        )
        metrics = evaluate_probabilities(y_used[val_rows], probabilities, groups_used[val_rows])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        row = epoch_row(
            epoch, total_loss / max(total_rows, 1), metrics, time.perf_counter() - epoch_started, memory_mb
        )
        history.append(row)
        key = (
            round(float(metrics["f1_macro"]), 10),
            round(float(metrics["accuracy"]), 10),
            round(float(metrics["balanced_accuracy"]), 10),
        )
        print(
            f"  epoch {epoch:02d} loss={row['train_loss']:.4f} "
            f"acc={row['accuracy']:.4f} bal={row['balanced_accuracy']:.4f} "
            f"f1={row['f1_macro']:.4f} auc={row['roc_auc']:.4f} "
            f"pN={row['precision_Normal']:.3f} rN={row['recall_Normal']:.3f} "
            f"pS={row['precision_Shoplifting']:.3f} rS={row['recall_Shoplifting']:.3f} "
            f"sec={row['seconds']:.1f} mem={row['max_gpu_memory_mb']:.0f}MB",
            flush=True,
        )
        if key > best_key:
            best_key = key
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            best_metrics = metrics
            best_probabilities = probabilities
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= int(train_cfg["patience"]):
                print(f"  early stopping at epoch {epoch}", flush=True)
                break
    model.load_state_dict(best_state)
    elapsed = time.perf_counter() - started
    return {
        "model": model,
        "state_dict": best_state,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "best_probabilities": best_probabilities,
        "history": history,
        "elapsed_seconds": round(elapsed, 2),
    }


def balanced_subset(rows, y_used, n_per_class):
    chosen = []
    for label in (0, 1):
        candidates = rows[y_used[rows] == label]
        if len(candidates) < n_per_class:
            raise RuntimeError(f"Not enough videos for smoke subset, class={label}")
        chosen.extend(candidates[:n_per_class].tolist())
    return np.array(sorted(chosen), dtype=np.int64)


def save_confusion_matrix(metrics, path):
    matrix = np.asarray(metrics["confusion_matrix"])
    figure, axis = plt.subplots(figsize=(4.5, 3.6))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], CLASS_NAMES)
    axis.set_yticks([0, 1], CLASS_NAMES)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title("Validation confusion matrix")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center", fontsize=12)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def write_report(path, payload):
    metrics = payload["best_metrics"]
    per_class = metrics["per_class"]
    lines = [
        "# ResNet50 partial fine-tuning report",
        "",
        f"Experiment: `{payload['experiment_name']}`",
        f"Created: `{payload['created_utc']}`",
        "",
        "## Protocol",
        "",
        "- ImageNet-pretrained ResNet50; layers 1-3 frozen; layer 4 and classifier head trainable.",
        "- Train split only for optimisation; validation split only for early stopping and metrics.",
        "- Test split was not decoded and was not used for training, checkpoint selection, or tuning.",
        "- Checkpoint selected by validation macro-F1, then accuracy, then balanced accuracy.",
        "",
        "## Result",
        "",
        f"- Best epoch: **{payload['best_epoch']}**",
        f"- Training + validation time: **{payload['training_seconds']:.2f} s**",
        f"- Validation accuracy: **{metrics['accuracy']:.6f}**",
        f"- Validation balanced accuracy: **{metrics['balanced_accuracy']:.6f}**",
        f"- Validation macro F1: **{metrics['f1_macro']:.6f}**",
        f"- Validation ROC-AUC: **{metrics['roc_auc']:.6f}**",
        f"- Validation threshold: **{metrics['threshold']:.3f}**",
        f"- Group-balanced error: **{metrics['group_balanced_error']:.6f}**",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
        f"| Normal | {per_class['Normal']['precision']:.6f} | {per_class['Normal']['recall']:.6f} | {per_class['Normal']['f1']:.6f} | {per_class['Normal']['support']} |",
        f"| Shoplifting | {per_class['Shoplifting']['precision']:.6f} | {per_class['Shoplifting']['recall']:.6f} | {per_class['Shoplifting']['f1']:.6f} | {per_class['Shoplifting']['support']} |",
        "",
        "## Comparison",
        "",
        "| Model | Split | Accuracy | Balanced acc | Macro F1 |",
        "|---|---|---:|---:|---:|",
        f"| Frozen ResNet18 + LinearSVC | validation | 0.780700 | 0.784400 | 0.780500 |",
        f"| Frozen ResNet18 + LinearSVC | held-out test | 0.737300 | 0.733200 | 0.734100 |",
        f"| This partial-finetuned ResNet50 | validation | {metrics['accuracy']:.6f} | {metrics['balanced_accuracy']:.6f} | {metrics['f1_macro']:.6f} |",
        "",
        "The test comparison is historical context only. No new final test was run.",
        "",
        f"Command: `{payload['command']}`",
        "",
        "Artifacts: `config.json`, `metrics.json`, `epoch_log.csv`, `validation_predictions.csv`, `confusion_matrix.png`, `best.pt`.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Single partial ResNet50 fine-tuning experiment")
    parser.add_argument("--config", default=str(EXPERIMENT_DIR / "config.json"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke-then-full", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--smoke-batch-size", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args(argv)

    config = ft.read_json(Path(args.config))
    train_cfg = copy.deepcopy(config["training"])
    if args.batch_size:
        train_cfg["batch_size"] = int(args.batch_size)
    if args.epochs:
        train_cfg["epochs"] = int(args.epochs)
    amp = bool(train_cfg.get("amp", True)) and not args.no_amp
    device = ft.resolve_device(args.device)
    ft.set_seed(int(config["seed"]))
    started = time.perf_counter()

    labels, split_manifest, split_map = pp.load_manifests()
    if not split_manifest["test_set"]["locked"]:
        raise RuntimeError("Refusing to run: test set is not locked")
    frame = labels.loc[labels["readable"]].sort_values("video_path").reset_index(drop=True)
    if set(frame["video_path"]) != set(split_map):
        raise RuntimeError("Split manifest and readable labels disagree")
    splits = frame["split"].astype(str).to_numpy()
    groups = frame["source_group"].astype(str).to_numpy()
    y = frame["label"].astype(str).to_numpy()
    names = np.asarray(CLASS_NAMES)
    y_index = np.zeros(len(y), dtype=np.int64)
    for label_index, name in enumerate(names):
        y_index[y == name] = label_index
    indices = {name: np.where(splits == name)[0] for name in ("train", "validation", "test")}
    for left in indices:
        for right in indices:
            if left < right and set(groups[indices[left]]) & set(groups[indices[right]]):
                raise RuntimeError(f"Group overlap between {left} and {right}")
    print(
        f"Leakage verification: videos={len(frame)} "
        f"train/val/test={len(indices['train'])}/{len(indices['validation'])}/{len(indices['test'])} "
        f"device={device} amp={amp}",
        flush=True,
    )

    used_positions = np.concatenate([indices["train"], indices["validation"]])
    used_labels = frame.iloc[used_positions].reset_index(drop=True)
    position_to_row = {int(position): row for row, position in enumerate(used_positions)}
    train_rows = np.array([position_to_row[int(position)] for position in indices["train"]], dtype=np.int64)
    val_rows = np.array([position_to_row[int(position)] for position in indices["validation"]], dtype=np.int64)
    y_used = y_index[used_positions]
    groups_used = groups[used_positions]
    frames = load_frames(used_labels, config["data"])

    if args.smoke_only or args.smoke_then_full:
        smoke_train = balanced_subset(train_rows, y_used, 8)
        smoke_val = balanced_subset(val_rows, y_used, 4)
        smoke_cfg = copy.deepcopy(train_cfg)
        smoke_cfg["batch_size"] = int(args.smoke_batch_size)
        smoke_cfg["epochs"] = 1
        smoke_cfg["patience"] = 1
        print(
            f"Smoke test: train={len(smoke_train)} val={len(smoke_val)} "
            f"batch={smoke_cfg['batch_size']} epochs=1",
            flush=True,
        )
        smoke_result = train_model(
            config["model"], smoke_cfg, frames, smoke_train, smoke_val, y_used, groups_used,
            int(config["seed"]), device, amp,
        )
        SMOKE_DIR.mkdir(parents=True, exist_ok=True)
        ft.write_json(SMOKE_DIR / "metrics.json", {
            "best_epoch": smoke_result["best_epoch"],
            "best_metrics": smoke_result["best_metrics"],
            "history": smoke_result["history"],
            "elapsed_seconds": smoke_result["elapsed_seconds"],
            "batch_size": smoke_cfg["batch_size"],
            "amp": amp,
        })
        print(
            f"Smoke passed: acc={smoke_result['best_metrics']['accuracy']:.4f} "
            f"f1={smoke_result['best_metrics']['f1_macro']:.4f} "
            f"seconds={smoke_result['elapsed_seconds']:.2f}",
            flush=True,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if args.smoke_only:
            print(f"Smoke-only complete: {SMOKE_DIR}", flush=True)
            return 0

    FULL_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"Full run: train={len(train_rows)} val={len(val_rows)} "
        f"batch={train_cfg['batch_size']} epochs={train_cfg['epochs']} patience={train_cfg['patience']}",
        flush=True,
    )
    result = train_model(
        config["model"], train_cfg, frames, train_rows, val_rows, y_used, groups_used,
        int(config["seed"]), device, amp,
    )
    checkpoint = {
        "experiment_name": config["experiment_name"],
        "config": config,
        "training_config": train_cfg,
        "seed": int(config["seed"]),
        "best_epoch": result["best_epoch"],
        "frames_per_video": int(config["data"]["frames_per_video"]),
        "class_names": list(CLASS_NAMES),
        "unfrozen_layer": "layer4",
        "state_dict": {key: value.detach().cpu() for key, value in result["state_dict"].items()},
    }
    torch.save(checkpoint, FULL_DIR / "best.pt")
    pd.DataFrame(result["history"]).to_csv(FULL_DIR / "epoch_log.csv", index=False, lineterminator="\n")
    metrics = result["best_metrics"]
    probabilities = result["best_probabilities"]
    predicted = (probabilities[:, 1] >= metrics["threshold"]).astype(np.int64)
    validation_paths = frame["video_path"].to_numpy()[used_positions[val_rows]]
    validation_groups = groups_used[val_rows]
    validation_true = y_used[val_rows]
    pd.DataFrame(
        {
            "video_path": validation_paths,
            "source_group": validation_groups,
            "true_label": names[validation_true],
            "predicted_label": names[predicted],
            "prob_Normal": probabilities[:, 0],
            "prob_Shoplifting": probabilities[:, 1],
            "correct": validation_true == predicted,
        }
    ).to_csv(FULL_DIR / "validation_predictions.csv", index=False, lineterminator="\n")
    save_confusion_matrix(metrics, FULL_DIR / "confusion_matrix.png")
    command = (
        f"python experiments/resnet50_partial_finetune/train_partial_resnet50.py "
        f"--device {args.device}"
    )
    payload = {
        "experiment_name": config["experiment_name"],
        "created_utc": ft.utc_now(),
        "config": config,
        "config_sha256": ft.sha256_file(Path(args.config)),
        "labels_sha256": ft.sha256_file(pp.LABELS_CSV),
        "splits_sha256": ft.sha256_file(pp.SPLITS_JSON),
        "device": str(device),
        "amp": bool(amp),
        "seed": int(config["seed"]),
        "best_epoch": int(result["best_epoch"]),
        "best_metrics": metrics,
        "training_seconds": float(result["elapsed_seconds"]),
        "total_seconds": round(time.perf_counter() - started, 2),
        "n_train_videos": int(len(train_rows)),
        "n_validation_videos": int(len(val_rows)),
        "n_test_videos_decoded": 0,
        "test_rows_used_for_training_or_selection": 0,
        "selection_rule": "validation macro-F1, then accuracy, then balanced accuracy",
        "command": command,
        "package_versions": {
            "torch": torch.__version__,
            "torchvision": __import__("torchvision").__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    ft.write_json(FULL_DIR / "metrics.json", payload)
    write_report(FULL_DIR / "report.md", payload)
    print(
        f"Full complete: epoch={result['best_epoch']} "
        f"acc={metrics['accuracy']:.4f} bal={metrics['balanced_accuracy']:.4f} "
        f"f1={metrics['f1_macro']:.4f} auc={metrics['roc_auc']:.4f} "
        f"seconds={result['elapsed_seconds']:.2f}",
        flush=True,
    )
    print(f"Artifacts: {FULL_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
