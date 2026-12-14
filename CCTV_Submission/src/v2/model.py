from __future__ import annotations

import random

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from src.temporal_model import TemporalVideoClassifier
from src.v2.paths import (
    BATCH_SIZE,
    DROPOUT,
    EPOCHS,
    FRAME_DROPOUT,
    HIDDEN_DIM,
    LABEL_SMOOTHING,
    LR,
    MIXUP,
    NOISE_STD,
    NUM_LAYERS,
    PATIENCE,
    TEMPORAL_SHIFT,
    WEIGHT_DECAY,
)


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def valid_frames(X: np.ndarray, lengths: np.ndarray, indices: np.ndarray | None = None) -> np.ndarray:
    if indices is None:
        indices = np.arange(len(X))
    return np.concatenate([X[index, : int(lengths[index])] for index in indices], axis=0)


def fit_scaler(X: np.ndarray, lengths: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    frames = valid_frames(X, lengths, indices)
    scaler = StandardScaler().fit(frames)
    return scaler.mean_.astype(np.float32), scaler.scale_.astype(np.float32)


def scale_sequences(X: np.ndarray, lengths: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    scaled = np.zeros_like(X, dtype=np.float32)
    for index in range(len(X)):
        length = int(lengths[index])
        scaled[index, :length] = (X[index, :length] - mean) / scale
    return scaled


class SequenceDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, lengths: np.ndarray, augment: bool, noise_std: float, frame_dropout: float, temporal_shift: int):
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.augment = bool(augment)
        self.noise_std = float(noise_std)
        self.frame_dropout = float(frame_dropout)
        self.temporal_shift = int(temporal_shift)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, index: int):
        length = int(self.lengths[index])
        sequence = np.array(self.X[index, :length], copy=True)
        if self.augment:
            if self.noise_std > 0:
                sequence = sequence + np.random.normal(0.0, self.noise_std, size=sequence.shape).astype(np.float32)
            if self.frame_dropout > 0 and length > 1:
                keep = np.random.random(length) >= self.frame_dropout
                if keep.any():
                    sequence = sequence[keep]
            if self.temporal_shift > 0 and len(sequence) > 2:
                sequence = np.roll(sequence, shift=random.randint(-self.temporal_shift, self.temporal_shift), axis=0)
        return torch.from_numpy(np.asarray(sequence, dtype=np.float32)), torch.tensor(int(self.y[index]), dtype=torch.long), int(index)


def collate_sequences(batch):
    sequences, labels, row_indices = zip(*batch)
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    frames = int(lengths.max())
    dim = int(sequences[0].shape[1])
    padded = torch.zeros((len(sequences), frames, dim), dtype=torch.float32)
    mask = torch.zeros(len(sequences), frames, dtype=torch.bool)
    for index, sequence in enumerate(sequences):
        padded[index, : len(sequence)] = sequence
        mask[index, : len(sequence)] = True
    return padded, mask, torch.stack(labels), lengths, torch.as_tensor(row_indices, dtype=torch.long)


def _sample_weights(y: np.ndarray, groups: np.ndarray | None, mode: str) -> np.ndarray:
    counts = np.bincount(y, minlength=2).astype(np.float64)
    class_weights = counts.sum() / (2.0 * np.maximum(counts, 1.0))
    per_row = class_weights[y]
    if mode == "balanced":
        return per_row / max(float(np.mean(per_row)), 1.0e-12)
    if groups is None:
        raise ValueError("group labels are required for group-aware weighting")
    groups = np.asarray([str(value) for value in groups], dtype=object)
    group_sizes = np.asarray([float(np.sum(groups == group)) for group in groups], dtype=np.float64)
    inverse = 1.0 / np.maximum(group_sizes, 1.0)
    inverse = inverse / max(float(np.mean(inverse)), 1.0e-12)
    combined = per_row * inverse
    return combined / max(float(np.mean(combined)), 1.0e-12)


def build_model(input_dim: int, seed: int, device: torch.device) -> TemporalVideoClassifier:
    set_seed(seed)
    return TemporalVideoClassifier(
        input_dim=int(input_dim),
        architecture="gru",
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)


def _groupdro_loss(per_sample: torch.Tensor, sample_groups: np.ndarray) -> torch.Tensor:
    losses = []
    for group in np.unique(sample_groups):
        selected = torch.from_numpy(sample_groups == group).to(per_sample.device)
        if selected.any():
            losses.append(torch.mean(per_sample[selected]))
    stacked = torch.stack(losses)
    focus = torch.softmax(stacked.detach(), dim=0)
    return torch.sum(focus * stacked)


def train_model(
    X: np.ndarray,
    y: np.ndarray,
    lengths: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray | None,
    seed: int,
    device: torch.device,
    groups: np.ndarray | None = None,
    weighting: str = "balanced",
    epochs: int = EPOCHS,
    patience: int = PATIENCE,
    augment: bool = True,
    noise_std: float = NOISE_STD,
    frame_dropout: float = FRAME_DROPOUT,
    temporal_shift: int = TEMPORAL_SHIFT,
    mixup: float = MIXUP,
) -> dict:
    train_idx = np.asarray(train_idx, dtype=np.int64)
    mean, scale = fit_scaler(X, lengths, train_idx)
    X_scaled = scale_sequences(X, lengths, mean, scale)
    weights = _sample_weights(y[train_idx], groups[train_idx] if groups is not None else None, "balanced" if weighting == "groupdro" else weighting)
    full_weights = np.zeros(len(X), dtype=np.float32)
    full_weights[train_idx] = weights
    model = build_model(X.shape[2], seed, device)
    loader = DataLoader(
        SequenceDataset(X_scaled, y, lengths, augment, noise_std, frame_dropout, temporal_shift),
        batch_size=BATCH_SIZE,
        sampler=torch.utils.data.SubsetRandomSampler([int(index) for index in train_idx], generator=torch.Generator().manual_seed(int(seed))),
        num_workers=0,
        collate_fn=collate_sequences,
    )
    criterion = nn.CrossEntropyLoss(reduction="none", label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(int(epochs), 1))
    best_state = None
    best_key = (-1.0, -1.0)
    best_epoch = 1
    bad_epochs = 0
    history = []
    for epoch in range(1, int(epochs) + 1):
        model.train()
        total_loss = 0.0
        batch_count = 0
        for x, mask, targets, sequence_lengths, row_indices in loader:
            x = x.to(device)
            mask = mask.to(device)
            targets = targets.to(device)
            row_indices = row_indices.cpu().numpy()
            if mixup > 0 and len(targets) > 1 and random.random() < 0.5:
                lam = float(np.random.beta(mixup, mixup))
                lam = max(lam, 1.0 - lam)
                permutation = torch.randperm(len(targets), device=device)
                x = lam * x + (1.0 - lam) * x[permutation]
                target_b = targets[permutation]
            else:
                lam = 1.0
                target_b = targets
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, mask=mask, lengths=sequence_lengths)
            base_loss = criterion(logits, targets)
            mixed_loss = criterion(logits, target_b)
            per_sample = lam * base_loss + (1.0 - lam) * mixed_loss
            if weighting == "groupdro" and groups is not None:
                all_groups = np.asarray([str(value) for value in groups], dtype=object)
                batch_groups = all_groups[row_indices]
                loss = _groupdro_loss(per_sample, batch_groups)
            else:
                batch_weights = torch.from_numpy(full_weights[row_indices]).to(device)
                loss = torch.mean(per_sample * batch_weights)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(targets)
            batch_count += 1
        scheduler.step()
        record = {"epoch": epoch, "train_loss": round(total_loss / max(batch_count, 1), 6)}
        if val_idx is not None:
            probabilities, logits = predict_model(model, X_scaled, lengths, val_idx, device)
            predicted = (probabilities[:, 1] >= 0.5).astype(np.int64)
            accuracy = float(np.mean(predicted == y[val_idx]))
            from sklearn.metrics import f1_score
            f1 = float(f1_score(y[val_idx], predicted, average="macro", zero_division=0))
            record.update({"val_accuracy": round(accuracy, 6), "val_f1_macro": round(f1, 6)})
            key = (round(accuracy, 10), round(f1, 10))
            if key > best_key:
                best_key = key
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                best_epoch = epoch
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    history.append(record)
                    break
        else:
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            best_epoch = epoch
        history.append(record)
    model.load_state_dict(best_state)
    return {
        "state_dict": best_state,
        "scaler_mean": mean,
        "scaler_scale": scale,
        "best_epoch": best_epoch,
        "history": history,
        "model": model,
        "input_dim": int(X.shape[2]),
    }


def predict_model(model, X: np.ndarray, lengths: np.ndarray, indices: np.ndarray, device: torch.device, batch_size: int = 64, tta_shifts: tuple[int, ...] = ()) -> tuple[np.ndarray, np.ndarray]:
    indices = np.asarray(indices, dtype=np.int64)
    shifts = (0,) if not tta_shifts else tuple(int(value) for value in tta_shifts)
    probability_batches = []
    logit_batches = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            rows = indices[start : start + batch_size]
            sequences = []
            for row in rows:
                length = int(lengths[row])
                sequences.append(X[row, :length].copy())
            max_length = max(len(sequence) for sequence in sequences)
            padded = np.zeros((len(sequences), max_length, X.shape[2]), dtype=np.float32)
            mask = np.zeros((len(sequences), max_length), dtype=np.bool_)
            for position, sequence in enumerate(sequences):
                padded[position, : len(sequence)] = sequence
                mask[position, : len(sequence)] = True
            prob_sum = np.zeros((len(rows), 2), dtype=np.float64)
            logit_sum = np.zeros((len(rows), 2), dtype=np.float64)
            for shift in shifts:
                view = np.roll(padded, shift=shift, axis=1) if shift else padded
                logits = model(torch.from_numpy(view).to(device), mask=torch.from_numpy(mask).to(device), lengths=torch.from_numpy(mask.sum(axis=1).astype(np.int64)))
                probabilities = torch.softmax(logits.float(), dim=1).cpu().numpy()
                prob_sum += probabilities
                logit_sum += logits.float().cpu().numpy()
            probability_batches.append((prob_sum / len(shifts)).astype(np.float32))
            logit_batches.append((logit_sum / len(shifts)).astype(np.float32))
    return np.concatenate(probability_batches), np.concatenate(logit_batches)


def restore_model(state: dict, seed: int, device: torch.device) -> TemporalVideoClassifier:
    model = build_model(int(state["input_dim"]), seed, device)
    model.load_state_dict(state["state_dict"])
    return model
