from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score

from src.v2.metrics import predict_labels


def _scores(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> tuple[float, float]:
    predicted = predict_labels(probabilities, threshold)
    accuracy = float(np.mean(predicted == y_true))
    f1 = float(f1_score(y_true, predicted, average="macro", zero_division=0))
    return accuracy, f1


def choose_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    best_threshold = 0.5
    best_score = (-1.0, -1.0)
    for threshold in np.linspace(0.05, 0.95, 181):
        score = _scores(y_true, probabilities, float(threshold))
        rounded = (round(score[0], 10), round(score[1], 10))
        if rounded > best_score:
            best_score = rounded
            best_threshold = float(threshold)
    return best_threshold


def logits_from_probabilities(probabilities: np.ndarray) -> np.ndarray:
    positive = np.clip(np.asarray(probabilities, dtype=float), 1.0e-6, 1.0 - 1.0e-6)
    if positive.ndim == 2:
        positive = positive[:, 1]
    log_positive = np.log(positive / (1.0 - positive))
    return np.column_stack([np.zeros(len(positive)), log_positive]).astype(np.float32)


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    logits = np.asarray(logits, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    if logits.shape != (len(y_true), 2):
        raise ValueError("logits must have shape (n, 2)")

    def objective(log_temperature: float) -> float:
        scaled = logits / np.exp(log_temperature)
        shifted = scaled - scaled.max(axis=1, keepdims=True)
        exponents = np.exp(shifted)
        probabilities = exponents / exponents.sum(axis=1, keepdims=True)
        selected = np.clip(probabilities[np.arange(len(y_true)), y_true], 1.0e-9, 1.0)
        return float(-np.mean(np.log(selected)))

    result = minimize_scalar(objective, bounds=(-2.0, 3.0), method="bounded")
    return float(np.exp(float(result.x)))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1.0e-6)
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exponents = np.exp(shifted)
    return (exponents / exponents.sum(axis=1, keepdims=True)).astype(np.float32)


def ensemble_probabilities(probabilities: list[np.ndarray], weights: list[float] | None = None) -> np.ndarray:
    if not probabilities:
        raise ValueError("at least one model is required")
    arrays = [np.asarray(value, dtype=np.float64) for value in probabilities]
    if any(array.shape != arrays[0].shape for array in arrays):
        raise ValueError("ensemble members must have identical shapes")
    if weights is None:
        weights = [1.0 / len(arrays)] * len(arrays)
    if len(weights) != len(arrays) or abs(sum(weights) - 1.0) > 1.0e-6:
        raise ValueError("weights must sum to 1")
    combined = sum(float(weight) * array for weight, array in zip(weights, arrays))
    return combined.astype(np.float32)
