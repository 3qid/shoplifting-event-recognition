from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def positive_probabilities(probabilities: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities)
    if values.ndim == 1:
        return values
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("probabilities must be 1D or have at least two columns")
    return values[:, 1]


def predict_labels(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    return (positive_probabilities(probabilities) >= float(threshold)).astype(np.int64)


def group_balanced_error(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> float:
    groups = np.asarray([str(value) for value in groups], dtype=object)
    errors = [float(np.mean(y_true[groups == group] != y_pred[groups == group])) for group in np.unique(groups)]
    return float(np.mean(errors)) if errors else 0.0


def metrics_from_probabilities(y_true: np.ndarray, probabilities: np.ndarray, groups: np.ndarray, threshold: float) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    positive = positive_probabilities(probabilities)
    predicted = predict_labels(probabilities, threshold)
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "precision_macro": float(precision_score(y_true, predicted, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, predicted, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, predicted, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, positive)) if len(np.unique(y_true)) == 2 else float("nan"),
        "fpr": float(fp / max(1, fp + tn)),
        "fnr": float(fn / max(1, fn + tp)),
        "group_balanced_error": group_balanced_error(y_true, predicted, groups),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "threshold": float(threshold),
    }


def summarize(values: list[dict], keys: list[str]) -> dict:
    out = {}
    for key in keys:
        array = np.asarray([float(row[key]) for row in values], dtype=float)
        out[f"{key}_mean"] = float(np.mean(array))
        out[f"{key}_std"] = float(np.std(array, ddof=1)) if len(array) > 1 else 0.0
    return out


def paired_comparison(baseline: list[dict], candidate: list[dict], keys: list[str]) -> dict:
    out = {}
    for key in keys:
        baseline_values = np.asarray([float(row[key]) for row in baseline], dtype=float)
        candidate_values = np.asarray([float(row[key]) for row in candidate], dtype=float)
        if len(baseline_values) != len(candidate_values):
            raise ValueError("paired comparison requires the same number of fold rows")
        diff = candidate_values - baseline_values
        if len(diff) < 2 or np.allclose(diff, diff[0]):
            t_stat, p_value = float("nan"), float("nan")
            try:
                w_stat, w_p = stats.wilcoxon(diff, zero_method="wilcox", correction=False)
                w_stat, w_p = float(w_stat), float(w_p)
            except Exception:
                w_stat, w_p = float("nan"), float("nan")
        else:
            t_stat, p_value = (float(value) for value in stats.ttest_rel(candidate_values, baseline_values))
            try:
                w_stat, w_p = (float(value) for value in stats.wilcoxon(diff, zero_method="wilcox", correction=False))
            except Exception:
                w_stat, w_p = float("nan"), float("nan")
        out[key] = {
            "mean_difference": float(np.mean(diff)),
            "std_difference": float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0,
            "paired_t": t_stat,
            "paired_t_p": p_value,
            "wilcoxon": w_stat,
            "wilcoxon_p": w_p,
            "fold_differences": [float(value) for value in diff],
            "caveat": f"{len(diff)} folds from repeated group CV are not independent samples",
        }
    return out
