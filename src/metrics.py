"""
Evaluation helpers: threshold-free and threshold-dependent metrics, threshold
selection on validation, and latency measurement.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score)


def pr_auc(y_true, scores) -> float:
    """Area under the precision-recall curve (average precision)."""
    return float(average_precision_score(y_true, scores))


def select_threshold(y_val, val_scores, rule: str = "f1"):
    """
    Sweep every candidate threshold on the VALIDATION set and return the one
    that maximises F1 (balances recall against precision / false alarms).
    The returned threshold is then frozen and reused on the test set.
    """
    precision, recall, thresholds = precision_recall_curve(y_val, val_scores)
    precision, recall = precision[:-1], recall[:-1]   # last point has no threshold
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best = int(np.nanargmax(f1))
    return float(thresholds[best]), {"precision": precision, "recall": recall,
                                      "thresholds": thresholds, "f1": f1}


def threshold_metrics(y_true, scores, threshold: float) -> dict:
    """Precision, recall, macro/weighted F1 and FPR at a fixed threshold."""
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "PR-AUC": pr_auc(y_true, scores),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Macro F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Weighted F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "FPR": fp / max(fp + tn, 1),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def inference_ms_per_1000(predict_fn, X, repeats: int = 3) -> float:
    """
    Median wall-clock time (ms) to score 1,000 flows, measured on the whole
    array X and normalised per 1,000 rows.
    """
    predict_fn(X[: min(len(X), 2000)])  # warm-up
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        predict_fn(X)
        times.append(time.perf_counter() - start)
    return float(np.median(times) / len(X) * 1000 * 1000)
