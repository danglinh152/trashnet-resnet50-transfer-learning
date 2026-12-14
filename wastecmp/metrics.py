"""Classification metrics (confusion-matrix based, fast enough for bootstrapping) and confidence."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def confusion(y: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(np.asarray(y) * k + np.asarray(p), minlength=k * k).reshape(k, k)


def f1_per_class(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(1) + cm.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 0, 2.0 * tp / denom, 0.0)


def macro_f1(y: np.ndarray, p: np.ndarray, k: int) -> float:
    return float(f1_per_class(confusion(y, p, k)).mean())


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def summarize(y: Sequence[int], logits: np.ndarray, class_names: Sequence[str], trash_label: int) -> Dict:
    y = np.asarray(y)
    prob = softmax(np.asarray(logits, dtype=np.float64))
    p = prob.argmax(1)
    conf = prob.max(1)
    correct = p == y
    k = len(class_names)
    cm = confusion(y, p, k)
    f1 = f1_per_class(cm)
    return {
        "n": int(len(y)),
        "accuracy": float(correct.mean()),
        "macro_f1": float(f1.mean()),
        "f1_per_class": {c: float(v) for c, v in zip(class_names, f1)},
        "frac_pred_trash": float((p == trash_label).mean()),
        "mean_confidence": float(conf.mean()),
        "mean_confidence_correct": float(conf[correct].mean()) if correct.any() else float("nan"),
        "mean_confidence_wrong": float(conf[~correct].mean()) if (~correct).any() else float("nan"),
        "ece": expected_calibration_error(conf, correct),
        "confusion": cm.tolist(),
    }
