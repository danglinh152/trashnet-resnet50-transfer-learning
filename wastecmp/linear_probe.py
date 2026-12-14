"""Linear probing: logistic regression on frozen pretrained features, solved to convergence.

The fitted model (on standardised features) is folded back into ``nn.Linear(2048, K)`` so
that the network computes exactly the same logits. This *is* the linear-probing method (LP).
"""

from __future__ import annotations

import warnings
from typing import Dict, Sequence

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .metrics import macro_f1


def fit_linear_probe(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
                     n_classes: int, c_grid: Sequence[float], max_iter: int = 5000,
                     standardize: bool = True, class_weight=None) -> Dict:
    """Pick C on validation macro-F1 (ties -> smaller C), then return the folded head."""
    if standardize:
        scaler = StandardScaler().fit(x_train)
        mean, scale = scaler.mean_, scaler.scale_
    else:
        mean, scale = np.zeros(x_train.shape[1]), np.ones(x_train.shape[1])
    zt = (x_train - mean) / scale
    zv = (x_val - mean) / scale

    grid = []
    best = None
    for c in sorted(float(c) for c in c_grid):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf = LogisticRegression(C=c, max_iter=max_iter, class_weight=class_weight)
            clf.fit(zt, y_train)
        f1 = macro_f1(y_val, clf.predict(zv), n_classes)
        converged = bool(np.all(np.asarray(clf.n_iter_) < max_iter))
        grid.append({"C": c, "val_macro_f1": f1, "n_iter": int(np.max(clf.n_iter_)), "converged": converged})
        if best is None or f1 > best[0] + 1e-12:
            best = (f1, c, clf, converged)

    f1, c, clf, converged = best
    if list(clf.classes_) != list(range(n_classes)):
        raise RuntimeError(f"Logistic regression saw classes {clf.classes_}, expected 0..{n_classes - 1}")
    weight, bias = fold_standardization(clf.coef_, clf.intercept_, mean, scale)
    return {"C": c, "val_macro_f1": f1, "converged": converged, "grid": grid,
            "weight": weight.astype(np.float32), "bias": bias.astype(np.float32)}


def fit_fixed_c(x: np.ndarray, y: np.ndarray, n_classes: int, c: float, max_iter: int = 5000,
                standardize: bool = True, class_weight=None) -> Dict:
    """Logistic regression with a given C (no validation set), folded into a linear head."""
    if standardize:
        scaler = StandardScaler().fit(x)
        mean, scale = scaler.mean_, scaler.scale_
    else:
        mean, scale = np.zeros(x.shape[1]), np.ones(x.shape[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf = LogisticRegression(C=float(c), max_iter=max_iter, class_weight=class_weight)
        clf.fit((x - mean) / scale, y)
    if list(clf.classes_) != list(range(n_classes)):
        raise RuntimeError(f"Logistic regression saw classes {clf.classes_}, expected 0..{n_classes - 1}")
    weight, bias = fold_standardization(clf.coef_, clf.intercept_, mean, scale)
    return {"C": float(c), "converged": bool(np.all(np.asarray(clf.n_iter_) < max_iter)),
            "n_iter": int(np.max(clf.n_iter_)), "weight": weight.astype(np.float32), "bias": bias.astype(np.float32)}


def fold_standardization(coef: np.ndarray, intercept: np.ndarray, mean: np.ndarray, scale: np.ndarray):
    """Turn ``coef @ ((x - mean) / scale) + intercept`` into ``weight @ x + bias``."""
    coef = np.asarray(coef, dtype=np.float64)
    intercept = np.asarray(intercept, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    weight = coef / scale[None, :]
    bias = intercept - (coef * (mean / scale)[None, :]).sum(1)
    return weight, bias


def probe_logits(x: np.ndarray, probe: Dict) -> np.ndarray:
    return x.astype(np.float64) @ probe["weight"].astype(np.float64).T + probe["bias"].astype(np.float64)


@torch.no_grad()
def load_head(linear: torch.nn.Linear, weight: np.ndarray, bias: np.ndarray) -> None:
    linear.weight.copy_(torch.as_tensor(weight, dtype=linear.weight.dtype))
    linear.bias.copy_(torch.as_tensor(bias, dtype=linear.bias.dtype))
