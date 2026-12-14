"""Hierarchical bootstrap of linear contrasts and the two-way verdict.

A *cell* is one (method, training fraction) scored over its seeds: an array of predicted labels
with shape (R, N) on the same N test images. Its statistic is the mean macro-F1 over its seeds.
A *contrast* is a weighted sum of cell statistics, e.g. Full FT − Scratch = (+1)·cell(full) +
(−1)·cell(scratch), or the H2 difference of differences across training fractions.

One bootstrap replicate resamples, for every replicate *group*, which seeds are used (each cell
is its own group here: runs of different cells are independent), then resamples the test images
(the same images for every cell: the comparison is paired by image). Cells with one replicate
(the deterministic linear probe) keep it. All cells are resampled together, so any contrast
between them uses the same replicates.
"""

from __future__ import annotations

from typing import Dict, Hashable, Mapping

import numpy as np

SIGNIFICANT = "khác biệt có ý nghĩa"
INCONCLUSIVE = "chưa kết luận được"


def _macro_f1_rows(y: np.ndarray, preds: np.ndarray, k: int) -> np.ndarray:
    """Macro-F1 of every row of ``preds`` (M, n) against ``y`` (n,)."""
    m = preds.shape[0]
    codes = (np.arange(m, dtype=np.int32)[:, None] * (k * k) + y[None, :] * k + preds).ravel()
    cm = np.bincount(codes, minlength=m * k * k).reshape(m, k, k).astype(np.float64)
    tp = np.diagonal(cm, axis1=1, axis2=2)
    denom = cm.sum(2) + cm.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(denom > 0, 2.0 * tp / denom, 0.0)
    return f1.mean(1)


class CellBootstrap:
    """Bootstrap distribution of every cell statistic at once; contrasts are then cheap."""

    def __init__(self, cells: Mapping[Hashable, np.ndarray], groups: Mapping[Hashable, str], y: np.ndarray,
                 n_classes: int, n_boot: int = 5000, seed: int = 0):
        self.keys = list(cells)
        if not self.keys:
            raise ValueError("No cells")
        self.y = np.asarray(y).astype(np.int32)
        n = len(self.y)
        rows = []
        sizes: Dict[str, int] = {}
        for key in self.keys:
            p = np.asarray(cells[key])
            if p.ndim != 2 or p.shape[1] != n:
                raise ValueError(f"Cell {key!r} has shape {p.shape}, expected (R, {n})")
            g = groups[key]
            if p.shape[0] > 1:
                if sizes.setdefault(g, p.shape[0]) != p.shape[0]:
                    raise ValueError(f"Cells in group {g!r} must have the same number of replicates")
            rows.append(p.astype(np.int32))
        self.n_classes = int(n_classes)
        stacked = np.concatenate(rows, axis=0)
        f1_full = _macro_f1_rows(self.y, stacked, self.n_classes)
        self.point = np.empty(len(self.keys))
        pos = 0
        for j, p in enumerate(rows):
            self.point[j] = f1_full[pos:pos + p.shape[0]].mean()
            pos += p.shape[0]

        rng = np.random.default_rng(seed)
        group_names = sorted(sizes)
        dist = np.empty((int(n_boot), len(self.keys)))
        for b in range(int(n_boot)):
            weights = {g: np.bincount(rng.integers(0, sizes[g], sizes[g]), minlength=sizes[g]) / sizes[g]
                       for g in group_names}
            idx = rng.integers(0, n, n)
            f1 = _macro_f1_rows(self.y[idx], stacked[:, idx], self.n_classes)
            pos = 0
            for j, p in enumerate(rows):
                r = p.shape[0]
                vals = f1[pos:pos + r]
                dist[b, j] = vals[0] if r == 1 else float(vals @ weights[groups[self.keys[j]]])
                pos += r
        self.dist = dist
        self.n_boot = int(n_boot)
        self.n_images = n
        self.replicates = {key: int(np.asarray(cells[key]).shape[0]) for key in self.keys}

    def has(self, *keys) -> bool:
        return all(k in self.replicates for k in keys)

    def contrast(self, weights: Mapping[Hashable, float]) -> Dict[str, float]:
        w = np.zeros(len(self.keys))
        for key, v in weights.items():
            w[self.keys.index(key)] += float(v)
        point = float(self.point @ w)
        deltas = self.dist @ w
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        if np.allclose(deltas, deltas[0]) and np.isclose(deltas[0], 0.0):
            p = 1.0
        else:
            p = 2.0 * min((deltas <= 0).mean(), (deltas >= 0).mean())
            p = float(min(1.0, max(p, 1.0 / self.n_boot)))
        return {"delta": point, "ci_low": float(lo), "ci_high": float(hi), "p": p,
                "n_replicates": int(max(self.replicates[k] for k in weights)), "n_items": int(self.n_images)}

    def diff(self, b: Hashable, a: Hashable) -> Dict[str, float]:
        """Δ = cell b − cell a."""
        return self.contrast({b: 1.0, a: -1.0})


def verdict(ci_low: float, ci_high: float) -> str:
    """"khác biệt có ý nghĩa" when the 95% CI excludes 0, else "chưa kết luận được"."""
    return SIGNIFICANT if ci_low > 0 or ci_high < 0 else INCONCLUSIVE
