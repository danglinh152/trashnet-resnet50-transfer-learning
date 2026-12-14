"""Report figures (static PNG, light theme).

Colour follows the method everywhere, in the fixed categorical order of the validated reference
palette (Scratch blue, LP orange, Partial FT aqua, Full FT yellow, LoRA magenta). Identity never
relies on colour alone: every series also has its own marker, a legend and, on line charts, a
direct label at the line end. Magnitude (matrices) uses one sequential blue ramp, light -> dark.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .model import METHODS, SHORT

COLORS = {"scratch": "#2a78d6", "lp": "#eb6834", "partial": "#1baf7a", "full": "#eda100", "lora": "#e87ba4"}
MARKERS = {"scratch": "x", "lp": "o", "partial": "^", "full": "s", "lora": "D"}
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#dedcd6", "#fcfcfb"
BLUE_RAMP = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def _style(ax, grid_axis: str = "y") -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def _title(ax, text: str, sub: str = "") -> None:
    ax.set_title(text + (f"\n{sub}" if sub else ""), loc="left", fontsize=11, color=INK)


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(SURFACE)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _end_labels(ax, ends: List[list], dx: int = 12, gap_pt: float = 12.0) -> None:
    """Direct labels at line ends. Labels that would overlap are spread apart around the
    centre of their group (in screen points) and joined to their line end by a thin leader
    line, so every label stays next to, and visibly attached to, its own line."""
    fig = ax.figure
    fig.canvas.draw()
    to_pt = 72.0 / fig.dpi
    items = sorted(([ax.transData.transform((x, y))[1] * to_pt, x, y, label] for x, y, label in ends),
                   key=lambda t: t[0])
    orig = [t[0] for t in items]
    pos = list(orig)

    def push_up():
        for i in range(1, len(pos)):
            pos[i] = max(pos[i], pos[i - 1] + gap_pt)

    push_up()
    i = 0
    while i < len(pos):                                      # centre each group of pushed labels
        j = i
        while j + 1 < len(pos) and pos[j + 1] - pos[j] <= gap_pt + 1e-6:
            j += 1
        shift = sum(pos[k] - orig[k] for k in range(i, j + 1)) / (j - i + 1)
        for k in range(i, j + 1):
            pos[k] -= shift
        i = j + 1
    push_up()
    for (o, x, y, label), p in zip(items, pos):
        dy = p - o
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", va="center", fontsize=9, color=INK,
                    arrowprops=None if abs(dy) < 1.0 else dict(arrowstyle="-", color=INK_2, lw=0.7,
                                                                 shrinkA=0, shrinkB=3))


def fraction_curve(series: Dict[str, Dict[float, List[float]]], sizes: Dict[float, int], ylabel: str, title: str,
                   subtitle: str, path: Path) -> Path:
    """series[method][fraction] = values over seeds. x = training fraction (log scale), band = ±1 std."""
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    _style(ax, grid_axis="both")
    fr = sorted({f for s in series.values() for f in s})
    ends = []
    for m in METHODS:
        if m not in series:
            continue
        fs = sorted(series[m])
        mean = np.array([np.mean(series[m][f]) for f in fs])
        std = np.array([np.std(series[m][f]) for f in fs])
        x = np.array(fs) * 100
        ax.fill_between(x, mean - std, mean + std, color=COLORS[m], alpha=0.14, linewidth=0)
        ax.plot(x, mean, color=COLORS[m], linewidth=2, marker=MARKERS[m], markersize=7,
                markeredgecolor=SURFACE if MARKERS[m] != "x" else COLORS[m], markeredgewidth=1.2 if MARKERS[m] != "x" else 2,
                label=SHORT[m], zorder=3)
        ends.append([x[-1], mean[-1], SHORT[m]])
    ax.set_xscale("log")
    ax.set_xticks([f * 100 for f in fr])
    ax.set_xticklabels([f"{f * 100:g}%\n({sizes.get(f, '?')} ảnh)" for f in fr])
    ax.minorticks_off()
    ax.set_xlim(fr[0] * 100 / 1.25, fr[-1] * 100 * 1.6)
    _end_labels(ax, ends)
    ax.set_xlabel("Tỉ lệ tập train TrashNet được dùng (thang log)")
    ax.set_ylabel(ylabel)
    _title(ax, title, subtitle)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return _save(fig, path)


def method_bars(values: Dict[str, List[float]], ylabel: str, title: str, subtitle: str, path: Path,
                ylim=(0, 1)) -> Path:
    """One bar per method (mean over seeds) with the seeds as dots."""
    methods = [m for m in METHODS if m in values]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    _style(ax)
    for i, m in enumerate(methods):
        v = np.asarray(values[m], dtype=float)
        ax.bar(i, v.mean(), width=0.62, color=COLORS[m], edgecolor=SURFACE, linewidth=1)
        ax.scatter([i] * len(v), v, s=14, color=INK, zorder=3)
        ax.annotate(f"{v.mean():.3f}", (i, max(v.max(), v.mean())), xytext=(0, 5), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK_2)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([SHORT[m] for m in methods], fontsize=9, color=INK)
    ax.set_ylim(ylim[0], ylim[1] * 1.1)
    ax.set_yticks(np.linspace(ylim[0], ylim[1], 6))
    ax.set_ylabel(ylabel)
    _title(ax, title, subtitle)
    return _save(fig, path)


def learning_curves(curves: Dict[str, List[float]], lp_value: float, title: str, subtitle: str, path: Path,
                    best_epochs: Optional[Dict[str, int]] = None) -> Path:
    """curves[method] = validation macro-F1 by epoch (epoch 0 = before training). The ring marks the
    epoch that was kept (``best_epochs``, from the run); without it, the epoch with the highest value."""
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    _style(ax, grid_axis="both")
    for m in METHODS:
        if m not in curves:
            continue
        y = np.asarray(curves[m], dtype=float)
        x = np.arange(len(y))
        every = max(1, len(y) // 8)
        ax.plot(x, y, color=COLORS[m], linewidth=1.8, marker=MARKERS[m], markevery=every, markersize=5.5,
                markeredgecolor=SURFACE if MARKERS[m] != "x" else COLORS[m], label=SHORT[m], zorder=3)
        best = int(best_epochs[m]) if best_epochs and m in best_epochs else int(np.argmax(y))
        ax.plot(best, y[best], "o", markersize=11, markerfacecolor="none", markeredgecolor=COLORS[m],
                markeredgewidth=1.6, zorder=4)
    if lp_value is not None:
        ax.axhline(lp_value, color=COLORS["lp"], linestyle="--", linewidth=1.5, label="LP (không lặp theo epoch)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro-F1 trên tập val")
    ax.set_ylim(0, 1.02)
    _title(ax, title, subtitle)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return _save(fig, path)


def per_class_bars(values: Dict[str, Dict[str, List[float]]], class_names: Sequence[str], title: str,
                   path: Path) -> Path:
    methods = [m for m in METHODS if m in values]
    n = len(methods)
    width = 0.84 / n
    x = np.arange(len(class_names))
    fig, ax = plt.subplots(figsize=(9.8, 4.2))
    _style(ax)
    for j, m in enumerate(methods):
        means = [np.mean(values[m][c]) for c in class_names]
        ax.bar(x - 0.42 + width * (j + 0.5), means, width=width - 0.02, color=COLORS[m], label=SHORT[m],
               edgecolor=SURFACE, linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, color=INK)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 (trung bình các seed)")
    _title(ax, title)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return _save(fig, path)


def _blue_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)


def confusion_grid(mats: Dict[str, np.ndarray], class_names: Sequence[str], title: str, path: Path) -> Path:
    cmap = _blue_cmap()
    methods = [m for m in METHODS if m in mats]
    cols = min(5, len(methods))
    rows = int(np.ceil(len(methods) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.9 * cols, 4.0 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, m in zip(axes.flat, methods):
        ax.axis("on")
        cm = mats[m].astype(float)
        cm = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
        ax.imshow(cm, cmap=cmap, vmin=0, vmax=1)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{cm[i, j] * 100:.0f}", ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if cm[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=40, ha="right", fontsize=7.5, color=INK)
        ax.set_yticklabels(class_names, fontsize=7.5, color=INK)
        ax.set_xlabel("lớp dự đoán", fontsize=8.5, color=INK_2)
        ax.set_ylabel("lớp thật", fontsize=8.5, color=INK_2)
        ax.set_title(SHORT[m], loc="left", fontsize=10, color=INK)
    fig.suptitle(title + " · % theo hàng", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, path)


def forest(rows: List[Dict], panels: Sequence, panel_title, path: Path, xlabel: str, title: str) -> Path:
    """rows: [{label, panel, delta, ci_low, ci_high}] -> one panel per value of ``panel``, shared x."""
    labels = list(dict.fromkeys(r["label"] for r in rows))
    lo = min(min(r["ci_low"] for r in rows), 0.0) - 0.02
    hi = max(max(r["ci_high"] for r in rows), 0.0) + 0.02
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels) + 1.8, 0.5 * len(labels) + 1.9),
                             sharey=True, squeeze=False)
    for ax, k in zip(axes[0], panels):
        _style(ax, grid_axis="x")
        ax.axvline(0, color=INK_2, linewidth=1)
        for i, lab in enumerate(labels):
            r = next((r for r in rows if r["label"] == lab and r["panel"] == k), None)
            if r is None:
                continue
            ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=INK, linewidth=2, solid_capstyle="round")
            ax.plot(r["delta"], i, "o", color=INK, markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.2)
        ax.set_xlim(lo, hi)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=9, color=INK)
        ax.set_xlabel(xlabel)
        _title(ax, panel_title(k))
    axes[0][0].set_ylim(len(labels) - 0.5, -0.5)          # first comparison on top (y is shared: set once)
    fig.suptitle(f"{title} · chấm = Δ, vạch = KTC 95%; vạch không chạm 0 = khác biệt có ý nghĩa",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    return _save(fig, path)


def pareto_panels(panels: List[Dict], delta: float, title: str, path: Path) -> Path:
    """One panel per training fraction: macro-F1 against training time per run (log x).

    panels: [{"title", "points": {method: {minutes, mean, std}}, "best", "recommended"}]. The grey
    band is [best − δ, best] (the selection rule's candidates), the dashed step line the Pareto
    front (no other method is both faster and better), the ring the recommended method."""
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n + 1.6, 4.4), sharey=True, squeeze=False)
    lo = min(p["mean"] - p["std"] for pan in panels for p in pan["points"].values())
    for ax, pan in zip(axes[0], panels):
        _style(ax, grid_axis="both")
        pts = pan["points"]
        best = pts[pan["best"]]["mean"]
        ax.axhspan(best - delta, best, color=GRID, alpha=0.55, linewidth=0, zorder=0)
        order = sorted(pts, key=lambda m: (pts[m]["minutes"], -pts[m]["mean"]))
        front, top = [], -np.inf
        for m in order:
            if pts[m]["mean"] > top:
                front.append(m)
                top = pts[m]["mean"]
        fx = [pts[m]["minutes"] for m in front]
        fy = [pts[m]["mean"] for m in front]
        ax.step(fx, fy, where="post", color=INK_2, linestyle="--", linewidth=1, zorder=1)
        for m in METHODS:
            if m not in pts:
                continue
            p = pts[m]
            ax.errorbar(p["minutes"], p["mean"], yerr=p["std"], fmt=MARKERS[m], color=COLORS[m], markersize=7.5,
                        markeredgecolor=COLORS[m] if MARKERS[m] == "x" else SURFACE,
                        markeredgewidth=2 if MARKERS[m] == "x" else 1.2, ecolor=COLORS[m], elinewidth=1.4, capsize=0,
                        label=SHORT[m], zorder=3)
        rec = pts[pan["recommended"]]
        ax.plot(rec["minutes"], rec["mean"], "o", markersize=17, markerfacecolor="none", markeredgecolor=INK,
                markeredgewidth=1.5, zorder=4)
        ax.set_xscale("log")
        xs = [p["minutes"] for p in pts.values()]
        ax.set_xlim(min(xs) / 1.8, max(xs) * 1.8)
        ax.set_xlabel("Phút train mỗi lượt (thang log)")
        _title(ax, pan["title"], f"cao nhất: {SHORT[pan['best']]} · chọn: {SHORT[pan['recommended']]}")
    axes[0][0].set_ylim(max(0.0, lo - 0.05), 1.0)
    axes[0][0].set_ylabel("Macro-F1 TrashNet test")
    axes[0][-1].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.suptitle(f"{title} · vùng xám = [cao nhất − δ; cao nhất], δ = {delta:g} · vòng đen = cách được chọn · "
                 f"nét đứt = biên Pareto", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, path)
