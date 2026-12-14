"""Grad-CAM (Selvaraju et al., 2017) on layer4 for every method, on the same images.

Grids: one row per image, one column per method (models trained on gradcam.fraction of the train
split with gradcam.seed). Images come from the TrashNet test split and are chosen by rules with a
fixed seed, never by hand. Each grid comes with a CSV whose ``vung_chu_y_*`` columns are filled in
by hand (``tren_vat`` / ``ngoai_vat``: is the heatmap on the object?).

Note on LP: its layer4 feature maps are the ImageNet ones, but Grad-CAM weights each channel by
the gradient of the class score, i.e. by LP's own head, so LP's heatmaps are its own.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import DataBundle, to_input
from .engine import load_logits
from .model import METHODS, SHORT
from .train import load_run_model, run_dir
from .utils import get_device, output_paths, write_json

INK, ERR = "#0b0b0b", "#b3261e"


class GradCAM:
    def __init__(self, model: torch.nn.Module):
        self.model = model.eval()
        self._act = None
        self._grad = None
        self._hook = model.layer4.register_forward_hook(self._save)

    def _save(self, _m, _i, out):
        self._act = out
        if out.requires_grad:                       # plain inference under torch.no_grad() passes through
            out.register_hook(lambda g: setattr(self, "_grad", g))

    def remove(self) -> None:
        self._hook.remove()

    def __call__(self, x: torch.Tensor, class_idx=None):
        """x: (1, 3, H, W) normalised. Returns (cam HxW in [0, 1], softmax probabilities)."""
        x = x.clone().requires_grad_(True)
        with torch.enable_grad():
            logits = self.model(x)
            c = int(logits.argmax(1)) if class_idx is None else int(class_idx)
            self.model.zero_grad(set_to_none=True)
            logits[0, c].backward()
        w = self._grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self._act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / cam.max() if cam.max() > 0 else cam
        return cam.detach().cpu().numpy(), torch.softmax(logits.detach().float(), 1).cpu().numpy()[0]


def overlay(image, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    base = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return np.clip((1 - alpha) * base + alpha * plt.get_cmap("jet")(cam)[..., :3], 0, 1)


def draw_grid(rows: List[Dict], columns: Sequence[str], class_names: Sequence[str], title: str, path: Path) -> None:
    n_rows, n_cols = len(rows), len(columns) + 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.3 * n_cols, 2.7 * n_rows), squeeze=False)
    for r, row in enumerate(rows):
        ax = axes[r, 0]
        ax.imshow(row["image"])
        ax.set_title(f"nhãn: {class_names[row['label']]}", fontsize=9, color=INK)
        ax.axis("off")
        for c, col in enumerate(columns, start=1):
            cam, pred, conf = row["cams"][col]
            ok = pred == row["label"]
            ax = axes[r, c]
            ax.imshow(overlay(row["image"], cam))
            ax.set_title(f"{SHORT[col]}: {class_names[pred]} {conf * 100:.0f}%\n({'đúng' if ok else 'sai'})", fontsize=8,
                         color=INK if ok else ERR, fontweight="normal" if ok else "bold")
            ax.axis("off")
    fig.suptitle(title, fontsize=11, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=2.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_gradcam(cfg, verbose: bool = True) -> Dict:
    device = get_device(cfg.runtime.device)
    gc = cfg.gradcam
    fraction, seed = float(gc.fraction), int(gc.seed)
    set_name = "test"
    classes = list(cfg.classes)
    out_dir = output_paths(cfg)["analysis"] / "gradcam"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = DataBundle(cfg)

    models, preds = {}, {}
    for m in METHODS:                                       # every method with a checkpoint (also ones added later)
        try:
            models[m] = load_run_model(cfg, m, fraction, seed, device)
        except FileNotFoundError as e:
            if verbose and m in cfg.experiment.methods:
                print(f"[gradcam] {SHORT[m]} skipped: {e}")
            continue
        preds[m] = load_logits(run_dir(cfg, m, fraction, seed), set_name)[2].argmax(1)
    if not models:
        raise FileNotFoundError("No checkpoints: run scripts/run_experiments.py first")
    cams = {m: GradCAM(model) for m, model in models.items()}
    columns = list(models)
    y = bundle.labels(set_name)
    x_all = bundle.eval_loader(set_name).dataset.tensors[0]

    def run_all(i: int, class_idx=None):
        x = to_input(x_all[i:i + 1], device)
        res = {}
        for m, cam in cams.items():
            heat, prob = cam(x, class_idx)
            res[m] = (heat, int(prob.argmax()), float(prob.max()))
        return res

    rng = np.random.default_rng(int(gc.sample_seed))
    n = int(gc.n_per_group)
    tl = [m for m in columns if m != "scratch"]
    groups = {"ngau_nhien": ("Ảnh test ngẫu nhiên", np.arange(len(y)))}
    if "scratch" in preds and tl:
        tl_right = np.all([preds[m] == y for m in tl], axis=0)
        groups["scratch_sai_tl_dung"] = (f"Train từ đầu sai, cả {len(tl)} cách transfer learning đúng",
                                         np.where((preds["scratch"] != y) & tl_right)[0])
    if len(tl) > 1:
        disagree = np.any([preds[m] != preds[tl[0]] for m in tl[1:]], axis=0)
        groups["tl_bat_dong"] = ("Các cách transfer learning đoán khác nhau", np.where(disagree)[0])
    groups["tat_ca_sai"] = ("Mọi phương pháp đều sai", np.where(np.all([preds[m] != y for m in columns], axis=0))[0])

    written = []
    for key, (title, pool) in groups.items():
        if len(pool) == 0:
            if verbose:
                print(f"[gradcam] {key}: no image in this group")
            continue
        chosen = np.sort(rng.choice(pool, size=min(n, len(pool)), replace=False))
        rows, records = [], []
        for i in chosen:
            res = run_all(int(i))
            rows.append({"image": bundle.display_image(set_name, int(i)), "label": int(y[i]), "cams": res})
            rec = {"rel": bundle.rel(set_name)[i], "label": classes[int(y[i])]}
            for m, (_, p, c) in res.items():
                rec[f"pred_{m}"], rec[f"conf_{m}"] = classes[p], round(c, 3)
                rec[f"vung_chu_y_{m}"] = ""          # điền tay: tren_vat / ngoai_vat
            records.append(rec)
        png = out_dir / f"{key}.png"
        draw_grid(rows, columns, classes, f"{title} · {len(chosen)} trên {len(pool)} ảnh · "
                                          f"model train trên {fraction * 100:g}% dữ liệu, seed {seed}", png)
        pd.DataFrame(records).to_csv(out_dir / f"{key}.csv", index=False)
        written.append(str(png))
        if verbose:
            print(f"[gradcam] {png.name}: {len(chosen)} of {len(pool)} images")

    summary = {"fraction": fraction, "seed": seed, "set": set_name, "methods": columns, "grids": written,
               "groups": {k: int(len(pool)) for k, (_, pool) in groups.items()}}
    write_json(output_paths(cfg)["analysis"] / "gradcam_summary.json", summary)
    for cam in cams.values():
        cam.remove()
    return summary
