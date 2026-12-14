"""Prediction, feature extraction and result saving."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd
import torch

from .data import DataBundle, to_input
from .metrics import summarize
from .model import FEATURE_DIM, forward_features
from .utils import fingerprint


def autocast(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled and device.type == "cuda")


@torch.no_grad()
def predict_logits(model: torch.nn.Module, loader, device: torch.device, amp: bool = True) -> np.ndarray:
    """Logits in loader order (eval loaders are never shuffled)."""
    model.eval()
    chunks = []
    for x, _, _ in loader:
        with autocast(device, amp):
            chunks.append(model(to_input(x, device)).float().cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)


@torch.no_grad()
def extract_features(model: torch.nn.Module, loader, device: torch.device) -> np.ndarray:
    """2048-d features in float32 (no mixed precision)."""
    model.eval()
    out = np.zeros((len(loader.dataset), FEATURE_DIM), dtype=np.float32)
    pos = 0
    for x, _, _ in loader:
        f = forward_features(model, to_input(x, device)).float().cpu().numpy()
        out[pos:pos + len(f)] = f
        pos += len(f)
    return out


def save_predictions(path: Path, rel: Sequence[str], labels: np.ndarray, logits: np.ndarray) -> None:
    df = pd.DataFrame({"rel": list(rel), "label": labels, "pred": logits.argmax(1)})
    for k in range(logits.shape[1]):
        df[f"logit_{k}"] = logits[:, k]
    df.to_csv(path, index=False)


def load_logits(run_dir: Path, name: str):
    df = pd.read_csv(Path(run_dir) / f"predictions_{name}.csv")
    logits = df[[c for c in df.columns if c.startswith("logit_")]].to_numpy()
    return df["rel"].tolist(), df["label"].to_numpy(), logits


def evaluate_and_save(cfg, bundle: DataBundle, model: torch.nn.Module, device: torch.device, run_dir: Path,
                      sets: Sequence[str]) -> Dict:
    classes = list(cfg.classes)
    trash = classes.index(cfg.trash_class)
    metrics, fps = {}, {}
    for name in sets:
        logits = predict_logits(model, bundle.eval_loader(name), device, amp=bool(cfg.amp))
        y = bundle.labels(name)
        save_predictions(Path(run_dir) / f"predictions_{name}.csv", bundle.rel(name), y, logits)
        metrics[name] = summarize(y, logits, classes, trash)
        fps[name] = fingerprint(bundle.rel(name))
    return {"metrics": metrics, "fingerprints": fps}
