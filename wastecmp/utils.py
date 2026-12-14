"""Small helpers: seeding, devices, JSON I/O, hashing, output folders."""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(pref: str = "auto") -> torch.device:
    if pref and pref != "auto":
        return torch.device(pref)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(to_jsonable(obj), fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def md5_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(items: Iterable[str]) -> str:
    """Order-independent SHA-1 of a list of strings (e.g. the files of a test set)."""
    h = hashlib.sha1()
    for item in sorted(items):
        h.update(item.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


@contextmanager
def timer() -> Iterable[Dict[str, float]]:
    box = {"seconds": 0.0}
    start = time.perf_counter()
    try:
        yield box
    finally:
        box["seconds"] = time.perf_counter() - start


def output_paths(cfg) -> Dict[str, Path]:
    """Output folders. ``paths.runs_subdir`` / ``paths.analysis_subdir`` put runs or analysis in another
    sub-folder (e.g. ``runs_demo`` to retrain a missing demo checkpoint without touching the main runs)."""
    out = Path(cfg.paths.output_dir)
    paths = {
        "data": Path(cfg.paths.data_dir),
        "output": out,
        "splits": out / "splits",
        "runs": out / str(cfg.paths.get("runs_subdir") or "runs"),
        "analysis": out / str(cfg.paths.get("analysis_subdir") or "analysis"),
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def frac_tag(fraction: float) -> str:
    """0.1 -> 'f010' (percent of the TrashNet train split)."""
    return f"f{int(round(float(fraction) * 100)):03d}"


def run_name(method: str, fraction: float, seed: int) -> str:
    """Folder of one run, e.g. ``lora_f025_s43``."""
    return f"{method}_{frac_tag(fraction)}_s{int(seed)}"

