"""Training every (method, training fraction, seed) run on TrashNet.

* LP: logistic regression on frozen ImageNet features of the training subset (no augmentation),
  C chosen on validation macro-F1 inside the run. Deterministic given its data, so it runs once
  per training subset: once per seed below 100%, once at 100% (every seed has the same data).
* Scratch, Partial FT, Full FT, LoRA: AdamW, cosine schedule, label smoothing, class-balanced
  loss, augmentation, common learning rates (``train.lr_pretrained`` for unfrozen ImageNet
  weights, ``train.lr_new`` for new parameters); the checkpoint with the best validation
  macro-F1 is kept (early stopping). Small fractions have few steps per epoch, so the epoch
  budget is raised to give at least ``min_steps`` optimisation steps.
* The test split is only used to report results, never to choose anything.

Every run writes ``runs/<method>_f<percent>_s<seed>/result.json``. Finished runs are skipped, so
the experiment resumes after an interruption; a run whose epoch budget, learning rate or
training subset no longer matches the config is trained again.
"""

from __future__ import annotations

import gc
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import DataBundle, class_weights, to_input
from .engine import autocast, evaluate_and_save, extract_features, predict_logits
from .linear_probe import fit_linear_probe, load_head
from .metrics import macro_f1
from .model import (METHODS, build_model, configure, count_total, count_trainable, frozen_checks, param_groups,
                    set_train_mode)
from .utils import fingerprint, get_device, output_paths, read_json, run_name, set_seed, write_json

_USED_LRS = {"scratch": ("lr_new",), "lora": ("lr_new",), "partial": ("lr_pretrained", "lr_new"),
             "full": ("lr_pretrained", "lr_new")}


def eval_sets(cfg) -> Tuple[str, ...]:
    """Sets every run is scored on: TrashNet val and test."""
    return ("val", "test")


# --------------------------------------------------------------------------------------
# Run status
# --------------------------------------------------------------------------------------


def run_dir(cfg, method: str, fraction: float, seed: int) -> Path:
    return output_paths(cfg)["runs"] / run_name(method, fraction, seed)


def subset_seed(cfg, seed: int) -> int:
    """Seed that draws the training subset of a run with training seed ``seed``."""
    return int(seed) if cfg.experiment.get("resample_subsets", False) else int(cfg.split.seed)


def save_checkpoint(cfg, fraction: float, seed: int) -> bool:
    sc = cfg.experiment.save_checkpoints
    return any(abs(float(fraction) - float(f)) < 1e-9 for f in sc.fractions) and int(seed) in [int(s) for s in sc.seeds]


def _budget(cfg, method: str, steps_per_epoch: int) -> Dict[str, int]:
    b = cfg.train.scratch_budget if method == "scratch" else cfg.train.pretrained_budget
    max_epochs = max(int(b.max_epochs), math.ceil(int(b.min_steps) / steps_per_epoch))
    patience = max(int(b.patience), math.ceil(int(b.min_patience_steps) / steps_per_epoch))
    return {"max_epochs": max_epochs, "patience": patience, "steps_per_epoch": int(steps_per_epoch)}


def budget_matches(cfg, result: Dict) -> bool:
    """Was this finished run trained with the epoch budget the current config gives it?"""
    if result.get("method") == "lp" or "steps_per_epoch" not in result:
        return True
    want = _budget(cfg, result["method"], int(result["steps_per_epoch"]))
    return int(result["max_epochs"]) == want["max_epochs"] and int(result["patience"]) == want["patience"]


def default_lrs(cfg) -> Dict[str, float]:
    return {"lr_pretrained": float(cfg.train.lr_pretrained), "lr_new": float(cfg.train.lr_new)}


def lr_matches(cfg, result: Dict) -> bool:
    """Was this run trained with the learning rates of the current config? (LP has none.)"""
    m = result.get("method")
    if m == "lp":
        return True
    got, want = result.get("lrs"), default_lrs(cfg)
    return bool(got) and all(math.isclose(float(got[k]), want[k], rel_tol=1e-9) for k in _USED_LRS[m])


_SUBSET_FP: Dict[tuple, str] = {}


def expected_subset_fingerprint(cfg, fraction: float, seed: int) -> Optional[str]:
    """Fingerprint of the training subset the current config gives (fraction, seed), computed
    from the split CSV exactly as DataBundle does; None before the split exists."""
    from .data import fraction_indices, subset_ranks

    csv = output_paths(cfg)["splits"] / "trashnet.csv"
    if not csv.exists():
        return None
    s = subset_seed(cfg, seed)
    key = (str(csv), csv.stat().st_mtime_ns, round(float(fraction), 9), s)
    if key not in _SUBSET_FP:
        df = pd.read_csv(csv, usecols=["rel", "label", "split", "train_rank"])
        tr = df[df["split"] == "train"].reset_index(drop=True)
        ranks = None if s == int(cfg.split.seed) else subset_ranks(tr["label"].to_numpy(), s, len(cfg.classes))
        idx = fraction_indices(tr, fraction, ranks)
        _SUBSET_FP[key] = fingerprint(tr["rel"].to_numpy()[idx].tolist())
    return _SUBSET_FP[key]


def subset_matches(cfg, result: Dict) -> bool:
    """Was this run trained on exactly the subset the current config draws for its seed?
    (Compared by the file names of the subset; older runs without a fingerprint: by seed.)"""
    fp = result.get("subset_fingerprint")
    if fp is not None:
        want = expected_subset_fingerprint(cfg, float(result["fraction"]), int(result["seed"]))
        return want is None or fp == want
    if float(result["fraction"]) >= 1.0 - 1e-9:           # 100%: every seed has the whole split
        return True
    return int(result.get("subset_seed", cfg.split.seed)) == subset_seed(cfg, int(result["seed"]))


def stale_reason(cfg, method: str, fraction: float, seed: int) -> Optional[str]:
    """None if the run is finished and current; else why it must be (re)trained."""
    d = run_dir(cfg, method, fraction, seed)
    if not (d / "result.json").exists():
        return "new"
    if save_checkpoint(cfg, fraction, seed) and not (d / "model.pt").exists():
        return "checkpoint missing"
    r = read_json(d / "result.json")
    if r.get("method") != method or int(r.get("seed", -1)) != int(seed) or abs(float(r["fraction"]) - float(fraction)) > 1e-9:
        return "folder holds another run"
    missing = [s for s in eval_sets(cfg) if not (d / f"predictions_{s}.csv").exists()]
    if missing:
        return f"predictions missing ({', '.join(missing)})"
    if not budget_matches(cfg, r):
        return "epoch budget changed"
    if not subset_matches(cfg, r):
        return "training subset changed"
    if not lr_matches(cfg, r):
        return "learning rate changed"
    return None


def run_done(cfg, method: str, fraction: float, seed: int) -> bool:
    return stale_reason(cfg, method, fraction, seed) is None


def planned_runs(cfg, methods: Optional[Sequence[str]] = None, fractions: Optional[Sequence[float]] = None,
                 seeds: Optional[Sequence[int]] = None) -> List[Tuple[str, float, int]]:
    """Seed by seed (a complete first pass comes early), largest fraction first.
    LP runs once per distinct training subset."""
    methods = list(methods or cfg.experiment.methods)
    fractions = sorted((float(f) for f in (fractions or cfg.experiment.fractions)), reverse=True)
    seeds = [int(s) for s in (seeds or cfg.experiment.seeds)]
    first = int(cfg.experiment.seeds[0])
    for m in methods:
        if m not in METHODS:
            raise ValueError(f"Unknown method {m!r}")
    out = []
    for s in seeds:
        for f in fractions:
            for m in methods:
                same_data = f >= 1.0 - 1e-9 or not cfg.experiment.get("resample_subsets", False)
                if m == "lp" and s != first and same_data:
                    continue
                out.append((m, f, s))
    return out


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------


def _model(cfg, method: str) -> torch.nn.Module:
    return build_model(method, len(cfg.classes), cfg.model.weights, int(cfg.model.lora_r), float(cfg.model.lora_alpha))


def _reset_peak(device, collect: bool = True) -> None:
    if collect:
        gc.collect()
    if device.type == "cuda":
        if collect:
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _peak_mb(device) -> Optional[float]:
    return float(torch.cuda.max_memory_allocated(device)) / 2 ** 20 if device.type == "cuda" else None


def _device_name(device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)


def train_lp(cfg, bundle: DataBundle, fraction: float, seed: int, device, verbose: bool = True) -> Dict:
    d = run_dir(cfg, "lp", fraction, seed)
    d.mkdir(parents=True, exist_ok=True)
    s_sub = subset_seed(cfg, seed)
    idx = bundle.fraction(fraction, s_sub)
    for name in ("train", "val"):                              # decode and crop images before timing
        bundle.eval_images(name)
    _reset_peak(device)
    model = _model(cfg, "lp").to(device)
    init_state = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
    t0 = time.perf_counter()
    bs = int(cfg.train.batch_size)                             # same batch as the other methods (memory)
    f_tr = extract_features(model, bundle.eval_loader("train", idx, batch_size=bs), device)
    f_va = extract_features(model, bundle.eval_loader("val", batch_size=bs), device)
    lp = cfg.linear_probe
    probe = fit_linear_probe(f_tr, bundle.labels("train")[idx], f_va, bundle.labels("val"), len(cfg.classes),
                             lp.C_grid, int(lp.max_iter), True, lp.class_weight)
    load_head(model.fc, probe["weight"], probe["bias"])
    seconds = time.perf_counter() - t0
    peak = _peak_mb(device)
    model.eval()
    configure(model, "lp")
    ev = evaluate_and_save(cfg, bundle, model, device, d, eval_sets(cfg))
    if save_checkpoint(cfg, fraction, seed):
        torch.save(model.state_dict(), d / "model.pt")
    write_json(d / "history.json", {"C_grid": probe["grid"]})
    result = {"method": "lp", "fraction": float(fraction), "seed": int(seed), "n_train": int(len(idx)),
              "subset_seed": s_sub, "subset_fingerprint": bundle.subset_fingerprint(idx),
              "C": probe["C"], "converged": probe["converged"], "best_epoch": None, "epochs_run": 0,
              "train_seconds": seconds, "peak_gpu_mb": peak, "device_name": _device_name(device),
              "trainable_params": count_trainable(model), "total_params": count_total(model),
              "checks": frozen_checks(model, init_state, "lp"), **ev}
    write_json(d / "result.json", result)
    if verbose:
        m = ev["metrics"]
        print(f"[run {run_name('lp', fraction, seed)}] C = {probe['C']}  val F1 {m['val']['macro_f1']:.4f}  "
              f"test F1 {m['test']['macro_f1']:.4f}  ({seconds:.0f}s)")
    return result


def train_gradient(cfg, bundle: DataBundle, method: str, fraction: float, seed: int, device,
                   verbose: bool = True) -> Dict:
    d = run_dir(cfg, method, fraction, seed)
    name = d.name
    d.mkdir(parents=True, exist_ok=True)
    lrs = default_lrs(cfg)
    k = len(cfg.classes)
    tr = cfg.train
    s_sub = subset_seed(cfg, seed)
    idx = bundle.fraction(fraction, s_sub)
    loader = bundle.train_loader(idx, batch_size=int(tr.batch_size), seed=seed)
    val_loader, y_val = bundle.eval_loader("val"), bundle.labels("val")
    _reset_peak(device)
    set_seed(seed)
    model = _model(cfg, method).to(device)
    init_state = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
    configure(model, method)
    opt = torch.optim.AdamW(param_groups(model, method, lrs["lr_pretrained"], lrs["lr_new"], float(tr.weight_decay)))
    budget = _budget(cfg, method, len(loader))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=budget["max_epochs"], eta_min=float(tr.min_lr))
    weight = (class_weights(bundle.labels("train")[idx], k).to(device) if tr.class_weight == "balanced" else None)
    criterion = torch.nn.CrossEntropyLoss(weight=weight, label_smoothing=float(tr.label_smoothing))
    use_amp = bool(cfg.amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    def val_record():
        lg = predict_logits(model, val_loader, device, amp=bool(cfg.amp))
        loss = F.cross_entropy(torch.from_numpy(lg), torch.from_numpy(np.array(y_val))).item()
        return {"val_loss": loss, "val_macro_f1": macro_f1(y_val, lg.argmax(1), k)}

    history = [{"epoch": 0, "train_loss": None, "train_acc": None, **val_record()}]
    best_f1, best_state, best_epoch, bad, peak = -np.inf, None, 0, 0, None
    t0 = time.perf_counter()
    for epoch in range(1, budget["max_epochs"] + 1):
        set_train_mode(model, method)
        _reset_peak(device, collect=False)                   # peak memory of the training steps only
        total, correct, n = 0.0, 0, 0
        for x, y, _ in loader:
            x, y = to_input(x, device), y.to(device)
            with autocast(device, use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss.detach()) * len(y)
            correct += int((logits.detach().argmax(1) == y).sum())
            n += len(y)
        sched.step()
        p = _peak_mb(device)
        peak = p if peak is None or (p is not None and p > peak) else peak
        rec = {"epoch": epoch, "train_loss": total / max(n, 1), "train_acc": correct / max(n, 1),
               "lr": opt.param_groups[-1]["lr"], **val_record()}
        history.append(rec)
        if verbose and (epoch == 1 or epoch % 5 == 0):
            print(f"[run {name}] epoch {epoch:3d}/{budget['max_epochs']}  train_loss {rec['train_loss']:.4f}  "
                  f"train_acc {rec['train_acc']:.3f}  val_F1 {rec['val_macro_f1']:.4f}")
        if rec["val_macro_f1"] > best_f1 + float(tr.min_delta):
            best_f1, best_epoch, bad = rec["val_macro_f1"], epoch, 0
            best_state = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= budget["patience"]:
                break
    seconds = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()
    ev = evaluate_and_save(cfg, bundle, model, device, d, eval_sets(cfg))
    if save_checkpoint(cfg, fraction, seed):
        torch.save(model.state_dict(), d / "model.pt")
    write_json(d / "history.json", history)
    epochs_run = len(history) - 1
    result = {"method": method, "fraction": float(fraction), "seed": int(seed), "n_train": int(len(idx)),
              "subset_seed": s_sub, "subset_fingerprint": bundle.subset_fingerprint(idx), "lrs": lrs,
              "best_epoch": best_epoch, "epochs_run": epochs_run, **budget,
              "train_acc_at_best": history[best_epoch]["train_acc"], "train_acc_last": history[-1]["train_acc"],
              "steps_run": epochs_run * budget["steps_per_epoch"], "train_seconds": seconds,
              "seconds_per_epoch": seconds / max(epochs_run, 1), "peak_gpu_mb": peak, "device_name": _device_name(device),
              "trainable_params": count_trainable(model), "total_params": count_total(model),
              "checks": frozen_checks(model, init_state, method), **ev}
    write_json(d / "result.json", result)
    if verbose:
        m = ev["metrics"]
        print(f"[run {name}] done: best epoch {best_epoch}/{epochs_run}  val F1 {m['val']['macro_f1']:.4f}  "
              f"test F1 {m['test']['macro_f1']:.4f}  ({seconds / 60:.1f} min)")
    return result


def run_experiments(cfg, methods: Optional[Sequence[str]] = None, fractions: Optional[Sequence[float]] = None,
                    seeds: Optional[Sequence[int]] = None, verbose: bool = True) -> None:
    device = get_device(cfg.runtime.device)
    bundle = DataBundle(cfg)
    runs = planned_runs(cfg, methods, fractions, seeds)
    todo = [r for r in runs if not run_done(cfg, *r)]
    if verbose:
        print(f"[run] device = {_device_name(device)}; {len(runs)} runs planned, {len(runs) - len(todo)} already done")
    t_start, n_run = time.perf_counter(), 0
    for i, (method, fraction, seed) in enumerate(runs, 1):
        why = stale_reason(cfg, method, fraction, seed)
        if why is None:
            continue
        if verbose:
            print(f"[run] ({i}/{len(runs)}) {run_name(method, fraction, seed)}" + ("" if why == "new" else f"  ({why})"))
        if method == "lp":
            train_lp(cfg, bundle, fraction, seed, device, verbose)
        else:
            train_gradient(cfg, bundle, method, fraction, seed, device, verbose)
        n_run += 1
        if verbose:
            left = sum(1 for r in runs[i:] if not run_done(cfg, *r))
            print(f"[run] {n_run} run(s) this session in {(time.perf_counter() - t_start) / 60:.1f} min; {left} left")


def load_run_model(cfg, method: str, fraction: float, seed: int, device) -> torch.nn.Module:
    path = run_dir(cfg, method, fraction, seed) / "model.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: checkpoints are saved for experiment.save_checkpoints only")
    model = _model(cfg, method)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval()
