"""Tables, hypotheses, comparisons, the selection rule, figures and RESULTS.md.

Story of the report:
  1. Is transfer learning needed? Training from scratch vs the four transfer methods (H1).
  2. When does it matter most? The gap by amount of training data (H2, data-efficiency curve).
  3. Which transfer method? Accuracy and cost (time, parameters, memory).
  4. What do the models look at? Grad-CAM grids (gradcam.py).
  5. Selection guide: the cheapest method within δ of the best, per amount of data, and the
     conclusion: (A) what this experiment shows, (B) context from the literature for
     situations it does not test.

Statistics: mean ± std over seeds, and 95% CIs from one hierarchical bootstrap over every
(method, fraction) cell (resample seeds, then test images, the same images for all cells). Below
100% the methods of one seed share a training subset, so the seeds of a fraction are resampled
jointly for all methods (paired). Verdict: "khác biệt có ý nghĩa" if the CI excludes 0, else
"chưa kết luận được".
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import plots
from .data import fraction_indices, load_split, subset_ranks
from .model import LABELS, METHODS, PRETRAINED, SHORT
from .stats import CellBootstrap, verdict
from .utils import frac_tag, output_paths, read_json, write_json

SUPPORTED, AGAINST, PARTLY, INCONCLUSIVE_H = "ủng hộ", "ngược với dự đoán", "ủng hộ một phần", "chưa kết luận được"

# Part B of the conclusion: situations this experiment does not test. Each row was checked
# against the source's abstract; the wording stays at what the source shows.
LITERATURE = [
    ("Dữ liệu test lệch phân phối so với dữ liệu train",
     "Full FT cao hơn LP trong phân phối nhưng có thể kém hơn ngoài phân phối",
     "[Kumar và cộng sự, 2022](https://arxiv.org/abs/2202.10054)", "Nhiều bộ dữ liệu có dịch chuyển phân phối"),
    ("Nhiều dữ liệu, train đủ lâu", "Train từ đầu đuổi kịp model pretrained; pretraining chủ yếu giúp hội tụ nhanh hơn",
     "[He và cộng sự, 2019](https://arxiv.org/abs/1811.08883)", "Phát hiện vật thể trên COCO"),
    ("Domain rất khác ImageNet", "Lợi ích từ ImageNet nhỏ; model nhỏ train từ đầu cạnh tranh được",
     "[Raghu và cộng sự, 2019](https://arxiv.org/abs/1902.07208)", "Ảnh y tế"),
    ("LoRA khi nhiều dữ liệu hoặc nhiệm vụ khó", "LoRA kém Full FT, nhưng quên kiến thức cũ ít hơn",
     "[Biderman và cộng sự, 2024](https://arxiv.org/abs/2405.09673)", "Mô hình ngôn ngữ lớn, không phải CNN"),
]


# --------------------------------------------------------------------------------------
# Loading and formatting
# --------------------------------------------------------------------------------------


def load_runs(cfg) -> Dict[Tuple[str, float, int], Dict]:
    out = {}
    for f in sorted(output_paths(cfg)["runs"].glob("*/result.json")):
        r = read_json(f)
        r["dir"] = str(f.parent)
        out[(r["method"], float(r["fraction"]), int(r["seed"]))] = r
    return out


def _seeds(runs, method: str, fraction: float) -> List[int]:
    return sorted(s for (m, f, s) in runs if m == method and abs(f - fraction) < 1e-9)


def _vals(runs, method: str, fraction: float, set_name: str, key: str) -> List[float]:
    return [runs[(method, fraction, s)]["metrics"][set_name][key] for s in _seeds(runs, method, fraction)]


def _fmt(v: Sequence[float], digits: int = 3) -> str:
    v = [x for x in v if x is not None]
    if len(v) == 0:
        return "—"
    v = np.asarray(v, dtype=float)
    return f"{v.mean():.{digits}f}" if len(v) == 1 else f"{v.mean():.{digits}f} ± {v.std():.{digits}f}"


def _ci(r: Dict) -> str:
    return f"{r['delta']:+.3f} [{r['ci_low']:+.3f}; {r['ci_high']:+.3f}]"


def _pct(f: float) -> str:
    return f"{f * 100:g}%"


def _mb(params: int) -> float:
    """Megabytes to store the parameters a method trains, in float32 (what a new task adds)."""
    return params * 4 / 1e6


def _lr(v: float) -> str:
    """1e-4 -> '1e-4'."""
    m, e = f"{float(v):.0e}".split("e")
    return f"{m}e{int(e)}"


def _minutes(runs, m: str, f: float) -> float:
    return float(np.mean([runs[(m, f, s)]["train_seconds"] for s in _seeds(runs, m, f)])) / 60


# --------------------------------------------------------------------------------------
# Bootstrap and comparisons
# --------------------------------------------------------------------------------------


def bootstrap(cfg, runs, set_name: str = "test") -> Optional[CellBootstrap]:
    cells, seeds_of, rel0, y0 = {}, {}, None, None
    for (m, f, s) in sorted(runs):
        key = (m, f)
        if key in cells:
            continue
        rows = []
        for seed in _seeds(runs, m, f):
            df = pd.read_csv(Path(runs[(m, f, seed)]["dir"]) / f"predictions_{set_name}.csv",
                             usecols=["rel", "label", "pred"])
            rel = df["rel"].tolist()
            if rel0 is None:
                rel0, y0 = rel, df["label"].to_numpy()
            elif rel != rel0:
                raise RuntimeError(f"{runs[(m, f, seed)]['dir']} was scored on a different {set_name} set")
            rows.append(df["pred"].to_numpy())
        cells[key], seeds_of[key] = np.stack(rows), _seeds(runs, m, f)
    if not cells:
        return None
    groups = {key: f"{key[0]}@{key[1]}" for key in cells}
    if cfg.experiment.get("resample_subsets", False):
        for f in sorted({k[1] for k in cells}):
            if f >= 1.0 - 1e-9:
                continue
            multi = [k for k in cells if k[1] == f and len(seeds_of[k]) > 1]
            if multi and len({tuple(seeds_of[k]) for k in multi}) == 1:
                for k in multi:
                    groups[k] = f"seeds@{f}"
            elif multi:
                print(f"[analysis] CẢNH BÁO: ở {_pct(f)} các phương pháp có bộ seed khác nhau - bootstrap không ghép cặp theo seed")
    return CellBootstrap(cells, groups, y0, len(cfg.classes), int(cfg.stats.n_boot), int(cfg.stats.bootstrap_seed))


def _judge(rows: List[Dict]) -> List[Dict]:
    for r in rows:
        r["verdict"] = verdict(r["ci_low"], r["ci_high"])
    return rows


def tl_vs_scratch(bs: Optional[CellBootstrap], fractions: List[float]) -> List[Dict]:
    """Every transfer method − Scratch, at every fraction."""
    if bs is None:
        return []
    return _judge([{"label": f"{SHORT[m]} − Scratch", "method": m, "fraction": f, "panel": f,
                    **bs.diff((m, f), ("scratch", f))}
                   for f in fractions for m in PRETRAINED if bs.has((m, f), ("scratch", f))])


def tl_pairs(bs: Optional[CellBootstrap], fractions: List[float]) -> List[Dict]:
    """The four transfer methods pairwise, at every fraction."""
    if bs is None:
        return []
    pairs = [(a, b) for i, a in enumerate(PRETRAINED) for b in PRETRAINED[i + 1:]]
    return _judge([{"label": f"{SHORT[a]} − {SHORT[b]}", "a": a, "b": b, "fraction": f, "panel": f,
                    **bs.diff((a, f), (b, f))} for f in fractions for a, b in pairs if bs.has((a, f), (b, f))])


def hypotheses(cfg, bs: Optional[CellBootstrap], fractions: List[float], vs: List[Dict]) -> List[Dict]:
    """H1: every transfer method beats Scratch at every fraction (every CI above 0).
    H2: the gap is larger with little data (CI of the difference of gaps above 0)."""
    rows = []
    if bs is None:
        return rows
    cells = [r for r in vs if r["fraction"] in fractions]
    expected = len(PRETRAINED) * len(fractions)
    if cells:
        weakest = min(cells, key=lambda c: c["ci_low"])
        n_pos, n_neg = sum(c["ci_low"] > 0 for c in cells), sum(c["ci_high"] < 0 for c in cells)
        v = SUPPORTED if n_pos == expected else AGAINST if n_neg else PARTLY if n_pos else INCONCLUSIVE_H
        rows.append({"id": "H1", "claim": "Cả 4 cách transfer learning đều tốt hơn train từ đầu, ở mọi tỉ lệ dữ liệu",
                     "measure": "Δ Macro-F1 test (phương pháp − Scratch), từng ô",
                     "estimate": f"{n_pos}/{expected} ô có cận dưới KTC > 0; ô yếu nhất: {weakest['label']} ở "
                                 f"{_pct(weakest['fraction'])}: {_ci(weakest)}", "verdict": v})
    small, full = float(cfg.analysis.small_fraction), float(cfg.analysis.full_fraction)
    tl = [m for m in PRETRAINED if bs.has((m, small), ("scratch", small), (m, full), ("scratch", full))]
    if tl:
        w = {}
        for m in tl:
            for key, s in (((m, small), 1), (("scratch", small), -1), ((m, full), -1), (("scratch", full), 1)):
                w[key] = w.get(key, 0.0) + s / len(tl)
        r = bs.contrast(w)
        v = SUPPORTED if r["ci_low"] > 0 else AGAINST if r["ci_high"] < 0 else INCONCLUSIVE_H
        rows.append({"id": "H2", "claim": f"Lợi thế của transfer learning so với train từ đầu lớn hơn khi ít dữ liệu "
                                          f"({_pct(small)} so với {_pct(full)})",
                     "measure": f"(TL − Scratch ở {_pct(small)}) − (TL − Scratch ở {_pct(full)}), TL = trung bình {len(tl)} cách",
                     "estimate": _ci(r), "verdict": v, **r})
    return rows


# --------------------------------------------------------------------------------------
# Descriptive tables
# --------------------------------------------------------------------------------------


def main_table(runs, fraction: float) -> pd.DataFrame:
    rows = []
    for m in METHODS:
        seeds = _seeds(runs, m, fraction)
        if not seeds:
            continue
        rs = [runs[(m, fraction, s)] for s in seeds]
        r0 = rs[0]
        rows.append({
            "Phương pháp": LABELS[m],
            "Tham số train": f"{r0['trainable_params']:,}".replace(",", "."),
            "% tham số": f"{100 * r0['trainable_params'] / r0['total_params']:.2f}",
            "Seed": len(seeds),
            "Macro-F1 test": _fmt(_vals(runs, m, fraction, "test", "macro_f1")),
            "Accuracy test": _fmt(_vals(runs, m, fraction, "test", "accuracy")),
            "Macro-F1 val": _fmt(_vals(runs, m, fraction, "val", "macro_f1")),
            "Epoch tốt nhất / đã chạy": "—" if m == "lp" else ", ".join(f"{r['best_epoch']}/{r['epochs_run']}" for r in rs),
            "Train acc lúc tốt nhất": "—" if m == "lp" else _fmt([r.get("train_acc_at_best") for r in rs]),
        })
    return pd.DataFrame(rows)


def curve_table(runs, fractions: List[float], sizes: Dict[float, int]) -> pd.DataFrame:
    rows = []
    for m in METHODS:
        if not any(_seeds(runs, m, f) for f in fractions):
            continue
        row = {"Phương pháp": LABELS[m]}
        for f in fractions:
            row[f"{_pct(f)} ({sizes.get(f, '?')} ảnh)"] = _fmt(_vals(runs, m, f, "test", "macro_f1"))
        rows.append(row)
    return pd.DataFrame(rows)


def per_class_table(runs, fraction: float, classes: Sequence[str]) -> pd.DataFrame:
    rows = []
    for m in METHODS:
        v = _vals(runs, m, fraction, "test", "f1_per_class")
        if v:
            rows.append({"Phương pháp": LABELS[m], **{c: _fmt([x[c] for x in v]) for c in classes}})
    return pd.DataFrame(rows)


def cost_table(runs, fractions: List[float], full: float) -> pd.DataFrame:
    rows = []
    for m in METHODS:
        fs = [f for f in fractions if _seeds(runs, m, f)]
        if not fs:
            continue
        r0 = runs[(m, fs[-1], _seeds(runs, m, fs[-1])[0])]
        row = {"Phương pháp": LABELS[m], "Tham số train": f"{r0['trainable_params']:,}".replace(",", "."),
               "Dung lượng riêng mỗi bài toán (MB)": f"{_mb(r0['trainable_params']):.2f}"}
        for f in fs:
            row[f"Phút / lượt, {_pct(f)}"] = _fmt([runs[(m, f, s)]["train_seconds"] / 60 for s in _seeds(runs, m, f)], 1)
        if _seeds(runs, m, full):
            row[f"Bộ nhớ GPU đỉnh (MB), {_pct(full)}"] = _fmt([runs[(m, full, s)].get("peak_gpu_mb")
                                                                for s in _seeds(runs, m, full)], 0)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Selection rule
# --------------------------------------------------------------------------------------


def recommend(mean: Dict[str, float], minutes: Dict[str, float], params: Dict[str, int], delta: float,
              time_tie: float = 0.0) -> Tuple[str, List[str], str]:
    """Best = highest mean macro-F1; candidates = every method with mean ≥ best − δ;
    recommended = the candidate with the shortest training time per run (the rule in the report).
    Optional: with ``time_tie`` > 0, candidates within that relative margin of the fastest time
    count as equally fast and the one with fewer trained parameters wins (default 0 = off).
    Returns (best, candidates by F1, recommended)."""
    best = max(mean, key=lambda m: (mean[m], -minutes[m]))
    cands = sorted((m for m in mean if mean[m] >= mean[best] - delta - 1e-12), key=lambda m: -mean[m])
    fastest = min(cands, key=lambda m: (minutes[m], params[m]))
    near = [m for m in cands if minutes[m] <= minutes[fastest] * (1.0 + time_tie)]
    return best, cands, min(near, key=lambda m: (params[m], minutes[m]))


def selection(cfg, bs: Optional[CellBootstrap], runs, fractions: List[float], sizes: Dict[float, int]) -> List[Dict]:
    sc = cfg.selection
    delta, tie = float(sc.delta), float(sc.time_tie)
    out = []
    if bs is None:
        return out
    for f in fractions:
        cand = [m for m in METHODS if bs.has((m, f))]
        if not cand:
            continue
        mean = {m: float(bs.point[bs.keys.index((m, f))]) for m in cand}
        minutes = {m: _minutes(runs, m, f) for m in cand}
        params = {m: int(runs[(m, f, _seeds(runs, m, f)[0])]["trainable_params"]) for m in cand}
        best, cands, rec = recommend(mean, minutes, params, delta, tie)
        out.append({"fraction": f, "n_train": sizes.get(f), "best": best, "candidates": cands, "recommended": rec,
                    "vs_best": None if rec == best else bs.diff((rec, f), (best, f)),
                    "sensitivity": {float(d): recommend(mean, minutes, params, float(d), tie)[2] for d in sc.sensitivity},
                    "mean": mean, "minutes": minutes, "params": params, "delta": delta, "time_tie": tie})
    return out


def selection_table(sel: List[Dict]) -> pd.DataFrame:
    rows = []
    for s in sel:
        rec, best = s["recommended"], s["best"]
        row = {"Dữ liệu train": f"{_pct(s['fraction'])} ({s['n_train']} ảnh)",
               "Cao nhất": f"{SHORT[best]} ({s['mean'][best]:.3f}; {s['minutes'][best]:.1f} phút)",
               f"Ứng viên (≥ cao nhất − {s['delta']:g})": ", ".join(f"{SHORT[m]} ({s['mean'][m]:.3f})" for m in s["candidates"]),
               "Khuyến nghị": f"**{SHORT[rec]}** ({s['mean'][rec]:.3f}; {s['minutes'][rec]:.1f} phút)",
               "Δ so với cao nhất [KTC 95%]": "—" if s["vs_best"] is None else _ci(s["vs_best"])}
        for d, m in s["sensitivity"].items():
            row[f"Nếu δ = {d:g}"] = SHORT[m]
        rows.append(row)
    return pd.DataFrame(rows)


def constraints_table(runs, pairs: List[Dict], hyps: List[Dict], full: float, small: float) -> pd.DataFrame:
    """Answers read from the measured columns, not from the rule."""
    rows = []
    tl = [m for m in PRETRAINED if _seeds(runs, m, full)]
    if tl:
        mean = {m: float(np.mean(_vals(runs, m, full, "test", "macro_f1"))) for m in tl}
        mins = {m: _minutes(runs, m, full) for m in tl}
        params = {m: runs[(m, full, _seeds(runs, m, full)[0])]["trainable_params"] for m in tl}
        fast = min(tl, key=lambda m: mins[m])
        rows.append(("Cần train nhanh nhất, ít GPU", "Cách nào train nhanh nhất mà vẫn dùng được?",
                     f"{SHORT[fast]}: {mins[fast]:.1f} phút/lượt, Macro-F1 {mean[fast]:.3f} ({_pct(full)} dữ liệu)"))
        rows.append(("Nhiều bài toán, phải lưu nhiều model", "Cách nào lưu ít nhất cho mỗi bài toán?",
                     "; ".join(f"{SHORT[m]}: {_mb(params[m]):.2f} MB, Macro-F1 {mean[m]:.3f}"
                               for m in sorted(tl, key=lambda m: params[m])[:2])))
        order = sorted(tl, key=lambda m: -mean[m])
        txt = f"{SHORT[order[0]]} ({mean[order[0]]:.3f})"
        if len(order) > 1:
            p = next((r for r in pairs if r["fraction"] == full and {r["a"], r["b"]} == {order[0], order[1]}), None)
            if p is not None:                                   # Δ = first − second
                d = p if p["a"] == order[0] else {"delta": -p["delta"], "ci_low": -p["ci_high"], "ci_high": -p["ci_low"]}
                txt += f"; so với {SHORT[order[1]]}: {_ci(d)}, {p['verdict']}"
        rows.append(("Cần độ chính xác cao nhất", "Cách đứng đầu có hơn rõ rệt cách thứ hai không?", txt))
    hs = {h["id"]: h for h in hyps}
    if hs:
        txt = "; ".join(f"{k}: {h['verdict']}" + (f" ({h['estimate']})" if k == "H2" else "") for k, h in hs.items())
        rows.append(("Có nên train từ đầu không?", f"Khoảng cách bao nhiêu, có thu hẹp từ {_pct(small)} đến {_pct(full)} không?", txt))
    return pd.DataFrame(rows, columns=["Tình huống", "Câu hỏi", "Theo số liệu đồ án"])


def _pareto_data(sel: List[Dict], runs) -> List[Dict]:
    return [{"title": f"{_pct(s['fraction'])} dữ liệu ({s['n_train']} ảnh)", "best": s["best"], "recommended": s["recommended"],
             "points": {m: {"minutes": s["minutes"][m], "mean": s["mean"][m],
                            "std": float(np.std(_vals(runs, m, s["fraction"], "test", "macro_f1")))} for m in s["mean"]}}
            for s in sel]


# --------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------


def checks(cfg, runs) -> List[Tuple[str, str, str]]:
    """(check, status, detail); status is ĐẠT, KHÔNG ĐẠT or LƯU Ý."""
    from .train import budget_matches, lr_matches, planned_runs, subset_matches, subset_seed

    ok = lambda b: "ĐẠT" if b else "KHÔNG ĐẠT"  # noqa: E731
    sm = read_json(output_paths(cfg)["splits"] / "summary.json")
    df = load_split(cfg, with_paths=False)
    out = [("Không còn ảnh trùng hoàn toàn (MD5) trong TrashNet", ok(df["md5"].duplicated().sum() == 0),
            f"đã loại {len(sm['exact_duplicates_removed'])} ảnh; train/val/test = {sm['sizes']}"),
           ("Ảnh test có ảnh gần trùng trong train (pHash ≤ "
            f"{sm['near_duplicate_hamming']}; chỉ báo, không loại)", "LƯU Ý" if sm["test_near_duplicates_of_train"] else "ĐẠT",
            f"{sm['test_near_duplicates_of_train']} ảnh")]
    tr = df[df.split == "train"].reset_index(drop=True)
    fr = sorted(float(f) for f in cfg.experiment.fractions)
    good, sizes_txt = True, ""
    for s in sorted({subset_seed(cfg, int(s)) for s in cfg.experiment.seeds}):
        ranks = subset_ranks(tr["label"].to_numpy(), s, len(cfg.classes))
        sets = [set(fraction_indices(tr, f, ranks)) for f in fr]
        good &= all(a <= b for a, b in zip(sets, sets[1:]))
        good &= all(set(tr.loc[sorted(x), "label"]) == set(range(len(cfg.classes))) for x in sets)
        sizes_txt = ", ".join(f"{_pct(f)}: {len(x)} ảnh" for f, x in zip(fr, sets))
    good &= bool((tr["train_rank"].to_numpy() == subset_ranks(tr["label"].to_numpy(), int(cfg.split.seed),
                                                               len(cfg.classes))).all())
    out.append(("Tập con theo tỉ lệ lồng nhau và đủ 6 lớp, ở mọi seed", ok(good), sizes_txt))
    fp = {}
    for (m, f, s), r in runs.items():
        if r.get("subset_fingerprint"):
            fp.setdefault((f, subset_seed(cfg, s)), set()).add(r["subset_fingerprint"])
    out.append(("Mọi phương pháp dùng đúng cùng tập con train ở mỗi (tỉ lệ, seed)", ok(all(len(v) == 1 for v in fp.values())),
                f"{len(fp)} cặp (tỉ lệ, seed)"))
    fps = {name: {r["fingerprints"][name] for r in runs.values()} for name in ("val", "test")}
    out.append(("Mọi lượt chấm trên đúng cùng tập val và test", ok(all(len(v) == 1 for v in fps.values())),
                ", ".join(f"{k}: {len(v)} phiên bản" for k, v in fps.items())))
    lp = [r.get("converged", True) for (m, _, _), r in runs.items() if m == "lp"]
    out.append(("Hồi quy logistic (LP) hội tụ", ok(all(lp)), f"{sum(lp)}/{len(lp)} lượt"))
    frozen, worst = True, 0.0
    for r in runs.values():
        c = r.get("checks", {})
        frozen &= c.get("frozen_params_unchanged", True) and c.get("frozen_bn_stats_unchanged", True)
        worst = max(worst, c.get("frozen_params_max_diff", 0.0), c.get("frozen_bn_stats_max_diff", 0.0))
    out.append(("Phần bị đóng băng không đổi (tham số, và thống kê BN của phần không train)", ok(frozen),
                f"max Δ = {worst:.1e}"))
    stale = [Path(r["dir"]).name for r in runs.values()
             if not (budget_matches(cfg, r) and subset_matches(cfg, r) and lr_matches(cfg, r))]
    out.append(("Mọi lượt dùng đúng ngân sách epoch, tập con và learning rate của config hiện tại", ok(not stale),
                ", ".join(stale) if stale else "đúng"))
    hit = [Path(r["dir"]).name for (m, _, _), r in runs.items()
           if m != "lp" and r["epochs_run"] >= r["max_epochs"] and r["best_epoch"] > 0.8 * r["max_epochs"]]
    out.append(("Lượt chạy hết trần epoch với epoch tốt nhất trong 20% epoch cuối (có thể cần ngân sách dài hơn)",
                "LƯU Ý" if hit else "ĐẠT", ", ".join(hit) if hit else "không có"))
    gpus = sorted({r["device_name"] for r in runs.values() if r.get("device_name")})
    out.append(("Mọi lượt chạy trên cùng loại thiết bị (thời gian train so sánh được)", "LƯU Ý" if len(gpus) > 1 else "ĐẠT",
                ", ".join(gpus) if gpus else "không ghi"))
    missing = [f"{m}_{frac_tag(f)}_s{s}" for m, f, s in planned_runs(cfg) if (m, f, s) not in runs]
    out.append(("Đủ mọi lượt đã lên kế hoạch", ok(not missing), f"thiếu {len(missing)}: {', '.join(missing[:6])}"
                if missing else f"{len(runs)} lượt"))
    return out


# --------------------------------------------------------------------------------------
# Conclusion and report
# --------------------------------------------------------------------------------------


def conclusions(hyps: List[Dict], sel: List[Dict]) -> List[str]:
    """Part A: sentences built only from this experiment's numbers."""
    lines = [f"- **{h['id']} – {h['claim']}: {h['verdict']}.** {h['estimate']}." for h in hyps]
    for s in sel:
        rec, best = s["recommended"], s["best"]
        head = f"- **{_pct(s['fraction'])} dữ liệu ({s['n_train']} ảnh train):** theo quy tắc chọn (δ = {s['delta']:g}), nên chọn "
        if rec == best:
            lines.append(head + f"**{SHORT[rec]}**: Macro-F1 cao nhất ({s['mean'][rec]:.3f}) và không có cách nào rẻ hơn "
                                f"mà kém không quá δ.")
        else:
            faster = s["minutes"][rec] < s["minutes"][best] * (1.0 - s.get("time_tie", 0.0))
            why = ("train nhanh hơn" if faster else
                   "thời gian train ngang nhau, được chọn vì ít tham số hơn (lưu ít hơn)")
            lines.append(head + f"**{SHORT[rec]}** ({s['mean'][rec]:.3f}; {s['minutes'][rec]:.1f} phút/lượt) thay cho cách cao "
                                f"nhất {SHORT[best]} ({s['mean'][best]:.3f}; {s['minutes'][best]:.1f} phút/lượt): {why}. "
                                f"Chênh lệch {_ci(s['vs_best'])}.")
    if sel:
        ds = sorted({d for s in sel for d in s["sensitivity"]} | {sel[0]["delta"]})
        per = []
        for s in sel:
            choice = {**s["sensitivity"], s["delta"]: s["recommended"]}
            per.append(f"{_pct(s['fraction'])}: " + " / ".join(SHORT[choice[d]] for d in ds))
        lines.append(f"- **Khuyến nghị theo δ** (δ = {' / '.join(f'{d:g}' for d in ds)}): " + "; ".join(per) + ".")
    return lines


def _md(df: Optional[pd.DataFrame]) -> str:
    if df is None or df.empty:
        return "_(chưa có dữ liệu)_\n"
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body]) + "\n"


def _comp_df(rows: List[Dict]) -> pd.DataFrame:
    return pd.DataFrame([{"Tỉ lệ dữ liệu": _pct(r["fraction"]), "So sánh": r["label"], "Δ Macro-F1": f"{r['delta']:+.3f}",
                          "KTC 95%": f"[{r['ci_low']:+.3f}; {r['ci_high']:+.3f}]", "Kết luận": r["verdict"]} for r in rows])


def analyze(cfg, verbose: bool = True) -> Path:
    paths = output_paths(cfg)
    out = paths["analysis"]
    figs_dir = out / "figures"
    runs = load_runs(cfg)
    if not runs:
        raise FileNotFoundError("Run scripts/run_experiments.py first")
    sm = read_json(paths["splits"] / "summary.json")
    sizes = {float(k): v for k, v in sm["fraction_sizes"].items()}
    fractions = sorted({f for (_, f, _) in runs})
    full = float(cfg.analysis.full_fraction) if float(cfg.analysis.full_fraction) in fractions else fractions[-1]
    small = fractions[0]
    classes = list(cfg.classes)
    if verbose:
        print(f"[analysis] {len(runs)} runs; fractions {fractions}; bootstrapping ...")

    bs = bootstrap(cfg, runs, "test")
    vs = tl_vs_scratch(bs, fractions)
    pairs = tl_pairs(bs, fractions)
    hyps = hypotheses(cfg, bs, fractions, vs)
    sel = selection(cfg, bs, runs, fractions, sizes)
    chk = checks(cfg, runs)

    figs = {}
    series = {m: {f: _vals(runs, m, f, "test", "macro_f1") for f in fractions if _seeds(runs, m, f)}
              for m in METHODS if any(_seeds(runs, m, f) for f in fractions)}
    figs["curve"] = plots.fraction_curve(series, sizes, "Macro-F1 trên TrashNet test",
                                         "Hình 1 · Macro-F1 theo lượng dữ liệu train",
                                         "đường = trung bình các seed, dải = ±1 độ lệch chuẩn", figs_dir / "h1_data_efficiency.png")
    at_full = {m: _vals(runs, m, full, "test", "macro_f1") for m in METHODS if _seeds(runs, m, full)}
    figs["bars"] = plots.method_bars(at_full, "Macro-F1 trên TrashNet test", f"Hình 2 · Macro-F1 với {_pct(full)} dữ liệu train",
                                     "cột = trung bình, chấm = từng seed", figs_dir / "h2_bars_full.png")
    if sel:
        figs["selection"] = plots.pareto_panels(_pareto_data(sel, runs), float(cfg.selection.delta),
                                                "Hình 3 · Độ chính xác, chi phí và quy tắc chọn", figs_dir / "h3_selection.png")
    seed0 = int(cfg.experiment.seeds[0])
    curves, kept = {}, {}
    for m in METHODS:
        if m != "lp" and (m, full, seed0) in runs:
            hist = read_json(Path(runs[(m, full, seed0)]["dir"]) / "history.json")
            curves[m] = [h["val_macro_f1"] for h in hist]
            kept[m] = int(runs[(m, full, seed0)]["best_epoch"])
    lp_val = runs[("lp", full, seed0)]["metrics"]["val"]["macro_f1"] if ("lp", full, seed0) in runs else None
    if curves:
        figs["learning"] = plots.learning_curves(curves, lp_val, f"Hình 4 · Macro-F1 val theo epoch ({_pct(full)} dữ liệu, seed {seed0})",
                                                 "vòng tròn = epoch được giữ lại (val cao nhất)", figs_dir / "h4_learning_curves.png",
                                                 best_epochs=kept)
    if vs:
        figs["forest_vs"] = plots.forest(vs, fractions, lambda f: f"{_pct(f)} dữ liệu", figs_dir / "h5_tl_vs_scratch.png",
                                         "Δ Macro-F1 test", "Hình 5 · Transfer learning − train từ đầu")
    if pairs:
        figs["forest_pairs"] = plots.forest(pairs, fractions, lambda f: f"{_pct(f)} dữ liệu", figs_dir / "h6_tl_pairs.png",
                                            "Δ Macro-F1 test", "Hình 6 · So sánh 4 cách transfer learning")
    pc = {m: {c: [x[c] for x in _vals(runs, m, full, "test", "f1_per_class")] for c in classes}
          for m in METHODS if _seeds(runs, m, full)}
    figs["per_class"] = plots.per_class_bars(pc, classes, f"Hình 7a · F1 từng lớp trên test ({_pct(full)} dữ liệu)",
                                             figs_dir / "h7a_per_class.png")
    mats = {m: sum(np.array(runs[(m, full, s)]["metrics"]["test"]["confusion"]) for s in _seeds(runs, m, full))
            for m in METHODS if _seeds(runs, m, full)}
    figs["confusion"] = plots.confusion_grid(mats, classes, f"Hình 7b · Ma trận nhầm lẫn trên test ({_pct(full)} dữ liệu, cộng các seed)",
                                             figs_dir / "h7b_confusion.png")

    gc_file = out / "gradcam_summary.json"
    gc = read_json(gc_file) if gc_file.exists() else None
    write_json(out / "analysis.json", {"fractions": fractions, "hypotheses": hyps, "tl_vs_scratch": vs, "tl_pairs": pairs,
                                       "selection": sel, "checks": [{"check": c, "status": s, "detail": d} for c, s, d in chk]})
    text = _report(cfg, runs, sm, sizes, fractions, full, small, hyps, vs, pairs, sel, chk, figs, gc, out)
    (out / "RESULTS.md").write_text(text, encoding="utf-8")
    if verbose:
        print(f"[analysis] wrote {out / 'RESULTS.md'}")
        for h in hyps:
            print(f"[analysis] {h['id']}: {h['verdict']}  ({h['estimate']})")
        for s in sel:
            print(f"[analysis] {_pct(s['fraction'])}: best {SHORT[s['best']]}, recommended {SHORT[s['recommended']]}")
        bad = [c for c, s, _ in chk if s == "KHÔNG ĐẠT"]
        if bad:
            print(f"[analysis] KIỂM TRA KHÔNG ĐẠT: {bad}")
    return out / "RESULTS.md"


def _report(cfg, runs, sm, sizes, fractions, full, small, hyps, vs, pairs, sel, chk, figs, gc, out: Path) -> str:
    def rel(p) -> str:
        """Path relative to the analysis folder, also for paths written on another machine."""
        p = Path(p)
        try:
            return p.relative_to(out).as_posix()
        except ValueError:
            parts = p.parts
            return "/".join(parts[parts.index("analysis") + 1:]) if "analysis" in parts else p.name

    n_seeds = len(cfg.experiment.seeds)
    delta = float(cfg.selection.delta)
    tr = cfg.train
    L = ["# Kết quả: so sánh các chiến lược transfer learning – phân loại 6 lớp rác trên TrashNet (ResNet-50)", ""]
    used = ", ".join("{} ({} ảnh)".format(_pct(f), sizes.get(f, "?")) for f in fractions)
    L += [f"- **Dữ liệu:** TrashNet, train/val/test = {sm['sizes']['train']}/{sm['sizes']['val']}/{sm['sizes']['test']} ảnh; "
          f"train dùng {used}; mỗi seed rút tập con riêng, lồng nhau và phân tầng; mọi phương pháp cùng seed dùng chung tập con.",
          f"- **Phương pháp:** {', '.join(LABELS[m] for m in METHODS if any(k[0] == m for k in runs))}. {n_seeds} seed; LP tất định nên chạy 1 lần cho mỗi tập con.",
          f"- **Train:** learning rate phổ biến, không dò: {_lr(tr.lr_pretrained)} cho trọng số ImageNet được mở, {_lr(tr.lr_new)} cho "
          "phần khởi tạo mới. Giữ epoch có Macro-F1 val cao nhất; LP chọn hệ số C trên val. Tập test chỉ dùng để báo kết quả.",
          f"- **Thống kê:** trung bình ± độ lệch chuẩn qua các seed; KTC 95% từ bootstrap phân cấp ({int(cfg.stats.n_boot)} lần: "
          "lấy mẫu lại seed, rồi ảnh test). KTC không chứa 0 thì \"khác biệt có ý nghĩa\", ngược lại \"chưa kết luận được\".",
          f"- **Quy tắc chọn:** ở mỗi tỉ lệ dữ liệu, chọn cách train nhanh nhất mà Macro-F1 không kém cách cao nhất quá "
          f"δ = {delta:g}" + (f"; thời gian chênh dưới {float(cfg.selection.time_tie) * 100:g}% thì chọn cách ít tham số hơn."
                               if float(cfg.selection.time_tie) > 0 else "."), ""]
    L += ["## Kiểm tra tính đúng", "", "| Kiểm tra | Kết quả | Chi tiết |", "| --- | --- | --- |"]
    L += [f"| {c} | {s} | {d} |" for c, s, d in chk]
    L += ["", "Có dòng KHÔNG ĐẠT thì sửa và chạy lại trước khi diễn giải.", ""]

    fig_line = f"Hình 2: `{rel(figs['bars'])}`" + (f" · Hình 4 (học theo epoch): `{rel(figs['learning'])}`" if "learning" in figs else "")
    L += [f"## 1. Kết quả chính ({_pct(full)} dữ liệu train)", "", "**Bảng 1**", "", _md(main_table(runs, full)), fig_line,
          "", "**F1 từng lớp trên test**", "", _md(per_class_table(runs, full, list(cfg.classes))),
          f"Hình 7a: `{rel(figs['per_class'])}` · Hình 7b: `{rel(figs['confusion'])}`", ""]

    L += ["## 2. Có cần transfer learning không?", "", "**Bảng 2 – Giả thuyết**", "",
          "| Mã | Phát biểu | Phép đo | Ước lượng | Kết luận |", "| --- | --- | --- | --- | --- |"]
    L += [f"| {h['id']} | {h['claim']} | {h['measure']} | {h['estimate']} | **{h['verdict']}** |" for h in hyps]
    if not hyps:
        L += ["| — | _(chưa đủ dữ liệu)_ | | | |"]
    L += ["", "H1 được ủng hộ khi cả 16 ô có KTC nằm trên 0.", "",
          "**Từng phương pháp − train từ đầu**", "", _md(_comp_df(vs))]
    if "forest_vs" in figs:
        L += [f"Hình 5: `{rel(figs['forest_vs'])}`", ""]

    L += ["## 3. Theo lượng dữ liệu train", "", "**Bảng 3 – Macro-F1 test** (trung bình ± độ lệch chuẩn qua các seed)", "",
          _md(curve_table(runs, fractions, sizes)), f"Hình 1: `{rel(figs['curve'])}`", ""]

    L += ["## 4. So sánh 4 cách transfer learning", "", _md(_comp_df(pairs))]
    if "forest_pairs" in figs:
        L += [f"Hình 6: `{rel(figs['forest_pairs'])}`", ""]
    L += [f"Với {sm['sizes']['test']} ảnh test, hai cách chênh nhau dưới khoảng 0,04 thường \"chưa kết luận được\": viết \"không phát hiện "
          "khác biệt\", không viết \"bằng nhau\". Khi đó lựa chọn dựa vào chi phí (mục 5, 7).", ""]

    L += ["## 5. Chi phí", "",
          "**Bảng 4** (dung lượng riêng = phần tham số được train, float32: thứ phải lưu thêm cho mỗi bài toán mới. Thời gian "
          "gồm cả chấm val mỗi epoch; LP gồm trích feature và chọn C. Bộ nhớ GPU đo trong các bước train, cùng batch. Chi phí "
          "suy luận như nhau: cả 5 cách đều là một ResNet-50, nhánh LoRA gộp được vào trọng số.)", "",
          _md(cost_table(runs, fractions, full))]

    L += ["## 6. Grad-CAM", ""]
    if gc:
        L += [f"Model {_pct(gc['fraction'])} dữ liệu, seed {gc['seed']}; mỗi lưới: một hàng một ảnh, một cột một phương pháp. "
              "Ảnh chọn theo quy tắc với seed cố định. Đếm tay bằng CSV đi kèm (cột `vung_chu_y_*`: `tren_vat` / `ngoai_vat`) "
              "rồi báo \"M trên N ảnh heatmap nằm trên vật\" cho từng phương pháp. Grad-CAM cho biết model dựa vào vùng nào, "
              "không chứng minh quan hệ nhân quả.", ""]
        L += [f"- `{rel(p)}`" for p in gc["grids"]]
        L += [""]
    else:
        L += ["_(chưa chạy scripts/make_gradcam.py)_", ""]

    L += ["## 7. Chiến lược lựa chọn", "", f"**Bảng 5 – Quy tắc chọn theo lượng dữ liệu** (δ = {delta:g})", "",
          _md(selection_table(sel))]
    if "selection" in figs:
        L += [f"Hình 3: `{rel(figs['selection'])}`", ""]
    L += ["**Bảng 6 – Theo ràng buộc thực tế** (đọc từ các cột đo được, không phải từ quy tắc)", "",
          _md(constraints_table(runs, pairs, hyps, full, small))]

    L += ["## 8. Kết luận", "", "### Phần A – Từ thực nghiệm (ResNet-50, TrashNet, công thức train này)", ""]
    L += conclusions(hyps, sel) or ["_(chưa đủ dữ liệu)_"]
    L += ["", "### Phần B – Bối cảnh từ tài liệu (đồ án không kiểm chứng các tình huống này)", "",
          "| Tình huống | Xu hướng trong tài liệu | Nguồn | Bối cảnh của nguồn |", "| --- | --- | --- | --- |"]
    L += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in LITERATURE]
    L += ["", "## Cách phát biểu", "",
          "| Bằng chứng | Được viết | Không viết |", "| --- | --- | --- |",
          "| KTC của hiệu số không chứa 0 | \"X tốt hơn Y [Δ, KTC] trong thí nghiệm này\" | \"chứng minh\", \"luôn luôn\" |",
          "| KTC chứa 0 | \"không phát hiện khác biệt\", \"chưa kết luận được\" | \"hòa nhau\", \"bằng nhau\" |",
          f"| Khuyến nghị theo quy tắc | \"theo quy tắc chọn (δ = {delta:g}), nên chọn …\" | \"… là phương pháp tốt nhất\" |",
          "",
          f"- Kết luận gắn với phạm vi: TrashNet, ResNet-50, {n_seeds} seed, learning rate cố định (không dò).",
          "- Train acc đo trên ảnh train đã augment, nên thấp hơn độ chính xác trên ảnh gốc.", ""]
    return "\n".join(L)
