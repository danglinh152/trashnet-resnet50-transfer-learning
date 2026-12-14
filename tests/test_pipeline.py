import json

import pytest

from conftest import tiny_config


@pytest.mark.slow
def test_full_pipeline_on_synthetic_data(synthetic_data, tmp_path):
    from wastecmp.analysis import analyze
    from wastecmp.data import build_splits
    from wastecmp.gradcam import make_gradcam
    from wastecmp.train import planned_runs, run_done, run_experiments

    cfg = tiny_config(synthetic_data, tmp_path)
    summary = build_splits(cfg, verbose=False)
    assert len(summary["exact_duplicates_removed"]) == 1
    assert summary["fraction_sizes"]["0.5"] < summary["fraction_sizes"]["1.0"] == summary["sizes"]["train"]

    out = tmp_path / "outputs"
    run_experiments(cfg, verbose=False)
    stamp = {p: p.stat().st_mtime for p in (out / "runs").glob("*/result.json")}
    run_experiments(cfg, verbose=False)                   # resume: nothing to do
    assert stamp == {p: p.stat().st_mtime for p in (out / "runs").glob("*/result.json")}
    assert all(run_done(cfg, *r) for r in planned_runs(cfg))

    names = sorted(p.name for p in (out / "runs").iterdir())
    assert len(names) == 4 * 2 * 2 + 3                    # LP: one per distinct subset (0.5 × 2 seeds, 1.0 once)
    assert {"lp_f050_s42", "lp_f050_s43", "lp_f100_s42"} <= set(names) and "lp_f100_s43" not in names
    res = {n: json.loads((out / "runs" / n / "result.json").read_text()) for n in names}
    for f in ("f050", "f100"):
        for s in ("s42", "s43"):
            assert len({r["subset_fingerprint"] for n, r in res.items() if f"_{f}_{s}" in n}) == 1, (f, s)
    assert res["full_f050_s42"]["subset_fingerprint"] != res["full_f050_s43"]["subset_fingerprint"]
    assert res["full_f100_s42"]["lrs"] == {"lr_pretrained": 1e-4, "lr_new": 1e-3}
    ckpts = sorted(p.parent.name for p in (out / "runs").glob("*/model.pt"))
    assert ckpts == ["full_f100_s42", "lora_f100_s42", "lp_f100_s42", "partial_f100_s42", "scratch_f100_s42"]

    gc = make_gradcam(cfg, verbose=False)
    assert gc["methods"] == ["scratch", "lp", "partial", "full", "lora"] and gc["grids"]

    analyze(cfg, verbose=False)
    an = out / "analysis"
    analysis = json.loads((an / "analysis.json").read_text())
    failed = [c for c in analysis["checks"] if c["status"] == "KHÔNG ĐẠT"]
    assert not failed, failed
    assert [h["id"] for h in analysis["hypotheses"]] == ["H1", "H2"]
    assert [s["fraction"] for s in analysis["selection"]] == [0.5, 1.0]
    for s in analysis["selection"]:
        assert s["best"] in s["candidates"] and s["recommended"] in s["candidates"]
        assert set(s["sensitivity"]) == {"0.02", "0.05"}
    text = (an / "RESULTS.md").read_text(encoding="utf-8")
    for heading in ("Chiến lược lựa chọn", "Grad-CAM", "Phần A", "Phần B"):
        assert heading in text, heading
    for name in ("h1_data_efficiency", "h2_bars_full", "h3_selection", "h4_learning_curves", "h5_tl_vs_scratch",
                 "h6_tl_pairs", "h7a_per_class", "h7b_confusion"):
        assert (an / "figures" / f"{name}.png").exists(), name
