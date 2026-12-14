import json

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import tiny_config


def _fake_checkpoints(cfg, out):
    """Untrained models saved where training puts them; scratch only in runs_demo (retrained apart)."""
    from wastecmp.model import build_model

    where = {"scratch": "runs_demo", "lp": "runs", "partial": "runs", "full": "runs", "lora": "runs"}
    for m, sub in where.items():
        d = out / sub / f"{m}_f100_s42"
        d.mkdir(parents=True)
        torch.save(build_model(m, 6, None).state_dict(), d / "model.pt")
        (d / "result.json").write_text(json.dumps({"metrics": {"test": {"macro_f1": 0.5}}, "train_seconds": 240.0}))
    return where


def test_demo_predictor_finds_checkpoints_and_explains_every_model(synthetic_data, tmp_path):
    from wastecmp.data import build_splits
    from wastecmp.demo import DemoPredictor, find_checkpoint, prepare_examples

    cfg = tiny_config(synthetic_data, tmp_path)
    build_splits(cfg, verbose=False)
    out = tmp_path / "outputs"
    where = _fake_checkpoints(cfg, out)
    (out / "runs" / "scratch_f100_s42").mkdir()                     # a run without a checkpoint is skipped
    for m, sub in where.items():
        assert find_checkpoint(cfg, m) == out / sub / f"{m}_f100_s42" / "model.pt"

    d43 = out / "runs" / "full_f100_s43"                            # a second seed: training time is averaged
    d43.mkdir()
    (d43 / "result.json").write_text(json.dumps({"train_seconds": 360.0}))
    pred = DemoPredictor(cfg, verbose=False)
    assert pred.methods == ["scratch", "lp", "partial", "full", "lora"] and not pred.missing
    assert pred.info["full"]["test_macro_f1"] == 0.5
    assert pred.info["full"]["train_minutes"] == pytest.approx(5.0) and pred.info["full"]["train_runs"] == 2
    assert pred.info["lp"]["train_minutes"] == pytest.approx(4.0) and pred.info["lp"]["train_runs"] == 1
    from wastecmp.model import LoRAConv2d
    assert not any(isinstance(mod, LoRAConv2d) for mod in pred.models["lora"].modules())   # merged when loaded

    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (90, 120, 3), dtype=np.uint8))
    crop, x = pred.preprocess(img)
    assert crop.size == (64, 64) and tuple(x.shape) == (1, 3, 64, 64)
    r = pred.predict(img)
    for m, rm in r["methods"].items():
        assert abs(sum(rm["probs"].values()) - 1.0) < 1e-4
        assert rm["overlay"].shape == (64, 64, 3) and rm["overlay"].dtype == np.uint8
        assert rm["probs"][cfg.classes[rm["pred"]]] == pytest.approx(rm["conf"])
    r2 = pred.predict(img, target=4)                                # explain a fixed class
    assert set(r2["methods"]) == set(r["methods"])
    assert "mô hình dự đoán" in pred.summary_markdown(r, None)
    assert all(rm["ms"] > 0 for rm in r["methods"].values())
    md = pred.summary_markdown(r, None)
    assert "| Suy luận | Huấn luyện |" in md and "5,0 phút" in md and "4,0 phút" in md
    assert "Nhựa" in pred.summary_markdown(r2, 4)

    ex = prepare_examples(cfg, verbose=False)
    assert len(ex) == 12 and all(p.endswith(".jpg") for p in ex)     # 2 per class
    assert prepare_examples(cfg, verbose=False) == ex                # kept: not copied again


def test_temperature_scaling_recovers_a_known_temperature():
    from wastecmp.demo import apply_temperature, fit_temperature

    rng = np.random.default_rng(0)
    base = rng.normal(0, 2, (4000, 6))
    p = np.exp(base - base.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    y = np.array([rng.choice(6, p=row) for row in p])
    assert fit_temperature(3.0 * base, y) == pytest.approx(3.0, rel=0.08)   # over-confident logits -> T ≈ 3
    z = rng.normal(0, 3, 6)
    q = np.exp(z - z.max()); q /= q.sum()
    want = np.exp(z / 2.5 - (z / 2.5).max()); want /= want.sum()
    assert np.allclose(apply_temperature(q, 2.5), want)
    assert np.allclose(apply_temperature(q, 1.0), q)


def test_whole_image_mode_keeps_more_of_a_wide_photo(synthetic_data, tmp_path):
    from wastecmp.data import build_splits
    from wastecmp.demo import DemoPredictor

    cfg = tiny_config(synthetic_data, tmp_path)
    build_splits(cfg, verbose=False)
    out = tmp_path / "outputs"
    _fake_checkpoints(cfg, out)
    for m in ("partial", "full"):                                   # validation logits -> a temperature per model
        d = out / "runs" / f"{m}_f100_s42"
        rows = ["rel,label,pred," + ",".join(f"logit_{k}" for k in range(6))]
        rng = np.random.default_rng(1)
        for i in range(60):
            z = rng.normal(0, 1, 6)
            z[i % 6] += 2.0
            rows.append(f"x{i}.jpg,{i % 6},{int(z.argmax())}," + ",".join(f"{v:.4f}" for v in z))
        (d / "predictions_val.csv").write_text("\n".join(rows) + "\n")
    pred = DemoPredictor(cfg, verbose=False)
    assert pred.info["partial"]["temperature"] != 1.0 and pred.info["scratch"]["temperature"] == 1.0

    wide = np.zeros((80, 200, 3), dtype=np.uint8)
    wide[:, :20] = 255                                              # a white stripe at the left border
    img = Image.fromarray(wide)
    crop, _ = pred.preprocess(img)
    whole, x = pred.preprocess(img, full=True)
    assert crop.size == whole.size == (64, 64) and tuple(x.shape) == (1, 3, 64, 64)
    assert np.asarray(crop).max() == 0                              # the centre crop loses the stripe ...
    assert np.asarray(whole).max() == 0                             # ... and so does the 4:3 limit (2.5:1 photo)
    img43 = Image.fromarray(np.concatenate([np.full((60, 8, 3), 255, np.uint8), np.zeros((60, 72, 3), np.uint8)], 1))
    assert np.asarray(pred.preprocess(img43)[0]).max() == 0 and np.asarray(pred.preprocess(img43, full=True)[0]).max() > 0

    r_cal = pred.predict(img43, calibrate=True)
    r_raw = pred.predict(img43, calibrate=False)
    for m in pred.methods:                                          # calibration keeps the predicted class
        assert r_cal["methods"][m]["pred"] == r_raw["methods"][m]["pred"]
    assert "hiệu chỉnh" in pred.summary_markdown(r_cal, None) and "Độ tin cậy gốc" in pred.summary_markdown(r_raw, None)



def test_demo_reports_missing_methods(synthetic_data, tmp_path):
    from wastecmp.data import build_splits
    from wastecmp.demo import DemoPredictor

    cfg = tiny_config(synthetic_data, tmp_path, extra=["demo.run_dirs=[runs]"])
    build_splits(cfg, verbose=False)
    _fake_checkpoints(cfg, tmp_path / "outputs")
    pred = DemoPredictor(cfg, verbose=False)
    assert pred.methods == ["lp", "partial", "full", "lora"] and pred.missing == ["scratch"]
    r = pred.predict(Image.new("RGB", (80, 80), (200, 200, 200)))
    assert "Chưa có checkpoint của" in pred.summary_markdown(r, None)


def test_demo_interface_builds(synthetic_data, tmp_path):
    pytest.importorskip("gradio")
    from wastecmp.data import build_splits
    from wastecmp.demo import DemoPredictor, build_demo

    cfg = tiny_config(synthetic_data, tmp_path)
    build_splits(cfg, verbose=False)
    _fake_checkpoints(cfg, tmp_path / "outputs")
    demo = build_demo(cfg, DemoPredictor(cfg, verbose=False), examples=[])
    assert demo is not None
