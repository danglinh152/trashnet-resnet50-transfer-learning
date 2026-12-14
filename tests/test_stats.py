import numpy as np
import pytest
from sklearn.metrics import f1_score

from wastecmp.metrics import macro_f1, summarize
from wastecmp.stats import INCONCLUSIVE, SIGNIFICANT, CellBootstrap, verdict


def test_macro_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, 500)
    p = np.where(rng.random(500) < 0.6, y, rng.integers(0, 6, 500))
    assert np.isclose(macro_f1(y, p, 6), f1_score(y, p, average="macro"))


def test_summarize_fields():
    logits = np.log(np.array([[0.9, 0.1, 0, 0, 0, 0], [0.1, 0.8, 0.1, 0, 0, 0], [0, 0, 0.2, 0, 0, 0.8],
                              [0, 0, 0, 0, 0, 1.0]]) + 1e-9)
    s = summarize([0, 1, 2, 5], logits, ["a", "b", "c", "d", "e", "trash"], trash_label=5)
    assert s["n"] == 4 and np.isclose(s["accuracy"], 0.75)
    assert np.isclose(s["frac_pred_trash"], 0.5)
    assert 0.0 <= s["ece"] <= 1.0 and s["mean_confidence_correct"] > 0.8


def _noisy(rng, y, acc, reps=3):
    return np.stack([np.where(rng.random(len(y)) < acc, y, rng.integers(0, 6, len(y))) for _ in range(reps)])


def test_point_estimate_is_mean_macro_f1_over_replicates():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 6, 400)
    p = _noisy(rng, y, 0.6)
    bs = CellBootstrap({"a": p}, {"a": "draw"}, y, 6, n_boot=20, seed=0)
    assert np.isclose(bs.point[0], np.mean([f1_score(y, r, average="macro") for r in p]))


def test_identical_cells_give_zero():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 6, 300)
    p = _noisy(rng, y, 0.7)
    bs = CellBootstrap({"a": p, "b": p.copy()}, {"a": "draw", "b": "draw"}, y, 6, n_boot=200, seed=0)
    r = bs.diff("b", "a")
    assert r["delta"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0 and r["p"] == 1.0


def test_detects_a_clear_difference_and_zero_shot_cells():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 6, 1000)
    cells = {"weak": _noisy(rng, y, 0.5), "strong": _noisy(rng, y, 0.9), "zs": _noisy(rng, y, 0.3, reps=1)}
    bs = CellBootstrap(cells, {"weak": "draw", "strong": "draw", "zs": "fixed"}, y, 6, n_boot=300, seed=0)
    r = bs.diff("strong", "weak")
    assert r["ci_low"] > 0.2 and r["p"] <= 1 / 300 + 1e-12
    assert bs.diff("weak", "zs")["ci_low"] > 0.1


def test_contrasts_are_linear_in_the_cells():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 6, 500)
    cells = {k: _noisy(rng, y, a) for k, a in zip("abcd", (0.5, 0.6, 0.7, 0.55))}
    bs = CellBootstrap(cells, {k: "draw" for k in cells}, y, 6, n_boot=100, seed=0)
    two = bs.contrast({"a": 1, "b": -1, "c": 1, "d": -1})
    assert np.isclose(two["delta"], bs.diff("a", "b")["delta"] + bs.diff("c", "d")["delta"])
    w = np.zeros(4)
    w[[0, 2]], w[[1, 3]] = 1, -1
    assert np.allclose(np.percentile(bs.dist @ w, [2.5, 97.5]), [two["ci_low"], two["ci_high"]])


def test_cells_in_one_group_need_the_same_replicates():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 6, 100)
    with pytest.raises(ValueError):
        CellBootstrap({"a": _noisy(rng, y, .5, 3), "b": _noisy(rng, y, .5, 2)}, {"a": "g", "b": "g"}, y, 6, 10)
    bs = CellBootstrap({"a": _noisy(rng, y, .5, 3), "b": _noisy(rng, y, .5, 2)}, {"a": "g1", "b": "g2"}, y, 6, 10)
    assert bs.replicates == {"a": 3, "b": 2}


def test_verdict_two_way():
    assert verdict(0.01, 0.05) == SIGNIFICANT
    assert verdict(-0.05, -0.01) == SIGNIFICANT
    assert verdict(-0.015, 0.012) == INCONCLUSIVE
