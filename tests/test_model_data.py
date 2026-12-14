import numpy as np
import pandas as pd
import torch

from wastecmp.data import fraction_indices
from wastecmp.model import (LoRAConv2d, METHODS, build_model, configure, count_trainable, frozen_checks, param_groups,
                            set_train_mode)
from wastecmp.train import _budget, planned_runs

_BN = torch.nn.modules.batchnorm._BatchNorm


def test_trainable_counts():
    counts = {}
    for m in METHODS:
        model = build_model(m, 6, weights="none")
        configure(model, m)
        counts[m] = count_trainable(model)
    head = 2048 * 6 + 6
    assert counts["lp"] == head
    assert counts["scratch"] == counts["full"] == 23_520_326
    layer4 = sum(p.numel() for n, p in build_model("full", 6, "none").named_parameters() if n.startswith("layer4."))
    assert counts["partial"] == layer4 + head
    assert head < counts["lora"] < 0.05 * counts["full"]


def test_lora_starts_equal_to_the_pretrained_layer_and_only_adapters_train():
    a, b = build_model("full", 6, "none"), build_model("lora", 6, "none")
    b.fc.load_state_dict(a.fc.state_dict())
    a.eval(), b.eval()
    x = torch.randn(2, 3, 64, 64)
    assert torch.allclose(a(x), b(x), atol=1e-5)
    n_lora = sum(isinstance(m, LoRAConv2d) for m in b.modules())
    assert n_lora == 52                                   # every conv in layer1-4, downsample included
    configure(b, "lora")
    names = [n for n, p in b.named_parameters() if p.requires_grad]
    assert all(n.startswith("fc.") or ".lora_" in n for n in names)


def test_bn_modes_follow_the_method():
    for m, expect in [("lp", lambda n: False), ("lora", lambda n: False), ("full", lambda n: True),
                      ("scratch", lambda n: True), ("partial", lambda n: n.startswith("layer4."))]:
        model = build_model(m, 6, "none")
        set_train_mode(model, m)
        for name, mod in model.named_modules():
            if isinstance(mod, _BN):
                assert mod.training == expect(name), (m, name)


def test_learning_rate_by_kind_of_parameter():
    full = build_model("full", 6, "none")
    configure(full, "full")
    g = {x["name"]: x for x in param_groups(full, "full", 2e-5, 1e-3, 0.01)}
    assert g["pretrained"]["lr"] == 2e-5 and g["new"]["lr"] == 1e-3
    assert sum(p.numel() for p in g["new"]["params"]) == 2048 * 6 + 6     # only the head is new
    scratch = build_model("scratch", 6, "none")
    configure(scratch, "scratch")
    assert [x["name"] for x in param_groups(scratch, "scratch", 2e-5, 1e-3, 0.01)] == ["new"]
    lora = build_model("lora", 6, "none")
    configure(lora, "lora")
    assert [x["name"] for x in param_groups(lora, "lora", 2e-5, 1e-3, 0.01)] == ["new"]


def test_frozen_checks_catch_changes():
    model = build_model("partial", 6, "none")
    ref = {k: v.clone() for k, v in model.state_dict().items()}
    assert all(v for k, v in frozen_checks(model, ref, "partial").items() if k.endswith("unchanged"))
    with torch.no_grad():
        model.layer4[0].conv1.weight.add_(1.0)            # allowed for partial
    assert frozen_checks(model, ref, "partial")["frozen_params_unchanged"]
    with torch.no_grad():
        model.layer1[0].conv1.weight.add_(1.0)            # not allowed
    assert not frozen_checks(model, ref, "partial")["frozen_params_unchanged"]
    assert frozen_checks(model, ref, "full") == {}


def test_fractions_are_nested_and_stratified():
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(6), [40, 50, 41, 60, 48, 14])
    ranks = np.concatenate([rng.permutation(n) for n in [40, 50, 41, 60, 48, 14]])
    df = pd.DataFrame({"label": labels, "train_rank": ranks, "split": "train"})
    sets = [set(fraction_indices(df, f)) for f in (0.1, 0.25, 0.5, 1.0)]
    assert all(a <= b for a, b in zip(sets, sets[1:])) and len(sets[-1]) == len(df)
    small = df.loc[sorted(sets[0]), "label"].value_counts().sort_index().tolist()
    assert small == [4, 5, 5, 6, 5, 2]                    # ceil(10% of each class)


def test_plan_and_budget():
    from wastecmp.config import load_config
    cfg = load_config()
    runs = planned_runs(cfg)
    lp = [r for r in runs if r[0] == "lp"]
    assert len(runs) == 4 * 4 * 3 + len(lp) and len(lp) == 3 * 3 + 1   # LP once per distinct subset
    assert sum(1 for r in lp if r[1] == 1.0) == 1
    assert runs[0][1] == 1.0 and runs[0][2] == 42          # complete first seed first, largest fraction first
    fixed = load_config(None, ["experiment.resample_subsets=false"])
    assert sum(1 for r in planned_runs(fixed) if r[0] == "lp") == 4
    assert _budget(cfg, "full", 55) == {"max_epochs": 50, "patience": 10, "steps_per_epoch": 55}
    b = _budget(cfg, "full", steps_per_epoch=5)
    assert b["max_epochs"] * 5 >= 1000 and b["patience"] * 5 >= 250
    assert _budget(cfg, "scratch", 55) == {"max_epochs": 200, "patience": 30, "steps_per_epoch": 55}
    assert _budget(cfg, "scratch", 5)["max_epochs"] * 5 >= 4000


def test_runs_with_an_old_budget_are_trained_again():
    from wastecmp.config import load_config
    from wastecmp.train import budget_matches
    cfg = load_config()
    new = {"method": "scratch", "steps_per_epoch": 55, "max_epochs": 200, "patience": 30}
    old = {"method": "scratch", "steps_per_epoch": 55, "max_epochs": 80, "patience": 15}
    assert budget_matches(cfg, new) and not budget_matches(cfg, old)
    assert not budget_matches(cfg, {"method": "full", "steps_per_epoch": 55, "max_epochs": 30, "patience": 7})
    assert budget_matches(cfg, {"method": "full", "steps_per_epoch": 55, "max_epochs": 50, "patience": 10})
    assert budget_matches(cfg, {"method": "lp"})


def test_runs_with_other_learning_rates_are_trained_again():
    from wastecmp.config import load_config
    from wastecmp.train import lr_matches
    cfg = load_config()
    assert lr_matches(cfg, {"method": "full", "lrs": {"lr_pretrained": 1e-4, "lr_new": 1e-3}})
    assert not lr_matches(cfg, {"method": "full", "lrs": {"lr_pretrained": 2e-5, "lr_new": 1e-3}})   # pilot value
    assert lr_matches(cfg, {"method": "lora", "lrs": {"lr_pretrained": 2e-5, "lr_new": 1e-3}})       # LoRA: lr_new only
    assert not lr_matches(cfg, {"method": "scratch"}) and lr_matches(cfg, {"method": "lp"})


def _reference_ranks(labels, seed, k):
    """The rank algorithm of the pilot version (build_splits on the whole frame)."""
    rng = np.random.default_rng(seed)
    rank = np.full(len(labels), -1)
    for c in range(k):
        members = np.where(labels == c)[0]
        rank[members[rng.permutation(len(members))]] = np.arange(len(members))
    return rank


def test_subsets_per_seed_are_nested_paired_and_reproduce_the_pilot():
    from wastecmp.data import subset_ranks
    rng = np.random.default_rng(1)
    labels = rng.permutation(np.repeat(np.arange(6), [40, 50, 41, 60, 48, 14]))
    df = pd.DataFrame({"label": labels, "split": "train"})
    assert (subset_ranks(labels, 42, 6) == _reference_ranks(labels, 42, 6)).all()
    by_seed = {}
    for seed in (42, 43, 44):
        r = subset_ranks(labels, seed, 6)
        sets = [set(fraction_indices(df, f, r)) for f in (0.1, 0.25, 0.5, 1.0)]
        assert all(a <= b for a, b in zip(sets, sets[1:])) and len(sets[-1]) == len(df)
        counts = df.loc[sorted(sets[0]), "label"].value_counts().sort_index().tolist()
        assert counts == [4, 5, 5, 6, 5, 2]                # same per-class sizes for every seed
        by_seed[seed] = sets[0]
    assert by_seed[42] != by_seed[43] != by_seed[44]


def test_selection_rule():
    from wastecmp.analysis import recommend
    mean = {"scratch": 0.60, "lp": 0.776, "partial": 0.793, "full": 0.772, "lora": 0.804}
    minutes = {"scratch": 10.0, "lp": 0.2, "partial": 2.0, "full": 2.6, "lora": 1.6}
    params = {"scratch": 23_520_326, "lp": 12_294, "partial": 14_977_030, "full": 23_520_326, "lora": 646_150}
    best, cands, rec = recommend(mean, minutes, params, 0.03)
    assert best == "lora" and cands == ["lora", "partial", "lp"] and rec == "lp"
    assert recommend(mean, minutes, params, 0.02)[2] == "lora"
    assert recommend(mean, minutes, params, 0.05)[2] == "lp"
    # default (as in the report): no tie rule, the fastest candidate wins
    best, _, rec = recommend({"a": 0.9, "b": 0.9}, {"a": 1.0, "b": 1.05}, {"a": 100, "b": 10}, 0.03)
    assert rec == "a"
    # optional tie rule (within 10%): fewer trained parameters wins
    best, _, rec = recommend({"a": 0.9, "b": 0.9}, {"a": 1.0, "b": 1.05}, {"a": 100, "b": 10}, 0.03, time_tie=0.10)
    assert rec == "b"


def test_merge_lora_is_exact_and_gives_a_plain_resnet():
    from wastecmp.model import merge_lora

    torch.manual_seed(0)
    model = build_model("lora", 6, weights="none").eval()
    for mod in model.modules():                                     # non-zero B: the update really changes W
        if isinstance(mod, LoRAConv2d):
            torch.nn.init.normal_(mod.lora_B.weight, 0.0, 0.02)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        before = model(x)
    assert merge_lora(model) == 52
    assert not any(isinstance(mod, LoRAConv2d) for mod in model.modules())
    with torch.no_grad():
        after = model(x)
    assert torch.allclose(before, after, atol=1e-4)
    plain = build_model("full", 6, weights="none")
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in plain.parameters())
