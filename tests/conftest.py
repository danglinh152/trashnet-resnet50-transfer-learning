import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRASHNET = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
COLORS = [(160, 110, 60), (60, 160, 90), (150, 150, 160), (230, 230, 200), (40, 90, 200), (20, 20, 20)]


def _image(rng, color, size=(96, 72), background=(250, 250, 250)):
    w, h = size
    arr = np.empty((h, w, 3), dtype=np.float32)
    arr[:] = background
    x0, y0 = rng.integers(5, w // 3), rng.integers(5, h // 3)
    x1, y1 = x0 + rng.integers(w // 3, w // 2), y0 + rng.integers(h // 3, h // 2)
    arr[y0:y1, x0:x1] = color
    arr += rng.normal(0, 25, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def make_trashnet(base: Path, n_per_class: int = 20) -> Path:
    rng = np.random.default_rng(0)
    root = base / "trashnet" / "Garbage classification" / "Garbage classification"
    for cls, col in zip(TRASHNET, COLORS):
        d = root / cls
        d.mkdir(parents=True)
        for i in range(n_per_class):
            _image(rng, col).save(d / f"{cls}{i}.jpg", quality=95)
    shutil.copy(root / "glass" / "glass0.jpg", root / "glass" / "glass_copy.jpg")      # exact duplicate
    return base / "trashnet"


@pytest.fixture(scope="session")
def synthetic_data(tmp_path_factory):
    return make_trashnet(tmp_path_factory.mktemp("data"))


def tiny_config(trashnet_dir, out_dir, config=None, extra=()):
    from wastecmp.config import load_config

    return load_config(config, [
        f"paths.trashnet_dir={trashnet_dir}", f"paths.data_dir={out_dir}/data", f"paths.output_dir={out_dir}/outputs",
        "model.weights=none", "image.pre_resize_short_side=72", "image.size=64", "image.eval_resize=72",
        "experiment.fractions=[0.5, 1.0]", "experiment.seeds=[42, 43]",
        "experiment.save_checkpoints.fractions=[1.0]", "experiment.save_checkpoints.seeds=[42]",
        "linear_probe.C_grid=[0.1, 1.0]", "train.batch_size=8",
        "train.pretrained_budget.max_epochs=2", "train.pretrained_budget.patience=2",
        "train.pretrained_budget.min_steps=0", "train.pretrained_budget.min_patience_steps=0",
        "train.scratch_budget.max_epochs=3", "train.scratch_budget.patience=2",
        "train.scratch_budget.min_steps=0", "train.scratch_budget.min_patience_steps=0",
        "eval.batch_size=16", "amp=false", "stats.n_boot=50", "analysis.small_fraction=0.5",
        "gradcam.fraction=1.0", "gradcam.seed=42", "gradcam.n_per_group=2",
        f"runtime.num_workers={os.environ.get('TEST_NUM_WORKERS', 0)}", "runtime.device=cpu",
        *extra,
    ])

