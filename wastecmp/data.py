"""TrashNet: download (kagglehub), de-duplication, split, nested training fractions, loaders.

* Exact duplicates (same MD5) are removed, then a stratified 70/15/15 split (seed 42).
* Near-duplicates between test and train (perceptual hash) are counted and reported, not removed.
* Training fractions (10%, 25%, 50%, 100%) are nested, stratified subsets of the train split:
  the 10% images are inside the 25% images, and so on. Validation and test are always complete.
* Each seed draws its own nested subsets (``experiment.resample_subsets``), so the spread over
  seeds includes which images were drawn. Every method uses the same subset for a given
  (fraction, seed), so methods stay paired. The ranks of ``split.seed`` are stored in the split
  CSV (``train_rank``); the subsets of that seed are the same as before resampling was added.
"""

from __future__ import annotations

import math
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms as T

from .utils import fingerprint, md5_file, output_paths, read_json, write_json

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SETS = ("train", "val", "test")

# --------------------------------------------------------------------------------------
# Locating the dataset
# --------------------------------------------------------------------------------------


def _kaggle_download(handle: str, data_dir) -> Path:
    os.environ.setdefault("KAGGLEHUB_CACHE", str(Path(data_dir).resolve() / "kagglehub"))
    import kagglehub

    return Path(kagglehub.dataset_download(handle))


def list_images(folder: Path) -> List[Path]:
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("."))


def find_class_root(base: Path, names: Sequence[str]) -> Tuple[Path, Dict[str, str]]:
    """The folder under ``base`` whose sub-folders include every class name (case-insensitive).
    Several matches (nested copies in some Kaggle archives): most images, then shortest path."""
    candidates = []
    for root, dirs, _ in os.walk(Path(base)):
        lower = {d.lower(): d for d in dirs}
        if all(n.lower() in lower for n in names):
            mapping = {n: lower[n.lower()] for n in names}
            n_images = sum(len(list_images(Path(root) / d)) for d in mapping.values())
            candidates.append((-n_images, len(str(root)), Path(root), mapping))
    if not candidates:
        raise FileNotFoundError(f"No folder under {base} contains the class folders {list(names)}")
    candidates.sort(key=lambda c: (c[0], c[1]))
    return candidates[0][2], candidates[0][3]


def locate_trashnet(cfg) -> Tuple[Path, Dict[str, str]]:
    base = Path(cfg.paths.trashnet_dir) if cfg.paths.get("trashnet_dir") else _kaggle_download(
        cfg.datasets.trashnet_kaggle, cfg.paths.data_dir)
    return find_class_root(base, list(cfg.classes))


# --------------------------------------------------------------------------------------
# Perceptual hashing (near-duplicate check between test and train)
# --------------------------------------------------------------------------------------

_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def phash_uint64(path: Path) -> np.uint64:
    import imagehash

    with Image.open(path) as im:
        bits = imagehash.phash(im.convert("RGB")).hash.flatten()
    return np.frombuffer(np.packbits(bits).tobytes(), dtype=">u8")[0].astype(np.uint64)


def min_hamming(query: np.ndarray, ref: np.ndarray, chunk: int = 256) -> np.ndarray:
    best = np.empty(len(query), dtype=np.int64)
    ref = np.asarray(ref, dtype=np.uint64)
    for s in range(0, len(query), chunk):
        x = np.asarray(query[s:s + chunk], dtype=np.uint64)[:, None] ^ ref[None, :]
        d = _POP8[x.view(np.uint8)].reshape(x.shape[0], x.shape[1], 8).sum(-1)
        best[s:s + chunk] = d.min(1)
    return best


# --------------------------------------------------------------------------------------
# Split and training fractions
# --------------------------------------------------------------------------------------


def _split_files(cfg) -> Tuple[Path, Path]:
    d = output_paths(cfg)["splits"]
    return d / "trashnet.csv", d / "summary.json"


def build_splits(cfg, force: bool = False, verbose: bool = True) -> Dict:
    csv, summary_json = _split_files(cfg)
    if csv.exists() and summary_json.exists() and not force:
        if verbose:
            print(f"[data] split already exists in {csv.parent} (use --force to rebuild)")
        return read_json(summary_json)
    root, dirs = locate_trashnet(cfg)
    classes = list(cfg.classes)
    seed = int(cfg.split.seed)
    rows = []
    for label, cls in enumerate(classes):
        for f in list_images(root / dirs[cls]):
            rows.append({"rel": f.relative_to(root).as_posix(), "label": label, "class": cls})
    df = pd.DataFrame(rows).sort_values("rel").reset_index(drop=True)
    if verbose:
        print(f"[data] TrashNet: {len(df)} images; hashing ...")
    df["md5"] = [md5_file(root / r) for r in df["rel"]]
    dup = df.duplicated("md5", keep="first")
    dropped = df[dup]["rel"].tolist()
    df = df[~dup].reset_index(drop=True)
    test_frac = float(cfg.split.test_fraction)
    val_frac = float(cfg.split.val_fraction) / (1.0 - test_frac)
    idx = np.arange(len(df))
    trval, test = train_test_split(idx, test_size=test_frac, stratify=df["label"], random_state=seed)
    train, val = train_test_split(trval, test_size=val_frac, stratify=df["label"].iloc[trval], random_state=seed)
    split = np.empty(len(df), dtype=object)
    split[train], split[val], split[test] = "train", "val", "test"
    df["split"] = split

    # Nested stratified training fractions: rank of each train image inside its class.
    df["train_rank"] = -1
    is_train = (df["split"] == "train").to_numpy()
    df.loc[is_train, "train_rank"] = subset_ranks(df.loc[is_train, "label"].to_numpy(), seed, len(classes))

    hashes = np.array([phash_uint64(root / r) for r in df["rel"]], dtype=np.uint64)
    tr, te = (df["split"] == "train").to_numpy(), (df["split"] == "test").to_numpy()
    near = min_hamming(hashes[te], hashes[tr])
    thr = int(cfg.split.near_duplicate_hamming)
    df["test_near_dup_of_train"] = False
    df.loc[np.where(te)[0][near <= thr], "test_near_dup_of_train"] = True
    df.to_csv(csv, index=False)

    summary = {
        "trashnet_root": str(root), "classes": classes, "split_seed": seed, "total_images": int(len(df) + len(dropped)),
        "exact_duplicates_removed": dropped,
        "sizes": {s: int((df.split == s).sum()) for s in SETS},
        "counts": {s: df[df.split == s]["class"].value_counts().reindex(classes, fill_value=0).to_dict() for s in SETS},
        "fraction_sizes": {str(f): int(len(fraction_indices(df, f))) for f in cfg.experiment.fractions},
        "test_near_duplicates_of_train": int(df["test_near_dup_of_train"].sum()),
        "near_duplicate_hamming": thr,
    }
    write_json(summary_json, summary)
    if verbose:
        print(f"[data] train/val/test = {summary['sizes']}; exact duplicates removed: {len(dropped)}; "
              f"test images with a near-duplicate in train: {summary['test_near_duplicates_of_train']}")
        print(f"[data] training fractions: {summary['fraction_sizes']}")
    return summary


def subset_ranks(labels: Sequence[int], seed: int, n_classes: int) -> np.ndarray:
    """Random rank of every train image inside its class (labels in train-split order). The
    subset of fraction f keeps, per class, the ceil(f × n_c) lowest ranks, so the subsets of one
    seed are nested."""
    labels = np.asarray(labels)
    rank = np.full(len(labels), -1, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    for c in range(int(n_classes)):
        members = np.where(labels == c)[0]
        rank[members[rng.permutation(len(members))]] = np.arange(len(members))
    return rank


def fraction_indices(train_df: pd.DataFrame, fraction: float, ranks: Optional[Sequence[int]] = None) -> np.ndarray:
    """Positions (index labels of ``train_df``, train rows only) of a nested, stratified training
    subset: per class, the ceil(fraction × n_c) images with the lowest rank. ``ranks`` (one per
    row of ``train_df``) replaces the stored ``train_rank`` column."""
    df = train_df if ranks is None else train_df.assign(train_rank=np.asarray(ranks))
    tr = df[df["split"] == "train"] if "split" in df else df
    keep = []
    for _, g in tr.groupby("label"):
        n = max(1, math.ceil(float(fraction) * len(g) - 1e-9))
        keep += g.sort_values("train_rank", kind="stable").index[:n].tolist()
    return np.sort(np.asarray(keep))


def load_split(cfg, with_paths: bool = True) -> pd.DataFrame:
    csv, summary_json = _split_files(cfg)
    if not csv.exists():
        raise FileNotFoundError("Split not found - run scripts/prepare_data.py first")
    df = pd.read_csv(csv)
    if with_paths:
        root = Path(read_json(summary_json)["trashnet_root"])
        if not (root / df["rel"].iloc[0]).exists():
            root, _ = locate_trashnet(cfg)
        df["path"] = [str(root / r) for r in df["rel"]]
    return df


# --------------------------------------------------------------------------------------
# Images, transforms, datasets
# --------------------------------------------------------------------------------------


def resize_short_side(img: Image.Image, target: Optional[int]) -> Image.Image:
    if not target:
        return img
    w, h = img.size
    scale = target / min(w, h)
    if scale >= 1.0:
        return img
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)


def train_transform(cfg):
    im = cfg.image
    ops = [T.RandomResizedCrop(im.size, scale=tuple(im.rrc_scale)), T.RandomHorizontalFlip(im.hflip)]
    if im.rotation:
        ops.append(T.RandomRotation(im.rotation))
    if any(im.color_jitter):
        ops.append(T.ColorJitter(*im.color_jitter))
    return T.Compose(ops + [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def eval_crop(cfg):
    """Deterministic eval crop (no tensor conversion): also used to display images."""
    return T.Compose([T.Resize(cfg.image.eval_resize), T.CenterCrop(cfg.image.size)])


def to_input(x: torch.Tensor, device: torch.device) -> torch.Tensor:
    """uint8 eval batches are normalised on the device; float training batches pass through."""
    x = x.to(device, non_blocking=True)
    if x.dtype == torch.uint8:
        mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
        x = (x.float() / 255.0 - mean) / std
    return x


class ImageStore:
    """Images shrunk so the short side is ``pre_resize``; kept in RAM once loaded."""

    def __init__(self, paths: Sequence[str], pre_resize: Optional[int]):
        self.paths = [str(p) for p in paths]
        self.pre_resize = pre_resize
        self._cache: List[Optional[Image.Image]] = [None] * len(self.paths)

    def __len__(self) -> int:
        return len(self.paths)

    def get(self, i: int) -> Image.Image:
        if self._cache[i] is None:
            with Image.open(self.paths[i]) as im:
                self._cache[i] = resize_short_side(im.convert("RGB"), self.pre_resize)
        return self._cache[i]

    def clear(self) -> None:
        """Free the decoded images (they are read again from disk if needed)."""
        self._cache = [None] * len(self.paths)


class AugmentedDataset(Dataset):
    def __init__(self, store: ImageStore, labels: Sequence[int], indices: Sequence[int], transform):
        self.store, self.labels, self.indices, self.transform = store, np.asarray(labels), np.asarray(indices), transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, j: int):
        i = int(self.indices[j])
        return self.transform(self.store.get(i)), int(self.labels[i]), i


def _seed_worker(_: int) -> None:
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


class DataBundle:
    """Frames, image stores and pre-cropped uint8 eval tensors for train / val / test."""

    def __init__(self, cfg):
        self.cfg = cfg
        df = load_split(cfg, with_paths=True)
        self.frames = {s: df[df.split == s].reset_index(drop=True) for s in SETS}
        pre = cfg.image.pre_resize_short_side
        self.stores = {s: ImageStore(self.frames[s]["path"], pre) for s in SETS}
        self.train_tf = train_transform(cfg)
        self._crop = eval_crop(cfg)
        self._eval: Dict[str, torch.Tensor] = {}
        self._ranks: Dict[int, np.ndarray] = {}

    def labels(self, name: str) -> np.ndarray:
        return self.frames[name]["label"].to_numpy()

    def rel(self, name: str) -> List[str]:
        return self.frames[name]["rel"].tolist()

    def fraction(self, fraction: float, seed: Optional[int] = None) -> np.ndarray:
        """Positions in the train frame of the nested training subset drawn with ``seed``
        (None: the stored ranks of ``split.seed``)."""
        tr = self.frames["train"]
        if seed is None or int(seed) == int(self.cfg.split.seed):
            return fraction_indices(tr, fraction)
        if int(seed) not in self._ranks:
            self._ranks[int(seed)] = subset_ranks(tr["label"].to_numpy(), int(seed), len(self.cfg.classes))
        return fraction_indices(tr, fraction, self._ranks[int(seed)])

    def subset_fingerprint(self, indices: Sequence[int]) -> str:
        rel = self.frames["train"]["rel"].to_numpy()
        return fingerprint(rel[np.asarray(indices, dtype=np.int64)].tolist())

    def display_image(self, name: str, i: int) -> Image.Image:
        return self._crop(self.stores[name].get(int(i)))

    def eval_images(self, name: str) -> torch.Tensor:
        """Every image of a split after the deterministic eval crop: uint8, (N, 3, H, W)."""
        if name not in self._eval:
            store = self.stores[name]
            arrs = [np.asarray(self._crop(store.get(i)), dtype=np.uint8) for i in range(len(store))]
            self._eval[name] = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).contiguous()
        return self._eval[name]

    def eval_loader(self, name: str, indices: Optional[Sequence[int]] = None, batch_size: Optional[int] = None):
        x = self.eval_images(name)
        idx = torch.arange(len(x)) if indices is None else torch.as_tensor(np.asarray(indices), dtype=torch.long)
        return tensor_loader(x[idx], np.array(self.labels(name))[idx.numpy()], batch_size or int(self.cfg.eval.batch_size),
                             idx)

    def train_loader(self, indices: Sequence[int], batch_size: int = 32, seed: int = 0) -> DataLoader:
        store = self.stores["train"]
        indices = np.asarray(indices)
        for i in indices:
            store.get(int(i))           # load into RAM before workers fork
        ds = AugmentedDataset(store, self.labels("train"), indices, self.train_tf)
        bs = min(int(batch_size), len(ds))
        g = torch.Generator()
        g.manual_seed(int(seed))
        nw = int(self.cfg.runtime.num_workers)
        return DataLoader(ds, batch_size=bs, shuffle=True, drop_last=len(ds) > bs, num_workers=nw,
                          pin_memory=torch.cuda.is_available(), generator=g, worker_init_fn=_seed_worker,
                          persistent_workers=nw > 0)


def tensor_loader(x: torch.Tensor, y: Sequence[int], batch_size: int, index: Optional[torch.Tensor] = None) -> DataLoader:
    """Ordered loader over pre-cropped uint8 images (normalised on the device by ``to_input``)."""
    index = torch.arange(len(x)) if index is None else index
    ds = TensorDataset(x, torch.as_tensor(np.array(y, dtype=np.int64)), index)
    return DataLoader(ds, batch_size=int(batch_size), shuffle=False)


def class_weights(labels: Sequence[int], n_classes: int) -> torch.Tensor:
    counts = np.bincount(np.asarray(labels), minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    return torch.tensor(counts.sum() / (n_classes * counts), dtype=torch.float32)
