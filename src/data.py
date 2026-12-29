"""Data loading using the official MedMNIST API (pathmnist)."""
from __future__ import annotations

import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .common import DATA_ROOT, DATASET_FLAG, GRAPH_SEED, OUT_DIR, TAB_DIR, save_json

SIZE = 28


def load_medmnist(flag: str = DATASET_FLAG, size: int = SIZE, download: bool = True):
    """Instantiate official train/val/test splits; returns info and raw arrays.

    download defaults to True so that a fresh checkout without data/ works on
    the first data-preparation run; medmnist itself skips already-cached files.
    """
    import medmnist
    from medmnist import INFO

    os.makedirs(DATA_ROOT, exist_ok=True)
    info = INFO[flag]
    data_class = getattr(medmnist, info["python_class"])
    splits = {}
    for split in ("train", "val", "test"):
        ds = data_class(split=split, download=download, root=DATA_ROOT, size=size)
        imgs = np.asarray(ds.imgs)  # (N, H, W, C) uint8
        labels = np.asarray(ds.labels).reshape(-1).astype(np.int64)
        splits[split] = {"imgs": imgs, "labels": labels}
    return info, splits


def compute_train_stats(imgs: np.ndarray):
    """Per-channel mean/std from the training split only."""
    # float64 accumulation: float32 reductions over ~70M values with the
    # installed NumPy version accumulate visible error.
    x = imgs.astype(np.float64) / 255.0
    mean = x.reshape(-1, x.shape[-1]).mean(axis=0)
    std = x.reshape(-1, x.shape[-1]).std(axis=0)
    return mean.tolist(), std.tolist()


def get_norm_stats() -> dict:
    """Compute once and cache train-only normalization statistics."""
    path = os.path.join(TAB_DIR, "normalization.json")
    if os.path.exists(path):
        import json

        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    _, splits = load_medmnist()
    mean, std = compute_train_stats(splits["train"]["imgs"])
    stats = {
        "dataset": DATASET_FLAG,
        "size": SIZE,
        "channels": int(splits["train"]["imgs"].shape[-1]),
        "mean": mean,
        "std": std,
        "source": "training split only (89,996 images)",
        "seed": GRAPH_SEED,
    }
    save_json(stats, path)
    return stats


class ArrayDataset(Dataset):
    """In-memory uint8 dataset with deterministic preprocessing."""

    def __init__(self, imgs, labels, mean, std):
        self.imgs = imgs
        self.labels = labels.astype(np.int64)
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, -1)
        self.std = np.asarray(std, dtype=np.float32).reshape(1, 1, -1)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int):
        img = self.imgs[idx].astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        return x, int(self.labels[idx])


def make_dataset(split: str, mean=None, std=None, stats=None):
    """Return ArrayDataset for an official split.

    Normalization statistics are always computed from the training split.
    No resampling/augmentation happens here; augmentation is applied batch-wise
    in the training loop to training data only.
    """
    if stats is None:
        stats = get_norm_stats()
    if mean is None:
        mean = stats["mean"]
    if std is None:
        std = stats["std"]
    _, splits = load_medmnist()
    d = splits[split]
    return ArrayDataset(d["imgs"], d["labels"], mean, std)


def get_label_subset_indices(fraction: float, seed: int = GRAPH_SEED) -> np.ndarray:
    """Fixed stratified-ish random subset of the training split (saved indices)."""
    path = os.path.join(TAB_DIR, f"t5_label_indices_frac{int(round(fraction*100))}.npy")
    if os.path.exists(path):
        return np.load(path)
    _, splits = load_medmnist()
    n = splits["train"]["labels"].shape[0]
    rng = np.random.default_rng(seed)
    k = int(round(n * fraction))
    idx = np.sort(rng.choice(n, size=k, replace=False))
    np.save(path, idx)
    return idx


def make_loader(dataset, batch_size: int, shuffle: bool, seed: int = 0, num_workers: int = 0):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=num_workers,
        drop_last=False,
        persistent_workers=False,
    )


def augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Training-only augmentation: per-sample horizontal flip + rotation +-10 deg.

    Applied to normalized batches on the device. Histopathology patches are
    roughly orientation-invariant, so mild flips/rotations preserve label
    semantics; validation/test batches are never augmented.
    """
    import math

    import torch.nn.functional as F

    b = x.shape[0]
    flip = torch.rand(b, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    angles = (torch.rand(b, device=x.device) * 20.0 - 10.0) * math.pi / 180.0
    cos, sin = torch.cos(angles), torch.sin(angles)
    theta = torch.zeros(b, 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = cos
    theta[:, 0, 1] = -sin
    theta[:, 1, 0] = sin
    theta[:, 1, 1] = cos
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(
        x, grid, mode="bilinear", padding_mode="border", align_corners=False
    )
