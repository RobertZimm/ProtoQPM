"""Datasets and the frozen-feature cache.

The backbone is frozen, so every image is pushed through it exactly once and
its tokens are cached on disk (fp16, memory-mapped). All training stages then
read the cached tokens; images are only loaded again for prediction.

Two dataset layouts are supported:

* ``cub``: the official ``CUB_200_2011`` folder (``images.txt``,
  ``train_test_split.txt``, ...), optionally cropped to the ground-truth boxes.
* ``imagefolder``: ``<root>/<train_dir>/<class>/<img>`` and
  ``<root>/<test_dir>/<class>/<img>``; classes are the sorted folder names.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from .backbone import IMAGENET_MEAN, IMAGENET_STD, extract_tokens, input_normalization, load_backbone, uses_minmax
from .config import Config

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class Split:
    paths: list[str]
    labels: list[int]
    class_names: list[str]
    boxes: list[tuple[float, float, float, float]] | None = None  # (x, y, w, h)


class MinMaxScale:
    """Rescale a whole image tensor to [0, 1] (one min and max over all channels)."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        lo, hi = x.min(), x.max()
        return ((x - lo) / (hi - lo).clamp(min=1e-12)).clamp(0, 1)


def image_transform(image_size: int = 224, mean=IMAGENET_MEAN, std=IMAGENET_STD,
                    minmax: bool = False) -> transforms.Compose:
    """Square resize + normalisation (ImageNet statistics by default), optionally
    followed by a per-image min-max rescaling to [0, 1]."""
    steps = [transforms.Resize((image_size, image_size)), transforms.ToTensor(), transforms.Normalize(mean, std)]
    if minmax:
        steps.append(MinMaxScale())
    return transforms.Compose(steps)


def config_transform(cfg: Config) -> transforms.Compose:
    return image_transform(cfg.data.img_size, *input_normalization(cfg), minmax=uses_minmax(cfg))


def config_backbone(cfg: Config, device: torch.device):
    return load_backbone(cfg.backbone, cfg.data.img_size, device)


def load_image(path: str, box: tuple[float, float, float, float] | None = None) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if box is not None:
        x, y, w, h = box
        img = img.crop((int(x), int(y), int(x + w), int(y + h)))
    return img


# ---------------------------------------------------------------------------
# Dataset layouts
# ---------------------------------------------------------------------------

def _cub_root(root: str) -> Path:
    path = Path(root).expanduser()
    for candidate in (path, path / "CUB_200_2011"):
        if (candidate / "images.txt").is_file():
            return candidate
    raise FileNotFoundError(
        f"data.root={root!r} is not a CUB_200_2011 folder (no images.txt found in it "
        "or in its CUB_200_2011/ subfolder).")


def _read_table(path: Path) -> dict[int, list[str]]:
    rows = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                key, *rest = line.split()
                rows[int(key)] = rest
    return rows


def _cub_split(cfg: Config, train: bool) -> Split:
    root = _cub_root(cfg.data.root)
    images = _read_table(root / "images.txt")
    labels = _read_table(root / "image_class_labels.txt")
    is_train = _read_table(root / "train_test_split.txt")
    boxes = _read_table(root / "bounding_boxes.txt") if cfg.data.crop_to_bbox else None
    classes = _read_table(root / "classes.txt")
    class_names = [classes[i][0] for i in sorted(classes)]
    ids = [i for i in sorted(images) if (is_train[i][0] == "1") == train]
    return Split(
        paths=[str(root / "images" / images[i][0]) for i in ids],
        labels=[int(labels[i][0]) - 1 for i in ids],
        class_names=class_names,
        boxes=[tuple(float(v) for v in boxes[i]) for i in ids] if boxes else None,
    )


def _imagefolder_split(cfg: Config, train: bool) -> Split:
    root = Path(cfg.data.root).expanduser()
    class_dir = root / cfg.data.train_dir
    split_dir = root / (cfg.data.train_dir if train else cfg.data.test_dir)
    if not class_dir.is_dir() or not split_dir.is_dir():
        raise FileNotFoundError(f"Expected {class_dir} and {split_dir} to exist (data.dataset='imagefolder').")
    class_names = sorted(d.name for d in class_dir.iterdir() if d.is_dir())
    paths, labels = [], []
    for label, name in enumerate(class_names):
        folder = split_dir / name
        if not folder.is_dir():
            continue
        for file in sorted(folder.rglob("*")):
            if file.suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(str(file))
                labels.append(label)
    if not paths:
        raise FileNotFoundError(f"No images found under {split_dir}")
    return Split(paths=paths, labels=labels, class_names=class_names)


def load_split(cfg: Config, train: bool) -> Split:
    if cfg.data.dataset == "cub":
        return _cub_split(cfg, train)
    if cfg.data.dataset == "imagefolder":
        return _imagefolder_split(cfg, train)
    raise ValueError(f"data.dataset must be 'cub' or 'imagefolder', got {cfg.data.dataset!r}")


class ImageDataset(Dataset):
    def __init__(self, split: Split, transform):
        self.split = split
        self.transform = transform

    def __len__(self) -> int:
        return len(self.split.paths)

    def __getitem__(self, idx: int):
        box = self.split.boxes[idx] if self.split.boxes else None
        return self.transform(load_image(self.split.paths[idx], box)), idx


# ---------------------------------------------------------------------------
# Token cache
# ---------------------------------------------------------------------------

def cache_dir(cfg: Config, train: bool) -> Path:
    """Feature folder for one split; keyed on everything that changes the tokens."""
    key = {
        "dataset": cfg.data.dataset,
        "root": str(Path(cfg.data.root).expanduser().resolve()),
        "crop_to_bbox": cfg.data.crop_to_bbox if cfg.data.dataset == "cub" else None,
        "split_dir": None if cfg.data.dataset == "cub" else (cfg.data.train_dir if train else cfg.data.test_dir),
        "img_size": cfg.data.img_size,
        "backbone": f"{cfg.backbone.arch}/{cfg.backbone.model_type}",
        "weights": cfg.backbone.weights,
        "input_norm": [list(v) for v in input_normalization(cfg)] + (["minmax"] if uses_minmax(cfg) else []),
    }
    digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]
    name = f"{cfg.data.dataset}_{Path(key['root']).name}_{cfg.backbone.arch}-{cfg.backbone.model_type}_{digest}"
    return Path(cfg.data.cache_dir).expanduser() / name / ("train" if train else "test")


def build_cache(cfg: Config, train: bool, device: torch.device, backbone=None) -> Path:
    """Extract and cache the backbone tokens of one split (no-op if cached).

    A file lock makes concurrent runs on the same cache (e.g. several seeds on a
    cluster) wait for the one that extracts instead of writing the same files.
    """
    import fcntl

    out = cache_dir(cfg, train)
    if (out / "meta.json").is_file():
        return out
    out.mkdir(parents=True, exist_ok=True)
    with open(out / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (out / "meta.json").is_file():  # another process finished while we waited
            return out
        return _extract(cfg, train, device, backbone, out)


def _extract(cfg: Config, train: bool, device: torch.device, backbone, out: Path) -> Path:
    split = load_split(cfg, train)
    if backbone is None:
        backbone = config_backbone(cfg, device)
    loader = DataLoader(ImageDataset(split, config_transform(cfg)),
                        batch_size=cfg.data.extract_batch_size, shuffle=False,
                        num_workers=cfg.data.num_workers)
    tmp = out / "tokens.tmp.npy"
    tokens = None
    for images, idx in tqdm(loader, desc=f"Extracting {'train' if train else 'test'} features"):
        batch = extract_tokens(backbone, images.to(device)).cpu().half().numpy()
        if tokens is None:
            tokens = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16,
                                               shape=(len(split.paths),) + batch.shape[1:])
        tokens[idx.numpy()] = batch
    tokens.flush()
    del tokens
    os.replace(tmp, out / "tokens.npy")
    np.save(out / "labels.npy", np.asarray(split.labels, dtype=np.int64))
    meta = {"paths": split.paths, "class_names": split.class_names, "boxes": split.boxes}
    (out / "meta.json").write_text(json.dumps(meta))
    log.info("Cached %d token tensors in %s", len(split.paths), out)
    return out


class TokenDataset(Dataset):
    """Cached backbone tokens: yields ``(tokens float32 (N+1, D), label, index)``."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        meta = json.loads((self.folder / "meta.json").read_text())
        self.paths: list[str] = meta["paths"]
        self.class_names: list[str] = meta["class_names"]
        self.boxes = meta["boxes"]
        self.labels = np.load(self.folder / "labels.npy")
        self._tokens = None

    @property
    def tokens(self) -> np.ndarray:
        if self._tokens is None:  # opened lazily so every DataLoader worker maps its own copy
            self._tokens = np.load(self.folder / "tokens.npy", mmap_mode="r")
        return self._tokens

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return torch.from_numpy(np.asarray(self.tokens[idx], dtype=np.float32)), int(self.labels[idx]), idx


def token_datasets(cfg: Config, device: torch.device) -> tuple[TokenDataset, TokenDataset]:
    """Train/test token datasets, extracting features first if needed."""
    backbone = None
    if not all((cache_dir(cfg, t) / "meta.json").is_file() for t in (True, False)):
        backbone = config_backbone(cfg, device)
    train = TokenDataset(build_cache(cfg, True, device, backbone))
    test = TokenDataset(build_cache(cfg, False, device, backbone))
    return train, test


def loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=False)
