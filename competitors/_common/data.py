"""Image data of the baseline runs.

All baselines read images from class folders (``<dir>/<class>/<image>``):

* CUB-200-2011 cropped to the bounding boxes, as written by
  ``python -m competitors.prepare_cub``: ``train_cropped/``, ``test_cropped/``
  and, for the methods trained on ProtoPNet's offline augmentation,
  ``train_cropped_augmented/``;
* Stanford Cars as written by ``scripts/prepare_stanford_cars.py``:
  ``train/`` and ``test/``.

Classes are the sorted folder names, which is the class order of the released
checkpoints.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from protoqpm.backbone import DATASET_STATS, IMAGENET_MEAN, IMAGENET_STD

# name in the configs -> number of classes and key of its image statistics
DATASETS = {
    "CUB2011": {"num_classes": 200, "stats": "cub2011"},
    "StanfordCars": {"num_classes": 196, "stats": "stanford_cars"},
}

NORMALIZATIONS = ("imagenet", "dataset")
TRAIN_AUGS = ("none", "feature_aug", "random_resized_crop")
TEST_RESIZES = ("square", "center_crop")


def dataset_info(dataset: str) -> dict:
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}. Available: {sorted(DATASETS)}")
    return DATASETS[dataset]


def norm_stats(dataset: str, normalization: str = "imagenet") -> tuple[tuple[float, ...], tuple[float, ...]]:
    """``(mean, std)``: ImageNet statistics, or the dataset's own (``dataset``)."""
    if normalization == "imagenet":
        return IMAGENET_MEAN, IMAGENET_STD
    if normalization == "dataset":
        return DATASET_STATS[dataset_info(dataset)["stats"]]
    raise ValueError(f"data.normalization must be one of {NORMALIZATIONS}, got {normalization!r}")


def feature_aug_chain() -> transforms.Compose:
    """Image-preserving augmentation (flip, small affine, perspective, colour jitter).

    Used for ProtoPool on CUB, whose bounding-box crops are too tight for a
    random resized crop.
    """
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=15, shear=10),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    ])


def train_transform(img_size: int, mean, std, augmentation: str = "none") -> transforms.Compose:
    """Training transform for ``data.train_aug``.

    * ``none``: square resize only (for the offline-augmented CUB folder)
    * ``feature_aug``: :func:`feature_aug_chain`, then a square resize
    * ``random_resized_crop``: random crop of 50-100 % of the image and a flip
    """
    tail = [transforms.ToTensor(), transforms.Normalize(mean, std)]
    if augmentation == "none":
        head = [transforms.Resize((img_size, img_size))]
    elif augmentation == "feature_aug":
        head = [feature_aug_chain(), transforms.Resize((img_size, img_size))]
    elif augmentation == "random_resized_crop":
        head = [transforms.RandomResizedCrop(img_size, scale=(0.5, 1.0)), transforms.RandomHorizontalFlip()]
    else:
        raise ValueError(f"data.train_aug must be one of {TRAIN_AUGS}, got {augmentation!r}")
    return transforms.Compose(head + tail)


def eval_transform(img_size: int, mean=IMAGENET_MEAN, std=IMAGENET_STD, resize: str = "square",
                   normalize: bool = True) -> transforms.Compose:
    """Deterministic transform: a square resize, or (``center_crop``) a resize of
    the shorter side followed by a centre crop."""
    if resize == "square":
        steps = [transforms.Resize((img_size, img_size))]
    elif resize == "center_crop":
        steps = [transforms.Resize(img_size), transforms.CenterCrop(img_size)]
    else:
        raise ValueError(f"data.test_resize must be one of {TEST_RESIZES}, got {resize!r}")
    steps.append(transforms.ToTensor())
    if normalize:
        steps.append(transforms.Normalize(mean, std))
    return transforms.Compose(steps)


def check_classes(dataset, path: str, num_classes: int | None) -> None:
    """The class index is the position of the folder name, so a folder with other classes is an error."""
    if num_classes is not None and len(dataset.classes) != num_classes:
        raise ValueError(f"{path} has {len(dataset.classes)} class folders, expected {num_classes}.")


def image_folder(path: str, transform, num_classes: int | None = None) -> datasets.ImageFolder:
    if not path or not Path(path).expanduser().is_dir():
        raise FileNotFoundError(f"Image folder {path!r} does not exist; set it in the `data:` section "
                                "of the config (see docs/competitors.md for the layout).")
    dataset = datasets.ImageFolder(str(Path(path).expanduser()), transform)
    check_classes(dataset, path, num_classes)
    return dataset


def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int = 0, drop_last: bool = False) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=False, drop_last=drop_last, persistent_workers=False)


def build_loaders(data_cfg: dict, dataset: str, *, train_batch_size: int, test_batch_size: int,
                  push_batch_size: int, normalize_push: bool, drop_last_train: bool = False):
    """Train, test and prototype-push loaders of ProtoPNet and ProtoPool.

    The push loader reads the un-augmented training images. ProtoPNet
    normalises them itself during the push (``normalize_push=False``), ProtoPool
    expects them normalised.
    """
    img_size = int(data_cfg.get("img_size", 224))
    mean, std = norm_stats(dataset, data_cfg.get("normalization", "imagenet"))
    workers = int(data_cfg.get("num_workers", 0))
    n_classes = dataset_info(dataset)["num_classes"]
    train = image_folder(data_cfg.get("train_dir", ""),
                         train_transform(img_size, mean, std, data_cfg.get("train_aug", "none")), n_classes)
    test = image_folder(data_cfg.get("test_dir", ""), eval_transform(img_size, mean, std), n_classes)
    push = image_folder(data_cfg.get("train_push_dir") or data_cfg.get("train_dir", ""),
                        eval_transform(img_size, mean, std, normalize=normalize_push), n_classes)
    return (make_loader(train, train_batch_size, True, workers, drop_last_train),
            make_loader(test, test_batch_size, False, workers),
            make_loader(push, push_batch_size, False, workers))


@torch.no_grad()
def top1_accuracy(model, loader: DataLoader, device: torch.device, progress: bool = False) -> float:
    """Top-1 accuracy of an adapter (anything whose ``model(x)[0]`` are the logits)."""
    model.eval()
    correct = total = 0
    if progress:
        from tqdm import tqdm
        loader = tqdm(loader, desc="Evaluating")
    for batch in loader:
        images, labels = batch[0].to(device), batch[1].to(device)
        correct += int((model(images)[0].argmax(dim=1) == labels).sum())
        total += int(labels.numel())
    return correct / max(total, 1)
