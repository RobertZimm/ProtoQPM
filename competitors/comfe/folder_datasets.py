"""Class-folder datasets in the form ComFe's data module asks for.

ComFe's ``TorchvisionDataModule`` creates its datasets as
``Dataset(root=..., split=..., download=True, transform=...)`` and reads
``.classes`` and ``.targets``. These two classes answer that call for the
folder layouts of ``competitors/_common/data.py``. Neither dataset has a
validation split of its own; as in the paper's runs, the data module is told
to validate on the test split (``split_style: traintest``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from torchvision.datasets import ImageFolder


class SplitFolders(ImageFolder):
    """Image folders selected by split name; subclasses name the folder of each split."""

    SPLIT_DIRS: dict[str, str] = {}
    NUM_CLASSES = 0

    def __init__(self, root: str, split: str = "train", download: bool = False,
                 transform: Optional[Callable] = None, target_transform: Optional[Callable] = None) -> None:
        if split not in self.SPLIT_DIRS:
            raise ValueError(f"Unknown split {split!r}; expected one of {sorted(self.SPLIT_DIRS)}")
        folder = Path(root).expanduser() / self.SPLIT_DIRS[split]
        if not folder.is_dir():
            raise FileNotFoundError(f"{folder} does not exist (expected <class>/<image> folders below it).")
        super().__init__(root=str(folder), transform=transform, target_transform=target_transform)
        if len(self.classes) != self.NUM_CLASSES:
            raise ValueError(f"{folder} has {len(self.classes)} class folders, expected {self.NUM_CLASSES}.")


class CubCropped(SplitFolders):
    """Cropped CUB-200-2011; training uses ProtoPNet's offline-augmented crops."""

    SPLIT_DIRS = {"train": "train_cropped_augmented", "val": "test_cropped", "test": "test_cropped"}
    NUM_CLASSES = 200


class StanfordCarsFolders(SplitFolders):
    """Stanford Cars as written by ``scripts/prepare_stanford_cars.py``."""

    SPLIT_DIRS = {"train": "train", "val": "test", "test": "test"}
    NUM_CLASSES = 196
