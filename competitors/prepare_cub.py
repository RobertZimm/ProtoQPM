"""Write the cropped CUB-200-2011 image folders the baselines train and test on.

    python -m competitors.prepare_cub /data/CUB_200_2011 /data/cub200_cropped [--augment]

Crops every image to its bounding box and writes

    <out>/train_cropped/<class>/<image>.jpg     5994 training images
    <out>/test_cropped/<class>/<image>.jpg      5794 test images

which is the data preparation of ProtoPNet that all four methods follow.
With ``--augment`` it also creates ``<out>/train_cropped_augmented/`` (30
augmented copies of every training crop: rotation, skew, shear, each with a
random flip) by running the ``img_aug.py`` script of the fetched ProtoPNet
code; this needs ``pip install Augmentor``. ProtoPNet, ProtoNonParam and ComFe
train on the augmented folder, ProtoPool on ``train_cropped`` with online
augmentation.
"""
from __future__ import annotations

import argparse
import os
import runpy
import tempfile
from pathlib import Path

from protoqpm.config import Config
from protoqpm.data import load_image, load_split

from ._common.upstream import use_upstream


def write_crops(cub_root: str, out: Path) -> None:
    cfg = Config()
    cfg.data.dataset, cfg.data.root, cfg.data.crop_to_bbox = "cub", cub_root, True
    for train, name in ((True, "train_cropped"), (False, "test_cropped")):
        split = load_split(cfg, train)
        for path, label, box in zip(split.paths, split.labels, split.boxes):
            target = out / name / split.class_names[label] / Path(path).name
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            load_image(path, box).save(target, quality=95)
        print(f"{name}: {len(split.paths)} images -> {out / name}")


def augment(out: Path) -> None:
    """Run ProtoPNet's offline augmentation on ``<out>/train_cropped``.

    The script reads and writes ``./datasets/cub200_cropped/`` relative to the
    working directory, so it is run from a temporary folder in which that path
    links to ``out``.
    """
    try:
        import Augmentor  # noqa: F401
    except ImportError:
        raise SystemExit("--augment needs the Augmentor package: pip install Augmentor")
    script = use_upstream("protopnet") / "img_aug.py"
    old_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "datasets").mkdir()
        (Path(tmp) / "datasets" / "cub200_cropped").symlink_to(out.resolve(), target_is_directory=True)
        os.chdir(tmp)
        try:
            runpy.run_path(str(script), run_name="__main__")
        finally:
            os.chdir(old_cwd)
    print(f"train_cropped_augmented -> {out / 'train_cropped_augmented'}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m competitors.prepare_cub", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cub_root", help="the CUB_200_2011 folder (holds images.txt)")
    parser.add_argument("out", help="output folder")
    parser.add_argument("--augment", action="store_true", help="also write train_cropped_augmented/")
    args = parser.parse_args(argv)
    out = Path(args.out).expanduser()
    write_crops(args.cub_root, out)
    if args.augment:
        augment(out)


if __name__ == "__main__":
    main()
