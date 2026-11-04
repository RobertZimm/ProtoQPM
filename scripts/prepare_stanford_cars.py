"""Download Stanford Cars (official 8,144 / 8,041 split) and write it as an ImageFolder.

The original Stanford download page is offline. This uses the Hugging Face
mirror ``tanganke/stanford_cars`` and writes

    <out>/train/<class name>/<index>.jpg
    <out>/test/<class name>/<index>.jpg

which is what ``data.dataset = "imagefolder"`` expects (configs/stanford_cars.yaml).

    pip install datasets
    python scripts/prepare_stanford_cars.py /data/stanford_cars
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path


def safe(name: str) -> str:
    return re.sub(r"[^\w\-. ]+", "_", name).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", help="output folder (gets train/ and test/)")
    parser.add_argument("--repo", default="tanganke/stanford_cars")
    parser.add_argument("--limit", type=int, default=0, help="only write the first N images per split (testing)")
    args = parser.parse_args()
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("This script needs the Hugging Face datasets package: pip install datasets")

    out = Path(args.out).expanduser()
    for split in ("train", "test"):
        ds = load_dataset(args.repo, split=split, streaming=bool(args.limit))
        names = ds.features["label"].names
        for i, row in enumerate(ds):
            if args.limit and i >= args.limit:
                break
            folder = out / split / f"{row['label']:03d}.{safe(names[row['label']])}"
            folder.mkdir(parents=True, exist_ok=True)
            row["image"].convert("RGB").save(folder / f"{i:05d}.jpg", quality=95)
        print(f"{split}: {i + 1 if not args.limit else min(i, args.limit)} images -> {out / split}")


if __name__ == "__main__":
    main()
