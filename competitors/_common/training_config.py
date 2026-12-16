"""Command line and YAML config shared by the four training wrappers.

    python -m competitors.<name>.train --config <yaml> --seed <seed> --out <run folder>

A training config is a plain YAML mapping with the sections ``dataset``,
``backbone``, ``model``, ``data`` and ``train``; the shipped configs list every
hyperparameter of the paper's runs. ``--set section.key=value`` changes single
values (YAML syntax), e.g. ``--set data.train_dir=/data/cub/train_cropped``.
"""
from __future__ import annotations

import argparse
import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from protoqpm.config import PAPER_SEEDS

from .data import dataset_info

SECTIONS = ("dataset", "backbone", "model", "data", "train", "eval")


@dataclass
class TrainingParams:
    seed: int
    dataset: str
    num_classes: int
    img_size: int
    batch_size: int
    epochs: int
    config: dict
    out_dir: Path


def apply_override(config: dict, text: str) -> None:
    """Apply one ``a.b.c=value`` override in place; the value uses YAML syntax."""
    if "=" not in text:
        raise ValueError(f"Override must look like section.key=value, got {text!r}")
    dotted, raw = text.split("=", 1)
    *parents, key = dotted.strip().split(".")
    node = config
    for parent in parents:
        node = node.setdefault(parent, {})
        if not isinstance(node, dict):
            raise ValueError(f"Cannot set {dotted!r}: {parent!r} is not a section")
    node[key] = yaml.safe_load(raw) if raw.strip() else ""


def load_yaml_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Read a config file, reject unknown top-level sections, apply overrides."""
    with open(path) as f:
        config = yaml.safe_load(f) or {}
    if not isinstance(config, dict):
        raise TypeError(f"{path}: a config must be a mapping of sections")
    config = copy.deepcopy(config)
    for text in overrides or []:
        apply_override(config, text)
    unknown = sorted(set(config) - set(SECTIONS))
    if unknown:
        raise KeyError(f"{path}: unknown config section(s) {unknown}. Valid: {list(SECTIONS)}")
    return config


def add_common_args(parser: argparse.ArgumentParser, default_config: str | Path | None = None) -> None:
    parser.add_argument("--config", default=str(default_config) if default_config else None,
                        required=default_config is None, help="training config (YAML)")
    parser.add_argument("--seed", type=int, default=PAPER_SEEDS[0],
                        help=f"random seed; the paper uses {', '.join(map(str, PAPER_SEEDS))}")
    parser.add_argument("--out", required=True, help="run folder (gets checkpoint.pth, meta.json, train.log)")
    parser.add_argument("--weights-dir", default=None,
                        help="backbone weight cache (default: backbone.weights_dir or ~/.cache/protoqpm/weights)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="override one config value (repeatable)")


def resolve_training_params(args: argparse.Namespace) -> TrainingParams:
    """Config file + command line -> the values every wrapper needs."""
    config = load_yaml_config(args.config, args.overrides)
    if args.weights_dir:
        config.setdefault("backbone", {})["weights_dir"] = args.weights_dir
    dataset = config.get("dataset")
    if not dataset:
        raise ValueError("The training config must name its `dataset` (CUB2011 or StanfordCars).")
    train = config.get("train") or {}
    for key in ("batch_size", "epochs"):
        if key not in train:
            raise KeyError(f"The training config must set train.{key}")
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    return TrainingParams(
        seed=int(args.seed), dataset=dataset, num_classes=int(dataset_info(dataset)["num_classes"]),
        img_size=int((config.get("data") or {}).get("img_size", 224)),
        batch_size=int(train["batch_size"]), epochs=int(train["epochs"]), config=config, out_dir=out_dir)


def get(section: dict, key: str, cast: type = float) -> Any:
    """A required config value, cast to ``cast`` (PyYAML reads ``1e-4`` as a string)."""
    if key not in section:
        raise KeyError(f"Missing config key {key!r}")
    return cast(section[key])


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and all CUDA devices)."""
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def open_log(out_dir: Path, name: str = "train.log"):
    """``(log, close)``: ``log(text)`` prints a line and appends it to ``<out_dir>/<name>``."""
    file = open(Path(out_dir) / name, "a")

    def log(text: str) -> None:
        print(text, flush=True)
        file.write(text + "\n")
        file.flush()

    return log, file.close
