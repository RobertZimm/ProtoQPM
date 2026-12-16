"""Train ComFe on the shared frozen DINOv2 backbone.

    python -m competitors.comfe.train \\
        --config competitors/comfe/configs/training/cub.yaml \\
        --seed 2847391 --out runs/comfe_cub_2847391

ComFe trains through its own Hydra and Lightning entry point (``main.py`` of the
fetched code): model, losses, optimizer, augmentations and trainer are all its
own. This wrapper runs that entry point with the config files in
``hydra_overlay/``, which replace two things: the backbone (the shared DINOv2
instead of a torch.hub download) and the dataset (class folders of CUB or
Stanford Cars). The values of the training config (``head:`` arguments, epochs,
batch size, data folder) are passed as Hydra overrides.

ComFe keeps the checkpoint with the best validation accuracy; neither dataset
has a validation split, so this is the test split, as in the paper's runs.
That checkpoint is copied to ``<out>/checkpoint.pth`` together with a
``meta.json`` holding the head arguments; ComFe's own output (logs, Lightning
checkpoints) is in ``<out>/lightning_<seed>/``. A GPU is required in practice.
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import shutil
import sys
from pathlib import Path

from .._common.backbone import backbone_args
from .._common.training_config import add_common_args, resolve_training_params
from .._common.upstream import use_upstream
from .build import activate_upstream

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "training" / "cub.yaml"
OVERLAY_DIR = Path(__file__).parent / "hydra_overlay"
REPO_ROOT = Path(__file__).resolve().parents[2]

# dataset -> (dataset overlay, experiment overlay)
OVERLAYS = {"CUB2011": ("cub", "comfe_canonical_cub"), "StanfordCars": ("cars", "comfe_canonical_cars")}
TASK_NAME = "lightning"


def hydra_overrides(params, config: dict) -> list[str]:
    """Command line for ComFe's ``main.py``."""
    dataset_overlay, experiment = OVERLAYS[params.dataset]
    backbone, data, train = backbone_args(config.get("backbone")), config.get("data") or {}, config["train"]
    if not data.get("root"):
        raise ValueError("Set data.root to the dataset folder (see docs/competitors.md).")
    head = "model.networks.networks.base_clustering"
    net = "model.networks.networks.backbone"
    overrides = [
        f"--config-dir={OVERLAY_DIR}",
        "+R=comfe",
        f"+model/dataset={dataset_overlay}",
        "+model/networks=canonical",
        f"+experiment={experiment}",
        f"seed={params.seed}",
        f"task_name={TASK_NAME}",
        f"paths.log_dir={params.out_dir.as_posix()}/",
        f"model.dataset.data_dir={Path(data['root']).expanduser().as_posix()}",
        f"model.trainer.max_epochs={params.epochs}",
        f"model.dataloaders.batch_size={params.batch_size}",
        f"model.dataloaders.num_workers={int(data.get('num_workers', 2))}",
        f"{net}.arch={backbone.arch}",
        f"{net}.model_type={backbone.model_type}",
        f"{net}.weights_dir={backbone.weights_dir}",
        f"{net}.img_size={params.img_size}",
        f"{head}.num_classes={params.num_classes}",
    ]
    if backbone.weights:
        overrides.append(f"{net}.weights={backbone.weights}")
    overrides += [f"{head}.{key}={value}" for key, value in (config.get("model") or {}).get("head", {}).items()]
    return overrides


def export_best_checkpoint(lightning_dir: Path, out_dir: Path, meta: dict) -> Path:
    """Copy ComFe's best checkpoint to ``checkpoint.pth`` and write ``meta.json``."""
    from .adapter import ComFeAdapter

    candidates = sorted((lightning_dir / "checkpoints").glob("epoch_*.ckpt"), key=lambda p: p.stat().st_mtime)
    best = candidates[-1] if candidates else lightning_dir / "checkpoints" / "last.ckpt"
    if not best.exists():
        raise FileNotFoundError(f"No Lightning checkpoint under {lightning_dir / 'checkpoints'}")
    meta["model"]["comfe_kwargs"] = ComFeAdapter.read_checkpoint(best)[1]["model"]["comfe_kwargs"]
    meta["run"]["checkpoint_selection"] = f"best validation (= test) accuracy: {best.name}"
    shutil.copy2(best, out_dir / "checkpoint.pth")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return out_dir / "checkpoint.pth"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train ComFe on the shared frozen DINOv2 backbone.")
    add_common_args(parser, DEFAULT_CONFIG)
    parser.add_argument("--dry-run", action="store_true", help="print the Hydra command without running it")
    args = parser.parse_args(argv)
    params = resolve_training_params(args)
    config = params.config
    if params.dataset not in OVERLAYS:
        raise ValueError(f"No ComFe overlay for dataset {params.dataset!r}")

    overrides = hydra_overrides(params, config)
    upstream = use_upstream("comfe")
    activate_upstream()     # also covers ComFe's import of the optional xformers package
    print(f"python {upstream / 'main.py'} " + " ".join(overrides), flush=True)
    if args.dry_run:
        return

    # ComFe's configs read PROJECT_ROOT, and its main.py locates the project
    # from the working directory. The overlay configs name classes of this
    # package, so the repository root has to stay importable after the chdir.
    os.environ.setdefault("PROJECT_ROOT", str(upstream))
    sys.path.insert(1, str(REPO_ROOT))
    old_argv, old_cwd = sys.argv, os.getcwd()
    sys.argv = ["main.py", *overrides]
    os.chdir(upstream)
    try:
        runpy.run_path(str(upstream / "main.py"), run_name="__main__")
    finally:
        os.chdir(old_cwd)
        sys.argv = old_argv

    backbone = backbone_args(config.get("backbone"))
    meta = {
        "method": "comfe",
        "backbone": {"arch": backbone.arch, "model_type": backbone.model_type},
        "model": {"dataset": params.dataset, "num_classes": params.num_classes, "img_size": params.img_size},
        "run": {"seed": params.seed, "epochs": params.epochs, "batch_size": params.batch_size},
    }
    path = export_best_checkpoint(params.out_dir / f"{TASK_NAME}_{params.seed}", params.out_dir, meta)
    print(f"saved {path}", flush=True)


if __name__ == "__main__":
    main()
