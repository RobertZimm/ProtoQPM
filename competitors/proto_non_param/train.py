"""Train ProtoNonParam on the shared DINOv2 backbone.

    python -m competitors.proto_non_param.train \\
        --config competitors/proto_non_param/configs/training/cub.yaml \\
        --seed 2847391 --out runs/proto_non_param_cub_2847391

The model, its loss and the per-epoch train and test loops are those of the
fetched ProtoNonParam code. This wrapper adds what that code fixes to CUB: the
dataset, class count, image folders and schedule come from the config, and the
backbone is built from the shared weights. The schedule has two stages:

1. *prototype estimation* (epochs before ``train.fine_tuning_start_epoch``):
   no gradient step; the prototypes are estimated by online clustering of
   the frozen patch tokens;
2. *refinement*: the inserted backbone blocks and the score aggregation are
   trained with Adam while the prototypes stay fixed.

Writes ``checkpoint.pth`` (state dict of the last epoch) and ``meta.json``.
A GPU is required in practice.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from .._common.data import eval_transform, image_folder, norm_stats, train_transform
from .._common.training_config import add_common_args, get, resolve_training_params, seed_everything
from .build import activate_upstream, build_pnp

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "training" / "cub.yaml"


class IndexedImageFolder(ImageFolder):
    """Class folders yielding ``(image, label, index)``, the batch layout of the train loop."""

    def __getitem__(self, index: int):
        image, label = super().__getitem__(index)
        return image, label, index


def indexed_folder(path: str, transform, num_classes: int) -> IndexedImageFolder:
    image_folder(path, transform, num_classes)      # same checks and error messages
    return IndexedImageFolder(str(Path(path).expanduser()), transform)


def start_stage(net: torch.nn.Module, refine: bool, backbone_lr: float, classifier_lr: float):
    """Set what is trainable in this epoch; returns the optimizer of the refinement stage."""
    net.requires_grad_(False)
    net.optimizing_prototypes = not refine
    if not refine:
        return None
    net.classifier.requires_grad_(True)
    net.backbone.set_requires_grad()        # the inserted blocks only
    return torch.optim.Adam([
        {"params": net.backbone.learnable_parameters(), "lr": backbone_lr},
        {"params": net.classifier.parameters(), "lr": classifier_lr},
    ])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train ProtoNonParam on the shared DINOv2 backbone.")
    add_common_args(parser, DEFAULT_CONFIG)
    params = resolve_training_params(parser.parse_args(argv))
    config, out_dir = params.config, params.out_dir
    seed_everything(params.seed)

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S", force=True,
                        handlers=[logging.FileHandler(out_dir / "train.log"), logging.StreamHandler(sys.stdout)])
    logger = logging.getLogger("proto_non_param")
    logger.info(f"dataset={params.dataset} num_classes={params.num_classes} img_size={params.img_size} "
                f"batch_size={params.batch_size} epochs={params.epochs} seed={params.seed}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    activate_upstream()
    from modeling.pnp import PCA, PNPCriterion
    from modeling.utils import print_parameters
    from train import test, train

    data, model_cfg, train_cfg = config.get("data") or {}, config.get("model") or {}, config["train"]
    backbone = config.get("backbone") or {}
    mean, std = norm_stats(params.dataset, data.get("normalization", "imagenet"))
    workers = int(data.get("num_workers", 2))
    train_set = indexed_folder(data.get("train_dir", ""),
                               train_transform(params.img_size, mean, std, data.get("train_aug", "none")),
                               params.num_classes)
    test_set = indexed_folder(data.get("test_dir", ""), eval_transform(params.img_size, mean, std),
                              params.num_classes)
    train_loader = DataLoader(train_set, batch_size=params.batch_size, num_workers=workers, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=params.batch_size, num_workers=workers, shuffle=False)

    n_prototypes = get(model_cfg, "n_prototypes", int)
    n_splits = int((backbone.get("block_expansion") or {}).get("n_splits", 1))
    hyper = {key: get(model_cfg, key) for key in ("gamma", "temperature", "sa_init")}
    net = build_pnp(backbone=backbone, num_classes=params.num_classes, n_prototypes=n_prototypes,
                    n_splits=n_splits, use_sinkhorn=True, norm_prototypes=False,
                    fg_extractor=PCA(bg_class=params.num_classes, compare_fn="le", threshold=0.5), **hyper)
    net.to(device)
    criterion = PNPCriterion(l_ppd_coef=get(train_cfg, "ppd_coef"), n_prototypes=n_prototypes,
                             num_classes=params.num_classes)

    first_refinement_epoch = get(train_cfg, "fine_tuning_start_epoch", int)
    for epoch in range(params.epochs):
        refine = epoch >= first_refinement_epoch
        # A new optimizer per epoch, as in the reference implementation: Adam's
        # moment estimates restart with every epoch.
        optimizer = start_stage(net, refine, get(train_cfg, "backbone_lr"), get(train_cfg, "classifier_lr"))
        if epoch > 0:
            net.initializing = False
        logger.info("Stage: " + ("refinement" if refine else "prototype estimation"))
        print_parameters(net=net, logger=logger)
        train(model=net, criterion=criterion if refine else None, dataloader=train_loader, epoch=epoch,
              optimizer=optimizer, logger=logger, device=device)
        accuracy = test(model=net, dataloader=test_loader, epoch=epoch, logger=logger, device=device)
        torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, out_dir / "checkpoint.pth")

    meta = {
        "method": "proto_non_param",
        "backbone": {"arch": backbone.get("arch", "dinov2"), "model_type": backbone.get("model_type", "base_reg"),
                     "freeze": True, "block_expansion": {"enabled": True, "n_splits": n_splits}},
        "model": {"dataset": params.dataset, "num_classes": params.num_classes, "n_prototypes": n_prototypes,
                  "img_size": params.img_size, **hyper},
        "run": {"seed": params.seed, "epochs": params.epochs, "batch_size": params.batch_size,
                "final_test_accuracy": float(accuracy), "checkpoint_selection": "last epoch"},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    logger.info(f"Saved {out_dir / 'checkpoint.pth'}")


if __name__ == "__main__":
    main()
