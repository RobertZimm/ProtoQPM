"""Train ProtoPNet on the shared DINOv2 backbone.

    python -m competitors.protopnet.train \\
        --config competitors/protopnet/configs/training/cub.yaml \\
        --seed 2847391 --out runs/protopnet_cub_2847391

The per-epoch training and test passes, the stage switches (``warm_only``,
``joint``, ``last_only``) and the prototype push are the functions of the
fetched ProtoPNet code; this wrapper arranges them in ProtoPNet's schedule and
supplies data, model and optimizers from the config:

1. *warm-up* (``train.num_warm_epochs``): only add-on layers and prototypes train;
2. *joint*: additionally the inserted backbone blocks train;
3. every ``train.push_every`` epochs from ``train.push_start`` on, the
   prototypes are *pushed* onto their nearest training patch, followed by
   ``train.last_layer_iterations`` passes that train the last layer alone.
   After the last push of the run ``train.final_last_layer_iterations`` passes
   follow instead, if that key is set; the run ends with them.

Writes ``checkpoint.pth`` (the state dict with the best test accuracy among
the pushed models), ``meta.json``, ``train.log`` and, under ``img/``, the image
crops of the pushed prototypes. Checkpoint and ``meta.json`` are rewritten
whenever a pushed model improves on the best one so far, so a run that is
interrupted (for example by a time limit) keeps its best pushed model. A CUDA GPU is required: the fetched training
functions call ``.cuda()`` on every batch.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .._common.data import build_loaders
from .._common.training_config import add_common_args, get, open_log, resolve_training_params, seed_everything
from .._common.upstream import use_upstream
from .build import build_ppnet, expansion_splits

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "training" / "cub.yaml"


def clone_state(model: torch.nn.Module) -> dict:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train ProtoPNet on the shared DINOv2 backbone.")
    add_common_args(parser, DEFAULT_CONFIG)
    params = resolve_training_params(parser.parse_args(argv))
    config, out_dir = params.config, params.out_dir
    if not torch.cuda.is_available():
        raise SystemExit("ProtoPNet's training and push functions move every batch to a CUDA device; "
                         "this wrapper needs a GPU.")
    seed_everything(params.seed)
    log, close_log = open_log(out_dir)
    log(f"dataset={params.dataset} num_classes={params.num_classes} img_size={params.img_size} "
        f"batch_size={params.batch_size} epochs={params.epochs} seed={params.seed}")

    data, model_cfg, train_cfg = config.get("data") or {}, config.get("model") or {}, config["train"]
    backbone = config.get("backbone") or {}
    # ProtoPNet pushes on unnormalised images and normalises them itself with
    # the ImageNet statistics, so training has to use the same statistics.
    if data.get("normalization", "imagenet") != "imagenet":
        raise ValueError("ProtoPNet requires data.normalization: imagenet")
    train_loader, test_loader, push_loader = build_loaders(
        data, params.dataset, train_batch_size=params.batch_size,
        test_batch_size=get(train_cfg, "test_batch_size", int),
        push_batch_size=get(train_cfg, "push_batch_size", int), normalize_push=False)
    log(f"training set size: {len(train_loader.dataset)}")
    log(f"push set size: {len(push_loader.dataset)}")
    log(f"test set size: {len(test_loader.dataset)}")

    prototype_shape = (get(model_cfg, "num_prototypes", int), get(model_cfg, "prototype_dim", int), 1, 1)
    activation = model_cfg.get("prototype_activation_function", "log")
    add_on_type = model_cfg.get("add_on_layers_type", "regular")
    ppnet = build_ppnet(backbone=backbone, num_classes=params.num_classes, prototype_shape=prototype_shape,
                        img_size=params.img_size, prototype_activation_function=activation,
                        add_on_layers_type=add_on_type)
    ppnet = ppnet.cuda()
    parallel = torch.nn.DataParallel(ppnet)     # the fetched functions expect the wrapped model
    expanded = ppnet.features.backbone.expanded

    use_upstream("protopnet")
    import push
    import train_and_test as tnt
    from preprocess import preprocess_input_function

    expanded.set_requires_grad()
    joint_optimizer = torch.optim.Adam([
        {"params": expanded.learnable_parameters(), "lr": get(train_cfg, "joint_lr_features"), "weight_decay": 1e-3},
        {"params": ppnet.add_on_layers.parameters(), "lr": get(train_cfg, "joint_lr_add_on"), "weight_decay": 1e-3},
        {"params": ppnet.prototype_vectors, "lr": get(train_cfg, "joint_lr_prototypes")},
    ])
    joint_scheduler = torch.optim.lr_scheduler.StepLR(
        joint_optimizer, step_size=get(train_cfg, "joint_lr_step_size", int), gamma=0.1)
    warm_optimizer = torch.optim.Adam([
        {"params": ppnet.add_on_layers.parameters(), "lr": get(train_cfg, "warm_lr_add_on"), "weight_decay": 1e-3},
        {"params": ppnet.prototype_vectors, "lr": get(train_cfg, "warm_lr_prototypes")},
    ])
    last_layer_optimizer = torch.optim.Adam(
        [{"params": ppnet.last_layer.parameters(), "lr": get(train_cfg, "last_layer_lr")}])
    coefs = {key: get(train_cfg["loss"], key) for key in ("crs_ent", "clst", "sep", "l1")}

    num_warm_epochs = get(train_cfg, "num_warm_epochs", int)
    push_start, push_every = get(train_cfg, "push_start", int), get(train_cfg, "push_every", int)
    last_layer_iterations = get(train_cfg, "last_layer_iterations", int)
    final_iterations = train_cfg.get("final_last_layer_iterations")
    final_iterations = last_layer_iterations if final_iterations is None else int(final_iterations)
    push_epochs = [e for e in range(params.epochs) if e >= push_start and e % push_every == 0]
    img_dir = out_dir / "img"
    img_dir.mkdir(exist_ok=True)

    def run_epoch(optimizer) -> float:
        tnt.train(model=parallel, dataloader=train_loader, optimizer=optimizer, class_specific=True,
                  coefs=coefs, log=log)
        return tnt.test(model=parallel, dataloader=test_loader, class_specific=True, log=log)

    # Only a pushed model is a valid ProtoPNet (its prototypes are training
    # patches), so the checkpoint is chosen among the pushed states.
    best = {"accuracy": -1.0, "epoch": -1}

    def write_checkpoint(selection: str) -> None:
        tmp = out_dir / "checkpoint.pth.tmp"
        torch.save(clone_state(ppnet), tmp)
        tmp.replace(out_dir / "checkpoint.pth")
        meta = {
            "method": "protopnet",
            "backbone": {"arch": backbone.get("arch", "dinov2"), "model_type": backbone.get("model_type", "base_reg"),
                         "block_expansion": {"enabled": True, "n_splits": expansion_splits(backbone)}},
            "model": {"dataset": params.dataset, "num_classes": params.num_classes,
                      "prototype_shape": list(prototype_shape), "img_size": params.img_size,
                      "prototype_activation_function": activation, "add_on_layers_type": add_on_type},
            "run": {"seed": params.seed, "epochs": params.epochs, "batch_size": params.batch_size,
                    "num_warm_epochs": num_warm_epochs, "push_start": push_start, "push_every": push_every,
                    "last_layer_iterations": last_layer_iterations,
                    "final_last_layer_iterations": final_iterations,
                    "checkpoint_selection": selection},
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        log(f"saved {out_dir / 'checkpoint.pth'}: {selection}")

    def keep_if_best(accuracy: float, epoch: int, stage: str) -> None:
        if accuracy > best["accuracy"]:
            best.update(accuracy=accuracy, epoch=epoch)
            write_checkpoint(f"best test accuracy among the pushed models so far: push of epoch {epoch}, "
                             f"{stage} ({accuracy:.4f})")

    log("start training")
    for epoch in range(params.epochs):
        log(f"epoch: \t{epoch}")
        if epoch < num_warm_epochs:
            tnt.warm_only(model=parallel, log=log)
            run_epoch(warm_optimizer)
        else:
            tnt.joint(model=parallel, log=log)
            expanded.set_requires_grad()    # `joint` enables the whole backbone; keep only the inserted blocks
            joint_scheduler.step()
            run_epoch(joint_optimizer)

        if epoch >= push_start and epoch % push_every == 0:
            push.push_prototypes(
                push_loader, prototype_network_parallel=parallel, class_specific=True,
                preprocess_input_function=preprocess_input_function, prototype_layer_stride=1,
                root_dir_for_saving_prototypes=str(img_dir), epoch_number=epoch,
                prototype_img_filename_prefix="prototype-img",
                prototype_self_act_filename_prefix="prototype-self-act",
                proto_bound_boxes_filename_prefix="bb", save_prototype_class_identity=True, log=log)
            keep_if_best(tnt.test(model=parallel, dataloader=test_loader, class_specific=True, log=log),
                         epoch, "before the last-layer passes")
            tnt.last_only(model=parallel, log=log)
            is_last_push = epoch == push_epochs[-1]
            for iteration in range(final_iterations if is_last_push else last_layer_iterations):
                log(f"last-layer iteration: \t{iteration}")
                keep_if_best(run_epoch(last_layer_optimizer), epoch, f"last-layer pass {iteration}")
            if is_last_push:
                break    # nothing after the last push enters the checkpoint

    if best["epoch"] < 0:
        write_checkpoint("last epoch (no push ran)")
    close_log()


if __name__ == "__main__":
    main()
