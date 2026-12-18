"""Train ProtoPool on the shared DINOv2 backbone.

    python -m competitors.protopool.train \\
        --config competitors/protopool/configs/training/cub.yaml \\
        --seed 2847391 --out runs/protopool_cub_2847391

The model and its cluster / separation cost (``dist_loss``) are those of the
fetched ProtoPool code. Its training routine is one long function tied to its
own CNNs, data folders and command line, so the schedule is written out here,
following that routine:

1. *warm-up* (``train.warmup_time`` epochs): add-on layer, prototypes and the
   class-to-prototype assignment train, the backbone is frozen;
2. *joint*: additionally the inserted backbone blocks train. During training
   the assignment is sampled with a Gumbel-softmax whose scale grows over
   ``train.gumbel_time`` epochs until it is practically discrete;
3. one *push* of every pool prototype onto its nearest training patch among the
   images of the classes that use it;
4. ``train.finetune_epochs`` epochs that train the last layer alone.

Not carried over from the reference routine: mixup (off by default there),
TensorBoard logging, and the receptive-field crops and image files written
during the push; the push only replaces the prototype vectors.

Writes ``checkpoint.pth`` (the state dict with the best test accuracy among the
pushed model and its last-layer epochs), ``meta.json`` and ``train.log``.
A GPU is required in practice.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .._common.data import build_loaders
from .._common.training_config import add_common_args, get, open_log, resolve_training_params, seed_everything
from .._common.upstream import use_upstream
from .build import build_protopool
from ..proto_non_param.expanded_backbone import draw_plain_backbone_init
from ..protopnet.build import expansion_splits

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "training" / "cub.yaml"

GUMBEL_END = 1e3        # scale at which the assignment counts as discrete
GUMBEL_SCHEDULES = ("sqrt", "geometric")


def gumbel_scale(epoch: int, schedule: str, warmup_time: int, gumbel_time: int) -> float:
    """Gumbel-softmax scale of an epoch (0 means: plain softmax, no sampling).

    * ``sqrt``: ProtoPool's schedule. The scale grows with the square root of
      the epoch from the first epoch on and reaches the final value after
      ``gumbel_time`` epochs.
    * ``geometric``: plain softmax during the warm-up, then a rise from 2 to
      the final value by a constant factor per epoch over ``gumbel_time`` joint
      epochs. Used for CUB, where the fast early rise of ``sqrt`` fixed a
      near-random assignment and training collapsed for some seeds.
    """
    if schedule == "sqrt":
        start = 1.3
        alpha = (GUMBEL_END / start) ** 2 / max(gumbel_time, 1)
        return float(start * math.sqrt(alpha * epoch)) if epoch < gumbel_time else GUMBEL_END
    if schedule == "geometric":
        if epoch < warmup_time:
            return 0.0
        step, start = epoch - warmup_time, 2.0
        return GUMBEL_END if step >= gumbel_time else float(start * (GUMBEL_END / start) ** (step / gumbel_time))
    raise ValueError(f"train.gumbel_schedule must be one of {GUMBEL_SCHEDULES}, got {schedule!r}")


def orthogonality_loss(proto_presence: torch.Tensor) -> torch.Tensor:
    """ProtoPool's regulariser: the slots of a class should hold different prototypes.

    Sum of the cosine similarities between the pool distributions of all slot
    pairs of each class, normalised by the number of slots.
    """
    n_classes, _, n_slots = proto_presence.shape
    similarity = F.cosine_similarity(proto_presence.unsqueeze(2), proto_presence.unsqueeze(-1), dim=1)
    return similarity.sum() / (n_slots * n_classes) - 1


@torch.no_grad()
def push_prototypes(model: torch.nn.Module, loader, device: torch.device) -> None:
    """Replace every pool prototype by its nearest training patch.

    Only images of classes that hold the prototype in one of their slots are
    searched. As in ProtoPool, a prototype that no class uses is set to zero.
    """
    model.eval()
    n_protos = model.prototype_shape[0]
    best_distance = np.full(n_protos, np.inf)
    best_patch = np.zeros(tuple(model.prototype_shape), dtype=np.float32)
    users = [set() for _ in range(n_protos)]                  # classes per prototype
    for cls, slots in enumerate(model.get_map_class_to_prototypes()):
        for proto in np.asarray(slots).ravel():
            users[int(proto)].add(cls)
    for images, labels in loader:
        images = images.to(device)
        distances = model.prototype_distances(images).cpu().numpy()        # (B, P, H, W)
        features = model.conv_features(images).cpu().numpy()               # (B, D, H, W)
        labels = labels.numpy()
        for proto in range(n_protos):
            candidates = np.flatnonzero(np.isin(labels, list(users[proto])))
            if candidates.size == 0:
                continue
            block = distances[candidates, proto]                           # (k, H, W)
            if block.min() < best_distance[proto]:
                k, row, col = np.unravel_index(int(block.argmin()), block.shape)
                best_distance[proto] = block.min()
                best_patch[proto] = features[candidates[k], :, row:row + 1, col:col + 1]
    model.prototype_vectors.data.copy_(torch.as_tensor(best_patch, dtype=torch.float32, device=device))


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader, device: torch.device, scale: float) -> float:
    model.eval()
    correct = total = 0
    for images, labels in loader:
        logits = model(images.to(device), gumbel_scale=scale)[0]
        correct += int((logits.argmax(dim=1).cpu() == labels).sum())
        total += labels.numel()
    return correct / max(total, 1)


def clone_state(model: torch.nn.Module) -> dict:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train ProtoPool on the shared DINOv2 backbone.")
    add_common_args(parser, DEFAULT_CONFIG)
    params = resolve_training_params(parser.parse_args(argv))
    config, out_dir = params.config, params.out_dir
    seed_everything(params.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log, close_log = open_log(out_dir)
    log(f"dataset={params.dataset} num_classes={params.num_classes} img_size={params.img_size} "
        f"batch_size={params.batch_size} epochs={params.epochs} seed={params.seed} device={device}")

    data, model_cfg, train_cfg = config.get("data") or {}, config.get("model") or {}, config["train"]
    backbone = config.get("backbone") or {}
    train_loader, test_loader, push_loader = build_loaders(
        data, params.dataset, train_batch_size=params.batch_size,
        test_batch_size=get(train_cfg, "test_batch_size", int),
        push_batch_size=get(train_cfg, "push_batch_size", int), normalize_push=True, drop_last_train=True)
    log(f"train={len(train_loader.dataset)} push={len(push_loader.dataset)} test={len(test_loader.dataset)}")

    num_prototypes = get(model_cfg, "num_prototypes", int)
    num_descriptive = get(model_cfg, "num_descriptive", int)
    proto_depth = get(model_cfg, "proto_depth", int)
    use_last_layer = bool(model_cfg.get("use_last_layer", True))
    activation = model_cfg.get("prototype_activation_function", "log")
    draw_plain_backbone_init(backbone)      # a seed then starts from the initial weights of the paper's run
    net = build_protopool(backbone=backbone, num_classes=params.num_classes, num_prototypes=num_prototypes,
                          num_descriptive=num_descriptive, proto_depth=proto_depth,
                          use_last_layer=use_last_layer, prototype_activation_function=activation).to(device)
    expanded = net.features.backbone.expanded

    use_upstream("protopool")
    from main import dist_loss      # cluster / separation cost of the fetched code

    lr = get(train_cfg, "lr")
    warmup_time, gumbel_time = get(train_cfg, "warmup_time", int), get(train_cfg, "gumbel_time", int)
    schedule = train_cfg.get("gumbel_schedule", "sqrt")
    finetune_epochs = get(train_cfg, "finetune_epochs", int)
    weights = {key: get(train_cfg["loss"], key) for key in ("clst", "sep", "l1")}
    use_ortho = bool(train_cfg["loss"].get("orthogonality", True))

    def head_groups() -> list[dict]:
        return [{"params": net.add_on_layers.parameters(), "lr": 3 * lr, "weight_decay": 1e-3},
                {"params": net.proto_presence, "lr": 3 * lr},
                {"params": net.prototype_vectors, "lr": 3 * lr}]

    warm_optimizer = torch.optim.Adam(head_groups())
    joint_optimizer = joint_scheduler = None
    criterion = torch.nn.CrossEntropyLoss()

    def l1_term() -> torch.Tensor:
        """L1 norm of the last-layer weights between a class and the slots of other classes."""
        if not use_last_layer:
            return torch.zeros((), device=device)
        off_class = 1 - torch.t(net.prototype_class_identity).to(device)
        return (net.last_layer.weight * off_class).norm(p=1)

    net.features.requires_grad_(False)          # warm-up: backbone frozen
    log("start training")
    scale = 0.0
    for epoch in range(params.epochs):
        scale = gumbel_scale(epoch, schedule, warmup_time, gumbel_time)
        if epoch < warmup_time:
            optimizer = warm_optimizer
        else:
            if joint_optimizer is None:
                expanded.set_requires_grad()    # the inserted blocks join
                blocks = {"params": expanded.learnable_parameters(), "lr": lr / 10, "weight_decay": 1e-3}
                joint_optimizer = torch.optim.Adam([blocks, *head_groups()])
                joint_scheduler = torch.optim.lr_scheduler.StepLR(
                    joint_optimizer, step_size=get(train_cfg, "joint_lr_step_size", int), gamma=0.1)
                log(f"epoch {epoch}: entering the joint stage")
            optimizer = joint_optimizer

        net.train()
        running = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            logits, min_distances, presence = net(images, gumbel_scale=scale)
            own = presence[labels]                                          # (B, P, slots)
            loss = (criterion(logits, labels)
                    + weights["clst"] * dist_loss(net, min_distances, own, num_descriptive)
                    + weights["sep"] * dist_loss(net, min_distances, 1 - own, num_prototypes - num_descriptive,
                                                 sep=True)
                    + weights["l1"] * l1_term())
            if use_ortho:
                loss = loss + orthogonality_loss(net.proto_presence)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += float(loss)
        if optimizer is joint_optimizer:
            joint_scheduler.step()
        accuracy = evaluate(net, test_loader, device, scale)
        log(f"epoch {epoch}: train_loss={running / max(len(train_loader), 1):.4f} "
            f"test_acc={accuracy:.4f} gumbel={scale:.1f}")

    log("pushing prototypes")
    push_prototypes(net, push_loader, device)
    best = {"accuracy": evaluate(net, test_loader, device, GUMBEL_END), "epoch": -1, "state": clone_state(net)}
    log(f"post-push test_acc={best['accuracy']:.4f}")

    if use_last_layer and finetune_epochs > 0:
        log("fine-tuning the last layer")
        net.fine_tune_last_only()
        last_layer_optimizer = torch.optim.Adam(
            [{"params": net.last_layer.parameters(), "lr": lr / 10, "weight_decay": 1e-3}])
        for tune_epoch in range(finetune_epochs):
            net.train()
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                logits = net(images, gumbel_scale=GUMBEL_END)[0]
                loss = criterion(logits, labels) + weights["l1"] * l1_term()
                last_layer_optimizer.zero_grad()
                loss.backward()
                last_layer_optimizer.step()
            accuracy = evaluate(net, test_loader, device, GUMBEL_END)
            log(f"finetune epoch {tune_epoch}: test_acc={accuracy:.4f}")
            if accuracy > best["accuracy"]:
                best.update(accuracy=accuracy, epoch=tune_epoch, state=clone_state(net))
            if (tune_epoch + 1) % 5 == 0:
                for group in last_layer_optimizer.param_groups:
                    group["lr"] *= 0.95

    torch.save(best["state"], out_dir / "checkpoint.pth")
    selection = (f"best test accuracy, last-layer epoch {best['epoch']} ({best['accuracy']:.4f})"
                 if best["epoch"] >= 0 else f"pushed model ({best['accuracy']:.4f})")
    log(f"saved {out_dir / 'checkpoint.pth'}: {selection}")

    meta = {
        "method": "protopool",
        "backbone": {"arch": backbone.get("arch", "dinov2"), "model_type": backbone.get("model_type", "base_reg"),
                     "block_expansion": {"enabled": True, "n_splits": expansion_splits(backbone)}},
        "model": {"dataset": params.dataset, "num_classes": params.num_classes, "num_prototypes": num_prototypes,
                  "num_descriptive": num_descriptive, "proto_depth": proto_depth, "img_size": params.img_size,
                  "use_last_layer": use_last_layer, "prototype_activation_function": activation},
        "run": {"seed": params.seed, "epochs": params.epochs, "batch_size": params.batch_size,
                "warmup_time": warmup_time, "gumbel_time": gumbel_time, "gumbel_schedule": schedule,
                "finetune_epochs": finetune_epochs, "checkpoint_selection": selection},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    close_log()


if __name__ == "__main__":
    main()
