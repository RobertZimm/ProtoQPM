"""The paper's interpretability metrics for a baseline checkpoint.

    python -m competitors.metrics <method> <checkpoint> \\
        --config competitors/<method>/configs/cub_dinov2_basereg.yaml \\
        --train-dir /data/cub200_cropped/train_cropped --test-dir /data/cub200_cropped/test_cropped \\
        --cub-root /data/CUB_200_2011 --out result.json

``<checkpoint>`` is a released checkpoint folder or the ``checkpoint.pth`` of a
training run, as for ``competitors.evaluate``. The metrics are those of the
``protoqpm`` metrics stage (:mod:`protoqpm.metrics`), computed from what the
adapter of the method exposes. Both splits are read in order, without
augmentation, under the preprocessing of the evaluation config.

Train split:

* ``class_independence``: on the pooled activations of all units
  (``with_final_features``);
* ``linear_cka``: between the patch tokens of the frozen public backbone and the
  features the prototypes are compared with (``ret_pre_feat_maps``), the space
  the ProtoQPM value is computed in; ``linear_cka_prototype_maps`` uses the
  prototype activation maps (``with_feature_maps``) instead;
* ``simulability``: for a model with prototype vectors, the cosine of every
  prototype with those features; for a model whose units are channels (ComFe
  with ``model.comfe_unit_space: deployed``), the raw channel value. The
  reference backbone (DINOv3 ViT-B/16) sees the same preprocessed images as
  the model.

Test split: ``accuracy`` and the spatial diversity ``sid_max@k`` / ``sid_avg@k``
with the class-to-unit weights of ``class_weight_matrix()``.

Decision layer (CUB only, needs ``--cub-root`` or ``--class-similarity``):
``structural_grounding`` of ``class_weight_matrix()`` and, for a model whose
classifier differs from its class-to-prototype assignment (ProtoPool),
``structural_grounding_decision`` of ``grounding_decision_matrix()``.

Values are on a 0-1 scale. See ``docs/competitors.md`` for which key each
number of the paper's table is.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from protoqpm import metrics
from protoqpm.backbone import load_backbone
from protoqpm.config import BackboneConfig, MetricsConfig

from ._common.backbone import load_frozen_backbone, patch_tokens
from ._common.training_config import load_yaml_config
from ._common.upstream import METHODS
from .evaluate import image_loader, load_adapter


def _rows(maps: torch.Tensor) -> torch.Tensor:
    """``(B, C, H, W)`` -> ``(B * H * W, C)``, patches in row-major order (as the patch tokens)."""
    return maps.permute(0, 2, 3, 1).reshape(-1, maps.shape[1])


def load_reference(weights_dir: str | None = None, weights: str = "", image_size: int = 224) -> torch.nn.Module:
    """The reference backbone of Simulability (``metrics.reference_*`` of the ``protoqpm`` config)."""
    m = MetricsConfig()
    cfg = BackboneConfig(arch=m.reference_arch, model_type=m.reference_model_type,
                         weights_dir=weights_dir or BackboneConfig().weights_dir, weights=weights)
    try:
        return load_backbone(cfg, image_size)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Simulability needs the reference backbone {cfg.arch}/{cfg.model_type}: {e}\n"
            "Download its weights (see the README), or pass --no-simulability to skip it.") from e


@torch.no_grad()
def compute_metrics(adapter, train_loader, test_loader, device: torch.device, *, backbone=None,
                    reference=None, class_sim_gt=None, sid_ks: tuple[int, ...] = (5, 7, 10),
                    bps: int = 100) -> dict[str, float]:
    """All metrics for one adapter.

    ``backbone``: the frozen public backbone (``None`` skips LCKA); ``reference``:
    the reference backbone (``None`` skips Simulability); ``class_sim_gt``: the
    ground-truth class similarity (``None`` skips structural grounding).
    """
    adapter = adapter.to(device).eval()
    results: dict[str, float] = {}

    # -- train split: CI, LCKA, and the features and reference tokens of Simulability
    ci = metrics.ClassIndependence(adapter.num_classes)
    cka: dict[str, metrics.StreamingLinearCKA] = {}
    patches = ref = None
    row, n_images = 0, len(train_loader.dataset)
    for images, labels in tqdm(train_loader, desc="Metrics (train)"):
        images = images.to(device)
        _, features, maps, pooled = adapter(images, ret_pre_feat_maps=True, with_feature_maps=True,
                                            with_final_features=True)
        ci.update(pooled, labels)
        rows = _rows(features)
        if backbone is not None:
            tokens = patch_tokens(backbone, images)
            tokens = tokens.reshape(-1, tokens.shape[-1])
            for key, y in (("linear_cka", rows), ("linear_cka_prototype_maps", _rows(maps))):
                if key not in cka:
                    cka[key] = metrics.StreamingLinearCKA(tokens.shape[1], y.shape[1], device)
                cka[key].update(tokens, y)
        if reference is not None:
            ref_rows = metrics.reference_rows(reference(images)[0], tuple(features.shape[-2:]))
            if patches is None:
                per_image = rows.shape[0] // images.shape[0]
                patches = torch.empty(n_images * per_image, rows.shape[1], dtype=torch.float16)
                ref = torch.empty(n_images * per_image, ref_rows.shape[1], dtype=torch.float16)
            patches[row:row + rows.shape[0]] = rows.half().cpu()
            ref[row:row + rows.shape[0]] = ref_rows.cpu()
            row += rows.shape[0]
    results.update(ci.compute())
    results.update({key: acc.compute() for key, acc in cka.items()})

    # -- test split: accuracy and spatial diversity ------------------------------------
    weight = adapter.class_weight_matrix()
    sid = metrics.SpatialDiversity(weight, sid_ks) if weight is not None else None
    correct = total = 0
    for images, labels in tqdm(test_loader, desc="Metrics (test)"):
        logits, maps = adapter(images.to(device), with_feature_maps=True)
        correct += int((logits.argmax(dim=1).cpu() == labels).sum())
        total += int(labels.numel())
        if sid is not None:
            sid.update(maps, labels)
    results["accuracy"] = correct / max(total, 1)
    if sid is not None:
        results.update(sid.compute())

    # -- decision layer: structural grounding ------------------------------------------
    if class_sim_gt is not None:
        if weight is not None:
            results["structural_grounding"] = metrics.structural_grounding(weight, class_sim_gt)
        decision = adapter.grounding_decision_matrix()
        if decision is not None:
            results["structural_grounding_decision"] = metrics.structural_grounding(decision, class_sim_gt)

    # -- Simulability ----------------------------------------------------------------------
    if reference is not None:
        units = None if adapter.selection is None else list(dict.fromkeys(adapter.selection.tolist()))
        if adapter.proto_layer is not None:
            prototypes = adapter.proto_layer.prototypes.detach()
            sim = metrics.simulability(patches, prototypes if units is None else prototypes[units], ref, bps)
        else:
            sim = metrics.feature_simulability(patches, range(patches.shape[1]) if units is None else units,
                                               ref, bps)
        results.update(sim)
    return results


def class_similarity(cub_root: str | None, matrix_file: str | None) -> np.ndarray | None:
    """Ground-truth class similarity: from CUB's attribute annotations, or a saved
    ``(classes, classes)`` matrix (``.npy``); ``None`` when neither is given."""
    if matrix_file:
        return np.load(Path(matrix_file).expanduser())
    if cub_root:
        return metrics.cub_class_similarity(cub_root)
    return None


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(prog="python -m competitors.metrics", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("checkpoint", help="released checkpoint folder, or checkpoint.pth of a training run")
    parser.add_argument("--config", required=True, help="evaluation config (competitors/<method>/configs/*.yaml)")
    parser.add_argument("--train-dir", required=True, help="training image folder, without offline augmentation")
    parser.add_argument("--test-dir", help="test image folder (overrides data.test_dir)")
    parser.add_argument("--cub-root", help="original CUB_200_2011 folder (attributes/), for structural grounding")
    parser.add_argument("--class-similarity", help="instead of --cub-root: a (classes, classes) similarity matrix, .npy")
    parser.add_argument("--weights-dir", help="backbone weight cache (default: ~/.cache/protoqpm/weights)")
    parser.add_argument("--reference-weights", default="", help="file or URL of the DINOv3 ViT-B/16 weights")
    parser.add_argument("--no-simulability", action="store_true", help="skip Simulability (no reference backbone)")
    parser.add_argument("--batch-size", type=int, help="overrides eval.batch_size")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=0, help="use N evenly spaced images of each split only")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE")
    parser.add_argument("--out", help="write the result as JSON to this file")
    args = parser.parse_args(argv)

    config = load_yaml_config(args.config, args.overrides)
    data = config.setdefault("data", {})
    if args.test_dir:
        data["test_dir"] = args.test_dir
    device = torch.device(args.device)
    img_size = int(data.get("img_size", 224))
    adapter = load_adapter(args.method, args.checkpoint, config, args.weights_dir)
    backbone_section = dict(config.get("backbone") or {})
    if args.weights_dir:
        backbone_section["weights_dir"] = args.weights_dir
    backbone = load_frozen_backbone(backbone_section, img_size).to(device)
    reference = None if args.no_simulability else load_reference(
        args.weights_dir, args.reference_weights, img_size).to(device)
    train = image_loader(config, args.train_dir, args.batch_size, args.num_workers, args.limit)
    test = image_loader(config, data.get("test_dir", ""), args.batch_size, args.num_workers, args.limit)

    m = MetricsConfig()
    result = {
        "method": args.method,
        "checkpoint": str(args.checkpoint),
        "dataset": config["dataset"],
        "num_train_images": len(train.dataset),
        "num_test_images": len(test.dataset),
        "metrics": compute_metrics(adapter, train, test, device, backbone=backbone, reference=reference,
                                   class_sim_gt=class_similarity(args.cub_root, args.class_similarity),
                                   sid_ks=tuple(m.sid_ks), bps=m.simulability_bps),
    }
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).expanduser().write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    main()
