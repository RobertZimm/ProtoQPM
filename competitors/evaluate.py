"""Evaluate a baseline checkpoint: top-1 test accuracy and what the adapter exposes.

    python -m competitors.evaluate <method> <checkpoint> \\
        --config competitors/<method>/configs/cub_dinov2_basereg.yaml --test-dir /data/cub200_cropped/test_cropped

``<checkpoint>`` is either a released checkpoint (a folder with
``model.safetensors`` and ``config.json``, see ``export.py``) or the
``checkpoint.pth`` of a training run. The config names the test images and the
preprocessing; the paper's protocol is a 224 px input normalised with the
dataset statistics, a square resize of the cropped CUB images and a
shorter-side resize plus centre crop for Stanford Cars.

Besides the accuracy this prints the shapes of the adapter's interpretability
outputs (prototype vectors, class-to-prototype weights, activation maps), which
are what the interpretability metrics of the paper are computed from
(``python -m competitors.metrics``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ._common.adapter_base import adapter_class
from ._common.data import dataset_info, eval_transform, image_folder, make_loader, norm_stats, top1_accuracy
from ._common.training_config import load_yaml_config
from ._common.upstream import METHODS
from .export import is_release, load_released, read_release


def load_adapter(method: str, checkpoint: str | Path, config: dict | None = None, weights_dir: str | None = None):
    """Adapter (in eval mode) for a released checkpoint or a training checkpoint."""
    if is_release(checkpoint):
        released_method = read_release(checkpoint)[1]["method"]
        if released_method != method:
            raise ValueError(f"{checkpoint} is a {released_method} checkpoint, not {method}.")
        kwargs = {}
        if method == "comfe":
            kwargs["unit_space"] = ((config or {}).get("model") or {}).get("comfe_unit_space", "backbone")
        return load_released(checkpoint, weights_dir=weights_dir, **kwargs)
    config = dict(config or {})
    if weights_dir:
        config["backbone"] = {**(config.get("backbone") or {}), "weights_dir": weights_dir}
    return adapter_class(method).from_checkpoint(checkpoint, config).eval()


def image_loader(config: dict, directory: str, batch_size: int | None = None, num_workers: int = 0,
                 limit: int = 0):
    """In-order loader of an image folder under the preprocessing of the evaluation
    config (``dataset``, ``data`` and ``eval`` sections), without augmentation."""
    data = config.get("data") or {}
    img_size = int(data.get("img_size", 224))
    mean, std = norm_stats(config["dataset"], data.get("normalization", "dataset"))
    dataset = image_folder(directory,
                           eval_transform(img_size, mean, std, data.get("test_resize", "square")),
                           dataset_info(config["dataset"])["num_classes"])
    if limit:
        # evenly spaced, so that a subset still covers all classes
        step = max(len(dataset) // limit, 1)
        dataset = torch.utils.data.Subset(dataset, list(range(0, len(dataset), step))[:limit])
    batch_size = batch_size or int((config.get("eval") or {}).get("batch_size", 32))
    return make_loader(dataset, batch_size, shuffle=False, num_workers=num_workers)


def test_loader(config: dict, batch_size: int | None = None, num_workers: int = 0, limit: int = 0):
    """Test loader of the evaluation config (``data.test_dir``)."""
    return image_loader(config, (config.get("data") or {}).get("test_dir", ""), batch_size, num_workers, limit)


@torch.no_grad()
def describe_outputs(adapter, images: torch.Tensor) -> dict:
    """Shapes of everything the adapter exposes, for one batch."""
    logits, features, maps, pooled = adapter(images, ret_pre_feat_maps=True, with_feature_maps=True,
                                             with_final_features=True)
    weights = adapter.class_weight_matrix()
    decision = adapter.grounding_decision_matrix()
    prototypes = adapter.proto_layer.prototypes if adapter.proto_layer is not None else None
    return {
        "logits": list(logits.shape),
        "prototypes": list(prototypes.shape) if prototypes is not None else None,
        "similarity": adapter.proto_layer.similarity_method if adapter.proto_layer is not None else None,
        "pre_feature_maps": list(features.shape),
        "prototype_activation_maps": list(maps.shape),
        "pooled_prototype_activations": list(pooled.shape),
        "class_weight_matrix": list(weights.shape) if weights is not None else None,
        "decision_matrix": list(decision.shape) if decision is not None else None,
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(prog="python -m competitors.evaluate", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("checkpoint", help="released checkpoint folder, or checkpoint.pth of a training run")
    parser.add_argument("--config", required=True, help="evaluation config (competitors/<method>/configs/*.yaml)")
    parser.add_argument("--test-dir", help="test image folder (overrides data.test_dir)")
    parser.add_argument("--weights-dir", help="backbone weight cache (default: ~/.cache/protoqpm/weights)")
    parser.add_argument("--batch-size", type=int, help="overrides eval.batch_size")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=0, help="evaluate on N evenly spaced test images only")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE")
    parser.add_argument("--out", help="write the result as JSON to this file")
    args = parser.parse_args(argv)

    config = load_yaml_config(args.config, args.overrides)
    if args.test_dir:
        config.setdefault("data", {})["test_dir"] = args.test_dir
    device = torch.device(args.device)
    adapter = load_adapter(args.method, args.checkpoint, config, args.weights_dir).to(device)
    loader = test_loader(config, args.batch_size, args.num_workers, args.limit)

    result = {
        "method": args.method,
        "checkpoint": str(args.checkpoint),
        "dataset": config["dataset"],
        "num_images": len(loader.dataset),
        "accuracy": top1_accuracy(adapter, loader, device, progress=True),
        "outputs": describe_outputs(adapter, next(iter(loader))[0][:2].to(device)),
    }
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).expanduser().write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    main()
