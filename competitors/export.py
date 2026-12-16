"""Released-checkpoint format of the baselines: everything except the frozen backbone.

    python -m competitors.export <method> <run>/checkpoint.pth <out folder> \\
        --config competitors/<method>/configs/cub_dinov2_basereg.yaml --seed 2847391

A training checkpoint of a baseline contains the complete DINOv2 backbone
(about 340 MB), although training never changes it: ComFe keeps the backbone
frozen, and the other three methods train only the transformer blocks that
block expansion inserts. The exporter removes exactly the tensors that are
still the public DINOv2 weights (it compares them bit by bit with the public
file and stops if one differs) and writes

    <out>/model.safetensors    every other tensor: the head, the prototypes and
                               the inserted backbone blocks
    <out>/config.json          method, dataset, seed, number of classes, the
                               pinned commit of the method's code, the backbone
                               and the arguments needed to rebuild the model

:func:`load_released` rebuilds the full model from such a folder and the public
backbone weights, which ``protoqpm.backbone`` downloads on first use. The
method's own code has to be fetched for this (``competitors/fetch_upstream.py``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

FORMAT_VERSION = 1
# released baselines on the Hugging Face Hub, in the repository of the ProtoQPM models
_NAME = re.compile(r"^baselines/(?:protopnet|protopool|comfe|proto_non_param)/[a-z0-9_]+/[a-z0-9_]+/seed_\d+$")
_NAME_FORM = "baselines/<method>/<backbone>/<dataset>/seed_<seed>, e.g. baselines/protopnet/dinov2_base_reg/cub/seed_2847391"
WEIGHTS_NAME = "model.safetensors"
CONFIG_NAME = "config.json"


# ---------------------------------------------------------------------------
# File format (no model code needed)
# ---------------------------------------------------------------------------

def split_state(state: dict[str, Tensor], frozen_keys) -> tuple[dict[str, Tensor], list[str]]:
    """``(tensors to release, removed keys)``; every frozen key must be in ``state``."""
    frozen = set(frozen_keys)
    missing = sorted(frozen - state.keys())
    if missing:
        raise KeyError(f"{len(missing)} backbone tensors are not in the checkpoint, e.g. {missing[:3]}")
    kept = {key: value for key, value in state.items() if key not in frozen}
    return kept, [key for key in state if key in frozen]


def merge_state(released: dict[str, Tensor], backbone: dict[str, Tensor]) -> dict[str, Tensor]:
    """Full state dict from released tensors and the frozen backbone tensors."""
    overlap = sorted(released.keys() & backbone.keys())
    if overlap:
        raise KeyError(f"Released checkpoint and backbone both define {overlap[:3]}")
    return {**backbone, **released}


def write_release(out_dir: str | Path, tensors: dict[str, Tensor], config: dict) -> Path:
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    # safetensors refuses tensors that share memory (prototype views do), so every tensor is copied.
    save_file({key: value.detach().cpu().contiguous().clone() for key, value in tensors.items()},
              str(out_dir / WEIGHTS_NAME), metadata={"format": "pt"})
    (out_dir / CONFIG_NAME).write_text(json.dumps({"format_version": FORMAT_VERSION, **config}, indent=2) + "\n")
    return out_dir


def is_released_name(name: str | Path) -> bool:
    """Whether ``name`` has the form ``baselines/<method>/<backbone>/<dataset>/seed_<seed>``."""
    return bool(_NAME.match(str(name)))


def download(name: str, repo: str | None = None, cache_dir: str | Path | None = None) -> Path:
    """Fetch the released baseline ``name`` from the Hugging Face Hub; returns the local folder."""
    if not is_released_name(name):
        raise ValueError(f"'{name}' is not a released baseline name ({_NAME_FORM})")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise ImportError("Downloading released models needs huggingface_hub: pip install 'protoqpm[hub]'") from e
    if repo is None:
        from protoqpm.hub import HF_REPO as repo
    files = [Path(hf_hub_download(repo, f"{name}/{file}", cache_dir=cache_dir)) for file in (CONFIG_NAME, WEIGHTS_NAME)]
    return files[1].parent


def release_paths(path: str | Path) -> tuple[Path, Path]:
    """``(model.safetensors, config.json)`` for a release folder, its weights file, or a
    released name (``baselines/<method>/<backbone>/<dataset>/seed_<seed>``, downloaded on first use)."""
    if not Path(path).expanduser().exists() and is_released_name(path):
        path = download(str(path))
    path = Path(path).expanduser()
    folder = path if path.is_dir() else path.parent
    weights = path if path.is_file() else folder / WEIGHTS_NAME
    for file in (weights, folder / CONFIG_NAME):
        if not file.is_file():
            raise FileNotFoundError(f"{file} not found; a released checkpoint is a folder with "
                                    f"{WEIGHTS_NAME} and {CONFIG_NAME}.")
    return weights, folder / CONFIG_NAME


def read_release(path: str | Path) -> tuple[dict[str, Tensor], dict]:
    weights, config_file = release_paths(path)
    config = json.loads(config_file.read_text())
    if config.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{config_file}: format_version {config.get('format_version')!r} is not supported "
                         f"(this code reads version {FORMAT_VERSION}).")
    return load_file(str(weights)), config


def is_release(path: str | Path) -> bool:
    if is_released_name(path):
        return True
    path = Path(path).expanduser()
    return path.is_dir() or path.suffix == ".safetensors"


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Export and load (need the method's code and the public backbone weights)
# ---------------------------------------------------------------------------

def _with_weights_dir(meta: dict, weights_dir: str | None) -> dict:
    if weights_dir:
        meta = {**meta, "backbone": {**(meta.get("backbone") or {}), "weights_dir": weights_dir}}
    return meta


def export_checkpoint(method: str, checkpoint: str | Path, out_dir: str | Path, *, config: dict | None = None,
                      dataset: str | None = None, seed: int | None = None, weights_dir: str | None = None,
                      extra: dict | None = None) -> dict:
    """Write the released form of a training checkpoint; returns a summary.

    ``config`` is the evaluation config of the method (fallback for what the
    run's ``meta.json`` does not record). ``extra`` is stored in ``config.json``
    as given (for example the test accuracy).
    """
    from ._common.adapter_base import adapter_class, merge_meta, read_meta
    from ._common.backbone import backbone_weights_path
    from ._common.upstream import read_pin

    adapter = adapter_class(method)
    state, from_checkpoint = adapter.read_checkpoint(checkpoint)
    run_meta = read_meta(checkpoint)
    meta = _with_weights_dir(merge_meta(merge_meta(config, from_checkpoint), run_meta), weights_dir)

    net = adapter.build(meta)                       # public backbone weights, untrained head
    public = {key: value.detach().clone() for key, value in net.state_dict().items()}
    frozen = adapter.frozen_backbone_keys(net)
    kept, removed = split_state(state, frozen)
    changed = [key for key in removed
               if state[key].shape != public[key].shape or not torch.equal(state[key].cpu(), public[key])]
    if changed:
        raise RuntimeError(
            f"{len(changed)} backbone tensors of {checkpoint} differ from the public weights "
            f"(e.g. {changed[:3]}); they cannot be removed. Is this the right backbone?")
    net.load_state_dict(state, strict=True)         # the checkpoint fits the rebuilt model

    pin = read_pin(method)
    backbone = meta.get("backbone") or {}
    weights_path = backbone_weights_path(backbone)
    model = {key: value for key, value in (meta.get("model") or {}).items() if key != "comfe_unit_space"}
    run = run_meta.get("run") or {}
    release = {
        "method": method,
        "dataset": dataset or model.get("dataset") or (config or {}).get("dataset"),
        "seed": seed if seed is not None else run.get("seed"),
        "num_classes": int(getattr(net, "num_classes", None) or getattr(net, "n_classes", 0)
                           or model.get("num_classes", 0)),
        "upstream": {"name": pin.get("name", method), "repo": pin["repo"], "commit": pin["commit"],
                     "licence": pin.get("licence", "")},
        "backbone": {
            "arch": backbone.get("arch", "dinov2"),
            "model_type": backbone.get("model_type", "base_reg"),
            **({"block_expansion": backbone["block_expansion"]} if backbone.get("block_expansion") else {}),
            "weights_file": weights_path.name,
            "weights_sha256": sha256_of(weights_path),
        },
        "model": model,
        "removed": {"prefix": adapter.BACKBONE_PREFIX, "tensors": len(removed)},
        "kept": {"tensors": len(kept), "backbone_tensors": sum(k.startswith(adapter.BACKBONE_PREFIX) for k in kept)},
    }
    if run.get("checkpoint_selection"):
        release["checkpoint_selection"] = run["checkpoint_selection"]
    if extra:
        release.update(extra)
    out_dir = write_release(out_dir, kept, release)
    return {
        "out_dir": str(out_dir),
        "bytes_before": Path(checkpoint).stat().st_size,
        "bytes_after": (out_dir / WEIGHTS_NAME).stat().st_size,
        "tensors_removed": len(removed),
        "tensors_kept": len(kept),
    }


def load_released(path: str | Path, *, weights_dir: str | None = None, weights: str | None = None, **adapter_kwargs):
    """Adapter with the full model, rebuilt from a released checkpoint.

    ``weights_dir`` is the cache folder of the public backbone weights
    (default ``~/.cache/protoqpm/weights``; the file is downloaded if absent),
    ``weights`` an explicit file or URL. The backbone file is not required to
    be the one named in ``config.json``, but a different checksum is reported.
    """
    from ._common.adapter_base import adapter_class
    from ._common.backbone import backbone_weights_path

    tensors, config = read_release(path)
    adapter = adapter_class(config["method"])
    meta = _with_weights_dir({"backbone": dict(config.get("backbone") or {}), "model": dict(config.get("model") or {})},
                             weights_dir)
    if weights:
        meta["backbone"]["weights"] = weights
    expected = config.get("backbone", {}).get("weights_sha256")
    if expected and sha256_of(backbone_weights_path(meta["backbone"])) != expected:
        print(f"warning: the backbone weights differ from those the checkpoint was exported with "
              f"({config['backbone'].get('weights_file')}); results will not match.")

    net = adapter.build(meta)
    frozen = set(adapter.frozen_backbone_keys(net))
    missing, unexpected = net.load_state_dict(tensors, strict=False)
    if unexpected or set(missing) != frozen:
        not_backbone = sorted(set(missing) - frozen)
        not_released = sorted(frozen - set(missing))
        raise RuntimeError(
            f"{path} does not fit the rebuilt {config['method']} model: unexpected {list(unexpected)[:3]}, "
            f"missing {not_backbone[:3]}, backbone tensors present although they should be absent {not_released[:3]}")
    if config["method"] == "comfe":
        adapter_kwargs.setdefault("unit_space", "backbone")
    return adapter(net, **adapter_kwargs).eval()


def main(argv: list[str] | None = None) -> None:
    from ._common.training_config import load_yaml_config
    from ._common.upstream import METHODS

    parser = argparse.ArgumentParser(prog="python -m competitors.export", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("checkpoint", help="training checkpoint (checkpoint.pth, with meta.json next to it)")
    parser.add_argument("out", help="output folder")
    parser.add_argument("--config", help="evaluation config of the method (fallback for missing meta.json values)")
    parser.add_argument("--dataset", help="dataset name to record (default: from meta.json or the config)")
    parser.add_argument("--seed", type=int, help="seed to record (default: from meta.json)")
    parser.add_argument("--accuracy", type=float, help="test accuracy to record")
    parser.add_argument("--weights-dir", help="backbone weight cache (default: ~/.cache/protoqpm/weights)")
    args = parser.parse_args(argv)
    config = load_yaml_config(args.config) if args.config else None
    extra = {"accuracy": args.accuracy} if args.accuracy is not None else None
    summary = export_checkpoint(args.method, args.checkpoint, args.out, config=config, dataset=args.dataset,
                                seed=args.seed, weights_dir=args.weights_dir, extra=extra)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
