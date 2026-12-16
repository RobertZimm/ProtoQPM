"""Released checkpoints: the ``.safetensors`` format and the Hugging Face Hub.

A ``.safetensors`` checkpoint holds the same content as a ``.pth`` one, without
pickle: the state dict as tensors, and everything else (config, class names,
prototype sources, ...) as JSON in the file's metadata.

The released models are addressed by name,
``<backbone>/<dataset>/<budget>/seed_<seed>``, e.g.
``dinov2_base_reg/cub/200_6/seed_2847391`` for the final (projected) model and
the same name with ``/finetune`` appended for the fine-tuned model before
projection. Wherever a checkpoint path is expected, such a name works too: it
is downloaded from the Hugging Face Hub on first use.

The baselines trained with this code live under ``baselines/`` in the same
repository:

* ``baselines/dino_qpm/<backbone>/<dataset>/<budget>/seed_<seed>``: the
  fine-tuned DINO-QPM model (it has no projection), with ``/dense`` appended
  its dense model before the QPM selection;
* ``baselines/linear_probe/<backbone>/<dataset>/seed_<seed>``: the linear probe.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch

HF_REPO = "zimmerro/ProtoQPM"
FILE = "model.safetensors"
_META_KEY = "protoqpm"
_MODEL = r"[a-z0-9_]+/[a-z0-9_]+"  # <backbone>/<dataset>
_NAME = re.compile(rf"^(?:{_MODEL}/\d+_\d+/seed_\d+(?:/finetune)?"
                   rf"|baselines/dino_qpm/{_MODEL}/\d+_\d+/seed_\d+(?:/dense)?"
                   rf"|baselines/linear_probe/{_MODEL}/seed_\d+)$")
_EXAMPLE = "dinov2_base_reg/cub/200_6/seed_2847391"
_FORMS = ("<backbone>/<dataset>/<budget>/seed_<seed>[/finetune], "
          "baselines/dino_qpm/<backbone>/<dataset>/<budget>/seed_<seed>[/dense] or "
          f"baselines/linear_probe/<backbone>/<dataset>/seed_<seed>, e.g. {_EXAMPLE}")


def save_safetensors(ckpt: dict, path: str | Path) -> Path:
    """Write a checkpoint dict (as built by ``save_checkpoint``) to a ``.safetensors`` file."""
    from safetensors.torch import save_file
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    tensors = {k: v.detach().cpu().contiguous() for k, v in ckpt["state_dict"].items()}
    save_file(tensors, str(path), metadata={_META_KEY: json.dumps(meta)})
    return path


def load_safetensors(path: str | Path, map_location="cpu") -> dict:
    """Read a ``.safetensors`` checkpoint back into the checkpoint dict."""
    from safetensors import safe_open
    from safetensors.torch import load_file
    with safe_open(str(path), framework="pt") as f:
        meta = (f.metadata() or {}).get(_META_KEY)
    if meta is None:
        raise ValueError(f"{path} is not a ProtoQPM checkpoint (no '{_META_KEY}' metadata)")
    ckpt = json.loads(meta)
    ckpt["state_dict"] = load_file(str(path), device=str(map_location))
    return ckpt


def export(checkpoint: str | Path, out_path: str | Path) -> Path:
    """Rewrite a ``.pth`` checkpoint as ``.safetensors``."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return save_safetensors(ckpt, out_path)


def is_released_name(name: str) -> bool:
    return bool(_NAME.match(str(name)))


def download(name: str, repo: str = HF_REPO, cache_dir: str | Path | None = None) -> Path:
    """Fetch the released model ``name`` from the Hugging Face Hub; returns the local file."""
    if not is_released_name(name):
        raise ValueError(f"'{name}' is not a released model name ({_FORMS})")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise ImportError("Downloading released models needs huggingface_hub: pip install 'protoqpm[hub]'") from e
    return Path(hf_hub_download(repo, f"{name}/{FILE}", cache_dir=cache_dir))


def resolve(checkpoint: str | Path) -> Path:
    """An existing file as is; otherwise the released model of that name, downloaded."""
    path = Path(checkpoint).expanduser()
    if path.exists():
        return path
    if is_released_name(str(checkpoint)):
        return download(str(checkpoint))
    raise FileNotFoundError(f"{checkpoint}: no such file, and not a released model name ({_FORMS})")
