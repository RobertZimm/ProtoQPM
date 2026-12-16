"""The shared DINOv2 backbone, taken from the public ``protoqpm`` package.

Every baseline runs on the backbone ProtoQPM uses (DINOv2 ViT-B/14 with
registers by default). The weights are the public files that
``protoqpm.backbone`` downloads and caches; a baseline checkpoint released
with this repository therefore does not contain them (see ``export.py``).

Two forms are used:

* the frozen backbone as ``protoqpm.backbone.load_backbone`` builds it
  (ComFe), wrapped by :class:`BackboneAsTokens`;
* the public state dict itself (ProtoPNet, ProtoPool, ProtoNonParam), which the
  block-expanded ViT of ``proto_non_param/expanded_backbone.py`` is built from;
  :class:`BackboneAsCNN` turns its patch tokens into a feature map.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
from torch import Tensor, nn

from protoqpm.backbone import get_spec, load_backbone, weights_file
from protoqpm.config import BackboneConfig

_DEFAULTS = BackboneConfig()


def backbone_args(section: dict | None) -> SimpleNamespace:
    """``backbone:`` config section -> the fields ``protoqpm.backbone`` reads.

    ``weights_dir`` and ``weights`` have the meaning of the ``protoqpm`` config
    (cache folder, and an explicit file or URL); other keys of the section
    (``freeze``, ``block_expansion``) are handled by the build factories.
    """
    section = section or {}
    return SimpleNamespace(
        arch=section.get("arch", _DEFAULTS.arch),
        model_type=section.get("model_type", _DEFAULTS.model_type),
        weights_dir=section.get("weights_dir") or _DEFAULTS.weights_dir,
        weights=section.get("weights") or "",
    )


def backbone_weights_path(section: dict | None):
    """Local path of the public backbone weights (downloaded on first use)."""
    args = backbone_args(section)
    spec = get_spec(args.arch, args.model_type)
    if spec.arch != "dinov2" or spec.base:
        raise ValueError(f"The baselines use plain DINOv2 backbones, got {spec.arch}/{spec.model_type}.")
    return weights_file(spec, args.weights_dir, args.weights)


def public_state_dict(section: dict | None) -> dict[str, Tensor]:
    """The released DINOv2 state dict, as published by its authors."""
    return torch.load(backbone_weights_path(section), map_location="cpu", weights_only=True)


def load_frozen_backbone(section: dict | None, image_size: int = 224) -> nn.Module:
    """Frozen backbone mapping images to ``(patch tokens (B, N, D), cls (B, D))``."""
    args = backbone_args(section)
    spec = get_spec(args.arch, args.model_type)
    if spec.patch_size is None:
        raise ValueError(f"{spec.arch}/{spec.model_type} has no patch tokens; the baselines need a ViT.")
    return load_backbone(args, image_size)


def grid_side(n_patches: int) -> int:
    side = math.isqrt(n_patches)
    if side * side != n_patches:
        raise ValueError(f"{n_patches} patch tokens do not form a square grid.")
    return side


def tokens_to_map(tokens: Tensor) -> Tensor:
    """``(B, N, D)`` patch tokens -> ``(B, D, H, W)`` feature map."""
    b, n, d = tokens.shape
    side = grid_side(n)
    return tokens.transpose(1, 2).reshape(b, d, side, side).contiguous()


def patch_tokens(backbone: nn.Module, images: Tensor) -> Tensor:
    """Final-layer patch tokens of either backbone form."""
    if hasattr(backbone, "forward_features"):              # block-expanded ViT
        return backbone.forward_features(images)["x_norm_patchtokens"]
    return backbone(images)[0]                             # protoqpm backbone


class BackboneAsCNN(nn.Module):
    """Presents a ViT as the ``features`` module of ProtoPNet / ProtoPool.

    Both models expect ``features(x) -> (B, C, H, W)``; this returns the patch
    tokens on their grid. No parameters are added.
    """

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: Tensor) -> Tensor:
        return tokens_to_map(patch_tokens(self.backbone, x))


class BackboneAsTokens(nn.Module):
    """Presents the frozen backbone to ComFe: images -> ``(B, N, D)`` patch tokens.

    Takes the place of ComFe's own DINOv2 wrapper. The backbone stays frozen
    and in eval mode whatever mode the surrounding module is in.
    """

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()

    def forward(self, images: Tensor) -> Tensor:
        self.backbone.eval()
        with torch.inference_mode():
            patches = self.backbone(images)[0]
        return patches.clone()      # a normal tensor again, so the head can backpropagate past it


class VGGChannelStub(nn.Sequential):
    """Placeholder ``features`` module for constructing ProtoPNet / ProtoPool.

    Their constructors only accept the CNNs they know: they read the class name
    of ``features`` (it has to start with ``VGG`` or ``RES``) and take the
    number of output channels from its last convolution. This stub answers both
    questions for a ViT of width ``channels``; the build factories replace it
    with the real backbone right after construction. Creating it leaves the
    random number generator untouched, so the head is initialised from the same
    random stream as without the stub.
    """

    def __init__(self, channels: int):
        rng_state = torch.get_rng_state()
        super().__init__(nn.Conv2d(1, channels, kernel_size=1))
        torch.set_rng_state(rng_state)
