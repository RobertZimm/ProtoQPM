"""Builds ProtoNonParam on the shared DINOv2 weights.

The model class (``PNP``) comes from the fetched ProtoNonParam code; this
factory only supplies the block-expanded backbone built from the public weights
(see ``expanded_backbone.py``).
"""
from __future__ import annotations

import sys

from torch import nn

from .._common.upstream import alias_dinov2, use_upstream
from .expanded_backbone import build_expanded_backbone


def activate_upstream() -> None:
    """Make the fetched ProtoNonParam modules importable."""
    use_upstream("proto_non_param")
    alias_dinov2()
    _provide_crop_keypoint_helper()


def _provide_crop_keypoint_helper() -> None:
    """Supply a helper that albumentations 2.x no longer has.

    The fetched ``data.py`` imports ``crop_keypoint_by_coords`` (present in the
    albumentations 1.4 it was written for) at import time. Only its part-
    annotation dataset, which is not used here, calls it.
    """
    try:
        import albumentations.augmentations.crops.functional as functional
    except ImportError:         # albumentations missing: the import of data.py will say so
        return
    if hasattr(functional, "crop_keypoint_by_coords"):
        return

    def crop_keypoint_by_coords(keypoint, crop_coords):
        """Keypoint ``(x, y, ...)`` in the frame of a crop ``(x_min, y_min, ...)``."""
        return (keypoint[0] - crop_coords[0], keypoint[1] - crop_coords[1], *keypoint[2:])

    functional.crop_keypoint_by_coords = crop_keypoint_by_coords
    sys.modules[functional.__name__] = functional


def build_pnp(*, backbone: dict | None, num_classes: int, n_prototypes: int = 5, gamma: float = 0.999,
              temperature: float = 0.2, sa_init: float = 0.5, n_splits: int = 1,
              fg_extractor: nn.Module | None = None, **kwargs) -> nn.Module:
    """ProtoNonParam with ``n_prototypes`` per class on the block-expanded backbone.

    ``fg_extractor`` separates foreground from background patches during
    training (the training wrapper passes the PCA extractor of the fetched
    code); inference does not call it, so it defaults to a placeholder.
    """
    activate_upstream()
    from modeling.pnp import PNP

    expanded = build_expanded_backbone(backbone, n_splits=n_splits)
    return PNP(backbone=expanded, fg_extractor=fg_extractor if fg_extractor is not None else nn.Identity(),
               n_prototypes=n_prototypes, n_classes=num_classes, gamma=gamma, temperature=temperature,
               sa_init=sa_init, dim=expanded.dim, **kwargs)
