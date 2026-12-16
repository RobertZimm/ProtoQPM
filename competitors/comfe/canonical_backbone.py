"""The shared backbone as a Hydra target for ComFe's training configs.

``hydra_overlay/model/networks/canonical.yaml`` names :func:`build_for_hydra`
where ComFe's own configs load DINOv2 from torch.hub. The returned module maps
images to ``(B, N, D)`` patch tokens, which is what ComFe's training loop
expects from its backbone.
"""
from __future__ import annotations

from .._common.backbone import BackboneAsTokens, load_frozen_backbone


def build_for_hydra(arch: str = "dinov2", model_type: str = "base_reg", weights_dir: str = "",
                    weights: str = "", img_size: int = 224) -> BackboneAsTokens:
    section = {"arch": arch, "model_type": model_type, "weights_dir": weights_dir, "weights": weights}
    return BackboneAsTokens(load_frozen_backbone(section, img_size))
