"""Builds ProtoPNet on the shared DINOv2 backbone.

``PPNet`` and everything it does (prototype layer, distances, last layer,
weight initialisation) come from the fetched ProtoPNet code. Its constructor
assumes a CNN, so the model is first constructed around a placeholder that
reports the ViT's width (see ``VGGChannelStub``) and then given the real
feature extractor: DINOv2 with three inserted, trainable blocks (block
expansion, as in the ProtoNonParam paper's ProtoPNet comparison), whose patch
tokens are arranged as a ``(B, 768, 16, 16)`` feature map.
"""
from __future__ import annotations

from torch import nn

from .._common.backbone import BackboneAsCNN, VGGChannelStub
from .._common.upstream import use_upstream
from ..proto_non_param.expanded_backbone import ExpandedBackboneForCNN


def expansion_splits(backbone: dict | None, default: int = 3) -> int:
    """Number of inserted blocks; the baselines are only defined with block expansion."""
    expansion = (backbone or {}).get("block_expansion") or {}
    if not expansion.get("enabled", True):
        raise ValueError("ProtoPNet and ProtoPool are provided with block expansion only "
                         "(backbone.block_expansion.enabled must be true).")
    return int(expansion.get("n_splits", default))


def build_ppnet(*, backbone: dict | None, num_classes: int, prototype_shape=(1000, 128, 1, 1),
                img_size: int = 224, prototype_activation_function: str = "log",
                add_on_layers_type: str = "regular", init_weights: bool = True) -> nn.Module:
    """ProtoPNet with ``prototype_shape[0] / num_classes`` prototypes per class."""
    # The backbone is built first so that the head draws its initial weights
    # from the same point of the random stream as in the paper's runs.
    expanded = ExpandedBackboneForCNN(backbone, n_splits=expansion_splits(backbone))
    features = BackboneAsCNN(expanded)

    use_upstream("protopnet")
    from model import PPNet

    grid = img_size // 14
    ppnet = PPNet(features=VGGChannelStub(expanded.embed_dim), img_size=img_size,
                  prototype_shape=tuple(prototype_shape),
                  # Receptive-field entry of the prototype layer: grid size, jump, field size,
                  # centre of the first field. Only the image crops saved during a push use it.
                  proto_layer_rf_info=[grid, img_size // grid, img_size // grid, 0],
                  num_classes=num_classes, init_weights=init_weights,
                  prototype_activation_function=prototype_activation_function,
                  add_on_layers_type=add_on_layers_type)
    ppnet.features = features
    return ppnet
