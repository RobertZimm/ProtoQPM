"""Builds ProtoPool on the shared DINOv2 backbone.

``PrototypeChooser`` (the pool of prototypes, the class-to-prototype assignment
``proto_presence``, distances and the last layer) comes from the fetched
ProtoPool code. Its constructor builds one of the CNNs it knows by name, so a
placeholder reporting the ViT's width is registered under a name of its own for
the duration of the call (see ``VGGChannelStub``); afterwards the model gets
the real feature extractor, the block-expanded DINOv2 that ProtoPNet uses too.
"""
from __future__ import annotations

from torch import nn

from .._common.backbone import BackboneAsCNN, VGGChannelStub
from .._common.upstream import use_upstream
from ..proto_non_param.expanded_backbone import ExpandedBackboneForCNN
from ..protopnet.build import expansion_splits

_ARCH = "protoqpm_backbone"


def build_protopool(*, backbone: dict | None, num_classes: int, num_prototypes: int = 202,
                    num_descriptive: int = 5, proto_depth: int = 128, use_last_layer: bool = True,
                    prototype_activation_function: str = "log") -> nn.Module:
    """ProtoPool with a shared pool of ``num_prototypes`` and ``num_descriptive`` slots per class."""
    expanded = ExpandedBackboneForCNN(backbone, n_splits=expansion_splits(backbone))
    features = BackboneAsCNN(expanded)

    use_upstream("protopool")
    import model as protopool_model

    registry = protopool_model.base_architecture_to_features
    registry[_ARCH] = lambda pretrained=True: VGGChannelStub(expanded.embed_dim)
    try:
        chooser = protopool_model.PrototypeChooser(
            num_prototypes=num_prototypes, num_descriptive=num_descriptive, num_classes=num_classes,
            arch=_ARCH, pretrained=True, add_on_layers_type="linear",
            prototype_activation_function=prototype_activation_function, proto_depth=proto_depth,
            use_last_layer=use_last_layer)
    finally:
        del registry[_ARCH]
    chooser.features = features
    return chooser
