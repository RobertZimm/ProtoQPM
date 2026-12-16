"""ProtoPNet adapter.

    ProtoPNet                                  adapter
    ---------                                  -------
    PPNet.prototype_vectors, (K, D, 1, 1)      proto_layer.prototypes, (K, D)
    PPNet(x) -> (logits, min distances)        logits
    PPNet.push_forward(x): add-on features     pre-feature maps (B, D, H, W)
    similarity of the patch distances          feature maps (B, K, H, W)
    similarity of the minimal distances        final features (B, K)
    PPNet.last_layer.weight                    class_weight_matrix(), (classes, K)

Prototypes live in the 128-dimensional space of ProtoPNet's add-on layers and
are compared with patches by squared L2 distance; every prototype belongs to
one class (``PPNet.prototype_class_identity``).
"""
from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from .._common.adapter_base import EvalAdapter, ProtoLayerView
from .build import build_ppnet


class ProtoPNetAdapter(EvalAdapter):
    METHOD = "protopnet"
    BACKBONE_PREFIX = "features.backbone.expanded.dino."

    def __init__(self, ppnet: nn.Module):
        super().__init__(ppnet)
        self.ppnet = ppnet
        self.num_classes = int(ppnet.num_classes)
        prototypes = ppnet.prototype_vectors.data.view(ppnet.prototype_vectors.shape[0], -1)
        self.proto_layer = ProtoLayerView(prototypes, apply_relu=False, similarity_method="l2")

    @classmethod
    def build(cls, meta: dict) -> nn.Module:
        model = meta.get("model") or {}
        return build_ppnet(backbone=meta.get("backbone"),
                           num_classes=int(model.get("num_classes", 200)),
                           prototype_shape=tuple(model.get("prototype_shape", (1000, 128, 1, 1))),
                           img_size=int(model.get("img_size", 224)),
                           prototype_activation_function=model.get("prototype_activation_function", "log"),
                           add_on_layers_type=model.get("add_on_layers_type", "regular"),
                           init_weights=False)

    @classmethod
    def learnable_backbone_keys(cls, net: nn.Module) -> set[str]:
        return {cls.BACKBONE_PREFIX + name for name in net.features.backbone.expanded.learnable_param_names}

    def class_weight_matrix(self) -> Tensor:
        return self.ppnet.last_layer.weight

    def _min_pool(self, distances: Tensor) -> Tensor:
        pooled = -F.max_pool2d(-distances, kernel_size=(distances.size(2), distances.size(3)))
        return pooled.view(-1, self.ppnet.num_prototypes)

    def forward(self, x: Tensor, *, with_feature_maps: bool = False, with_final_features: bool = False,
                ret_pre_feat_maps: bool = False, **kwargs) -> list[Tensor]:
        if not (with_feature_maps or with_final_features or ret_pre_feat_maps):
            return [self.ppnet(x)[0]]
        features, distances = self.ppnet.push_forward(x)
        similarities = self.ppnet.distance_2_similarity(self._min_pool(distances))
        out = [self.ppnet.last_layer(similarities)]
        if ret_pre_feat_maps:
            out.append(features)
        if with_feature_maps:
            out.append(self.ppnet.distance_2_similarity(distances))
        if with_final_features:
            out.append(similarities)
        return out


ADAPTER = ProtoPNetAdapter
