"""ProtoPool adapter.

    ProtoPool                                    adapter
    ---------                                    -------
    PrototypeChooser.prototype_vectors (P,D,1,1) proto_layer.prototypes, (P, D)
    conv_features(x)                             pre-feature maps (B, D, H, W)
    similarity of the patch distances            feature maps (B, P, H, W)
    similarity of the minimal distances          final features (B, P)
    hard class-to-pool assignment                class_weight_matrix(), (classes, P)
    last_layer.weight                            grounding_decision_matrix()

The interpretable units are the ``P`` prototypes of the shared pool. Each class
has ``num_descriptive`` slots, and ``proto_presence`` assigns one pool
prototype to every slot; ``class_weight_matrix()[c, p]`` counts the slots of
class ``c`` that hold prototype ``p``.

ProtoPool's own forward pass samples the slot assignment with Gumbel noise even
at test time. The adapter replaces the sample by the assignment it converges
to (a softmax at a very low temperature, practically one-hot), so logits are
deterministic.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .._common.adapter_base import EvalAdapter, ProtoLayerView
from .build import build_protopool

HARD_ASSIGNMENT_SCALE = 1e4


class ProtoPoolAdapter(EvalAdapter):
    METHOD = "protopool"
    BACKBONE_PREFIX = "features.backbone.expanded.dino."

    def __init__(self, chooser: nn.Module):
        super().__init__(chooser)
        self.model = chooser
        self.num_classes = int(chooser.num_classes)
        prototypes = chooser.prototype_vectors.data.view(chooser.prototype_vectors.shape[0], -1)
        self.proto_layer = ProtoLayerView(prototypes, apply_relu=False, similarity_method="l2")

    @classmethod
    def build(cls, meta: dict) -> nn.Module:
        model = meta.get("model") or {}
        return build_protopool(backbone=meta.get("backbone"),
                               num_classes=int(model.get("num_classes", 200)),
                               num_prototypes=int(model.get("num_prototypes", 202)),
                               num_descriptive=int(model.get("num_descriptive", 5)),
                               proto_depth=int(model.get("proto_depth", 128)),
                               use_last_layer=bool(model.get("use_last_layer", True)),
                               prototype_activation_function=model.get("prototype_activation_function", "log"))

    @classmethod
    def learnable_backbone_keys(cls, net: nn.Module) -> set[str]:
        return {cls.BACKBONE_PREFIX + name for name in net.features.backbone.expanded.learnable_param_names}

    def slot_assignment(self) -> Tensor:
        """``(classes, P, slots)``: practically one-hot over the pool for every slot."""
        return torch.softmax(self.model.proto_presence * HARD_ASSIGNMENT_SCALE, dim=1)

    def class_weight_matrix(self) -> Tensor:
        mapping = np.asarray(self.model.get_map_class_to_prototypes())      # (classes, slots) pool indices
        weights = torch.zeros(self.num_classes, int(self.model.num_prototypes),
                              device=self.model.prototype_vectors.device)
        index = torch.as_tensor(mapping, device=weights.device, dtype=torch.long)
        weights.scatter_add_(1, index, torch.ones_like(index, dtype=weights.dtype))
        return weights

    def grounding_decision_matrix(self) -> Tensor | None:
        """ProtoPool's classifier: ``(classes, classes * slots)`` weights on the slot grid."""
        weight = getattr(self.model.last_layer, "weight", None)
        return weight if torch.is_tensor(weight) else None

    def _logits(self, distances: Tensor, min_distances: Tensor) -> Tensor:
        """The head of ``PrototypeChooser.forward`` with the deterministic assignment."""
        model, assignment = self.model, self.slot_assignment()
        avg_distances = F.avg_pool2d(distances, kernel_size=distances.shape[2:]).flatten(1)       # (B, P)
        slot_min = torch.einsum("bp,cpn->bcn", min_distances, assignment)
        slot_avg = torch.einsum("bp,cpn->bcn", avg_distances, assignment)
        focal = model.distance_2_similarity(slot_min) - model.distance_2_similarity(slot_avg)    # (B, classes, slots)
        if model.use_last_layer:
            return model.last_layer(focal.flatten(start_dim=1))
        return focal.sum(dim=-1)

    def forward(self, x: Tensor, *, with_feature_maps: bool = False, with_final_features: bool = False,
                ret_pre_feat_maps: bool = False, **kwargs) -> list[Tensor]:
        model = self.model
        features = model.conv_features(x)                                   # (B, D, H, W)
        distances = model._l2_convolution(features)                         # (B, P, H, W)
        min_distances = -F.max_pool2d(-distances, kernel_size=distances.shape[2:]).flatten(1)    # (B, P)
        out = [self._logits(distances, min_distances)]
        if ret_pre_feat_maps:
            out.append(features)
        if with_feature_maps:
            out.append(model.distance_2_similarity(distances))
        if with_final_features:
            out.append(model.distance_2_similarity(min_distances))
        return out


ADAPTER = ProtoPoolAdapter
