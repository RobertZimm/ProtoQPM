"""ProtoNonParam adapter.

    ProtoNonParam                              adapter
    -------------                              -------
    PNP.prototypes, (C + 1, K, D) buffer       proto_layer.prototypes, (C * K + K, D)
    PNP(x)["class_logits"]                     logits
    PNP(x)["patch_prototype_logits"]           feature maps, background class dropped
    PNP(x)["image_prototype_logits"]           final features, background class dropped
    backbone(x) patch tokens                   pre-feature maps

Each class owns ``K`` prototypes and one extra row of ``K`` prototypes models
the background. Similarities are cosine similarities to the patch tokens of the
block-expanded backbone.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from .._common.adapter_base import EvalAdapter, ProtoLayerView
from .._common.backbone import grid_side, tokens_to_map
from .build import build_pnp


class ProtoNonParamAdapter(EvalAdapter):
    METHOD = "proto_non_param"
    BACKBONE_PREFIX = "backbone.dino."

    def __init__(self, pnp: nn.Module):
        super().__init__(pnp)
        self.pnp = pnp
        self.num_classes = int(pnp.n_classes)
        self.proto_layer = ProtoLayerView(pnp.prototypes.data.reshape(-1, pnp.dim), apply_relu=False,
                                          similarity_method="cosine")

    @classmethod
    def build(cls, meta: dict) -> nn.Module:
        model, backbone = meta.get("model") or {}, meta.get("backbone") or {}
        expansion = backbone.get("block_expansion") or {}
        return build_pnp(backbone=backbone,
                         num_classes=int(model.get("num_classes", 200)),
                         n_prototypes=int(model.get("n_prototypes", 5)),
                         gamma=float(model.get("gamma", 0.999)),
                         temperature=float(model.get("temperature", 0.2)),
                         sa_init=float(model.get("sa_init", 0.5)),
                         n_splits=int(expansion.get("n_splits", 1)))

    @classmethod
    def learnable_backbone_keys(cls, net: nn.Module) -> set[str]:
        return {cls.BACKBONE_PREFIX + name for name in net.backbone.learnable_param_names}

    def class_weight_matrix(self) -> Tensor:
        """``(classes, classes * K)``: every class weights its own ``K`` prototypes.

        The weights are those of the model's score aggregation (a softmax over
        the ``K`` prototypes of a class, scaled by ``K``), placed on the block of
        that class; the units are the foreground prototypes in the order of
        ``forward(..., with_final_features=True)``.
        """
        weights = self.pnp.classifier.weights                       # (classes, K)
        weights = torch.softmax(weights, dim=-1) * weights.shape[1]
        n_classes, k = weights.shape
        matrix = torch.zeros(n_classes, n_classes * k, dtype=weights.dtype, device=weights.device)
        rows = torch.arange(n_classes).unsqueeze(1)
        matrix[rows, torch.arange(n_classes * k).reshape(n_classes, k)] = weights
        return matrix

    def forward(self, x: Tensor, *, with_feature_maps: bool = False, with_final_features: bool = False,
                ret_pre_feat_maps: bool = False, **kwargs) -> list[Tensor]:
        outputs = self.pnp(x, labels=None)
        out = [outputs["class_logits"]]
        if ret_pre_feat_maps:
            out.append(tokens_to_map(self.pnp.backbone(x)[0]))
        if with_feature_maps:
            maps = outputs["patch_prototype_logits"]                # (B, N, C + 1, K)
            b, n, c, k = maps.shape
            side = grid_side(n)
            maps = maps[:, :, :-1, :].reshape(b, n, (c - 1) * k)
            out.append(maps.transpose(1, 2).reshape(b, (c - 1) * k, side, side))
        if with_final_features:
            pooled = outputs["image_prototype_logits"]              # (B, C + 1, K)
            out.append(pooled[:, :-1, :].reshape(pooled.shape[0], -1))
        return out


ADAPTER = ProtoNonParamAdapter
