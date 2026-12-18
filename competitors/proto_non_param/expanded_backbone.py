"""The block-expanded DINOv2 backbone of ProtoNonParam, on the shared weights.

ProtoNonParam (Zhu et al., CVPR 2025) adapts a frozen DINOv2 by *block
expansion* (arXiv 2404.17245): copies of existing transformer blocks, changed
so that they start as the identity, are inserted into the frozen stack, and
only these new blocks are trained. Following that paper's comparison, the
ProtoPNet and ProtoPool baselines here use the same adaptation with three new
blocks.

The expansion, the ViT settings and the forward pass are those of the fetched
ProtoNonParam code. The only difference is where the pretrained weights come
from: the fetched class downloads ``dinov2_vitb14_reg4_pretrain.pth`` itself,
while this module reads the same public file through ``protoqpm.backbone``, so
all models of the comparison share one weight cache.
"""
from __future__ import annotations

from torch import Tensor, nn

from .._common.backbone import backbone_args, public_state_dict
from .._common.upstream import alias_dinov2, use_upstream

# protoqpm model_type -> architecture name in the ProtoNonParam code
_UPSTREAM_NAME = {"base_reg": "dinov2_vitb14", "small_reg": "dinov2_vits14"}


def build_expanded_backbone(backbone: dict | None, n_splits: int = 1, freeze_norm_layer: bool = True) -> nn.Module:
    """DINOv2 with ``n_splits`` inserted blocks, all parameters frozen.

    The returned module is an instance of the fetched ``DINOv2BackboneExpanded``:

    * ``forward(x) -> (patch tokens, patch tokens before the last block, cls token)``
    * ``forward_features(x)``: the DINOv2 token dictionary
    * ``learnable_param_names`` / ``learnable_parameters()`` / ``set_requires_grad()``:
      the inserted blocks, the only part that is trained
    * ``dino``: the ViT, ``dim``: its width
    """
    args = backbone_args(backbone)
    if args.arch != "dinov2" or args.model_type not in _UPSTREAM_NAME:
        raise ValueError(f"Block expansion is available for dinov2/{sorted(_UPSTREAM_NAME)}, "
                         f"got {args.arch}/{args.model_type}.")
    use_upstream("proto_non_param")
    alias_dinov2()
    from modeling.backbone import MODEL_DICT, DINOv2BackboneExpanded
    from modeling.utils import block_expansion_dino

    class ExpandedDINOv2Backbone(DINOv2BackboneExpanded):
        def __init__(self, state_dict: dict[str, Tensor]):
            nn.Module.__init__(self)    # the parent constructor would download the weights
            expanded, n_blocks, learnable, _ = block_expansion_dino(
                state_dict, n_splits=n_splits, freeze_layer_norm=freeze_norm_layer)
            self.dino = MODEL_DICT[_UPSTREAM_NAME[args.model_type]](depth=n_blocks)
            self.dino.load_state_dict(expanded, strict=True)
            self.learnable_param_names = learnable
            self.dim = self.dino.embed_dim
            self.requires_grad_(False)  # the training wrappers enable the inserted blocks per stage

        def forward_features(self, x: Tensor) -> dict:
            return self.dino.forward_features(x)

    return ExpandedDINOv2Backbone(public_state_dict(backbone))


def draw_plain_backbone_init(backbone: dict | None) -> None:
    """Advance the random generator the way constructing the plain DINOv2 does.

    The paper's ProtoPool runs constructed the plain backbone, to read its
    weights, before the expanded one. A training wrapper that calls this
    between seeding and building its model starts a seed from the same initial
    head weights, and continues with the same data order, augmentation and
    Gumbel noise, as the paper's run with that seed.
    """
    args = backbone_args(backbone)
    use_upstream("proto_non_param")
    alias_dinov2()
    from modeling.backbone import MODEL_DICT
    MODEL_DICT[_UPSTREAM_NAME[args.model_type]](depth=12)


class ExpandedBackboneForCNN(nn.Module):
    """Block-expanded backbone in the form ``BackboneAsCNN`` expects (ProtoPNet, ProtoPool)."""

    def __init__(self, backbone: dict | None, n_splits: int = 3):
        super().__init__()
        self.expanded = build_expanded_backbone(backbone, n_splits=n_splits)
        self.expanded.set_requires_grad()       # only the inserted blocks are trainable
        self.embed_dim = int(self.expanded.dim)

    def forward_features(self, x: Tensor) -> dict:
        return self.expanded.forward_features(x)
