"""ComFe adapter.

    ComFe                                        adapter
    -----                                        -------
    head.cluster_class, (K, D)                   proto_layer.prototypes
    image-level class probabilities              logits (background class dropped)
    frozen backbone patch tokens                 pre-feature maps (B, D, H, W)
    patch scores of the class prototypes         feature maps (B, K, H, W)
    their maximum over patches                   final features (B, K)
    hardened head.cluster_class_oh               class_weight_matrix(), (classes, K)

ComFe has two kinds of learned vectors: per-image queries in the hidden space
of its transformer decoder, and the class prototypes ``cluster_class`` in the
feature space of the backbone. The adapter exposes the class prototypes; they
are compared with patches by cosine similarity. ``K`` counts the prototypes of
the real classes followed by those of ComFe's extra background class.

``unit_space`` chooses what ``ret_pre_feat_maps`` returns:

* ``backbone`` (default): the frozen patch tokens, the space the class
  prototypes live in;
* ``deployed``: the per-patch class-prototype scores ComFe classifies from.
  The units are then the channels of that map, and ``proto_layer`` is ``None``.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import torch
from torch import Tensor, nn

from .._common.adapter_base import EvalAdapter, ProtoLayerView
from .._common.backbone import grid_side
from .build import activate_upstream, build_comfe

UNIT_SPACES = ("backbone", "deployed")


def head_kwargs_of(hyper_parameters) -> dict:
    """``ComFeHead`` arguments stored in the hyperparameters of a Lightning checkpoint.

    Lightning pickles the head factory, a ``functools.partial`` of ``ComFeHead``
    (or, depending on the version, the Hydra config it was made from).
    """
    import functools

    from omegaconf import OmegaConf

    networks = hyper_parameters.get("networks") if hasattr(hyper_parameters, "get") else None
    try:
        factory = networks["base_clustering"]
    except (KeyError, TypeError, IndexError):
        factory = getattr(networks, "base_clustering", None)
    if isinstance(factory, functools.partial):
        raw = dict(factory.keywords)
    elif factory is not None and OmegaConf.is_config(factory):
        raw = dict(OmegaConf.to_container(factory, resolve=True))
    else:
        raw = {}
    plain = {key: OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value
             for key, value in raw.items()}
    return {key: value for key, value in plain.items() if not (key.startswith("_") and key.endswith("_"))}


class _Unavailable:
    """Stands in for a pickled class whose module is not installed."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.state = state


class _TolerantUnpickler(pickle.Unpickler):
    """Unpickler that survives references to modules it cannot import.

    A Lightning checkpoint pickles its hyperparameters, among them the dataset
    class and other objects of the code base that trained the model. Only the
    state dict and the head arguments are read here, so anything else that
    cannot be resolved is replaced by a placeholder.
    """

    def find_class(self, module: str, name: str):
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError):
            return type(name, (_Unavailable,), {"__module__": module})


class _TolerantPickle:
    """The part of the ``pickle`` module interface that ``torch.load`` uses."""

    __name__ = "pickle"
    Unpickler = _TolerantUnpickler
    load = staticmethod(pickle.load)


class ComFeAdapter(EvalAdapter):
    METHOD = "comfe"
    BACKBONE_PREFIX = "backbone.backbone.model."

    def __init__(self, comfe: nn.Module, unit_space: str = "backbone"):
        super().__init__(comfe)
        if unit_space not in UNIT_SPACES:
            raise ValueError(f"unit_space must be one of {UNIT_SPACES}, got {unit_space!r}")
        self.comfe = comfe
        self.unit_space = unit_space
        self.num_classes = int(comfe.num_classes)
        prototypes = comfe.head.cluster_class.data
        if unit_space == "deployed":
            self.proto_layer = None
            self.selection = torch.arange(prototypes.shape[0])
        else:
            self.proto_layer = ProtoLayerView(prototypes, apply_relu=False, similarity_method="cosine")

    @classmethod
    def build(cls, meta: dict) -> nn.Module:
        model = meta.get("model") or {}
        head_kwargs = model.get("comfe_kwargs") or {}
        if not head_kwargs:
            raise KeyError("ComFe needs the head arguments (model.comfe_kwargs) from meta.json, "
                           "config.json or the evaluation config.")
        return build_comfe(backbone=meta.get("backbone"),
                           num_classes=int(model.get("num_classes", head_kwargs.get("num_classes", 0))),
                           head_kwargs=head_kwargs, img_size=int(model.get("img_size", 224)))

    @classmethod
    def read_checkpoint(cls, path: str | Path) -> tuple[dict[str, Tensor], dict]:
        """A ComFe training checkpoint is a Lightning checkpoint; its pickled
        hyperparameters refer to ComFe classes, so the fetched code must be importable."""
        activate_upstream()
        checkpoint = torch.load(path, map_location="cpu", weights_only=False, pickle_module=_TolerantPickle)
        if "state_dict" not in checkpoint:
            return checkpoint, {}
        head_kwargs = head_kwargs_of(checkpoint.get("hyper_parameters") or {})
        extra = {"model": {"comfe_kwargs": head_kwargs}} if head_kwargs else {}
        return checkpoint["state_dict"], extra

    @classmethod
    def from_checkpoint(cls, checkpoint: str | Path, config: dict | None = None, **kwargs) -> "ComFeAdapter":
        kwargs.setdefault("unit_space", ((config or {}).get("model") or {}).get("comfe_unit_space", "backbone"))
        return super().from_checkpoint(checkpoint, config, **kwargs)

    def class_weight_matrix(self) -> Tensor:
        """``(classes, K)``: 1 where a prototype belongs to the class.

        ComFe stores a label-smoothed assignment of its prototypes to
        ``classes + 1`` classes (the last one is the background); this returns
        its arg-max, without the background row.
        """
        soft = self.comfe.head.cluster_class_oh.data                     # (K, classes + 1)
        hard = torch.zeros_like(soft)
        hard[torch.arange(soft.shape[0]), soft.argmax(dim=1)] = 1.0
        return hard.t()[:self.num_classes].float()

    @staticmethod
    def _as_map(patch_scores: Tensor) -> Tensor:
        b, n, k = patch_scores.shape
        side = grid_side(n)
        return patch_scores.transpose(1, 2).reshape(b, k, side, side)

    def forward(self, x: Tensor, *, with_feature_maps: bool = False, with_final_features: bool = False,
                ret_pre_feat_maps: bool = False, **kwargs) -> list[Tensor]:
        tokens = self.comfe.forward(x)[0]
        (image_probs, _, patch_query_probs, _, backbone_map, _, query_proto_probs), _ = \
            self.comfe.head(tokens, None, "val")
        logits = image_probs
        if getattr(self.comfe.head, "background_class", False):
            logits = logits[:, :-1]     # ComFe predicts among the real classes only
        if logits.ndim > 2:
            logits = logits.flatten(2).sum(-1)
        out = [logits]

        deployed = self.unit_space == "deployed"
        if with_feature_maps or with_final_features or (ret_pre_feat_maps and deployed):
            # (B, N, queries) x (B, queries, K): how strongly each patch belongs to each class prototype
            patch_scores = torch.bmm(patch_query_probs, query_proto_probs)
        if ret_pre_feat_maps:
            out.append(self._as_map(patch_scores) if deployed else backbone_map)
        if with_feature_maps:
            out.append(self._as_map(patch_scores))
        if with_final_features:
            out.append(patch_scores.max(dim=1)[0])
        return out


ADAPTER = ComFeAdapter
