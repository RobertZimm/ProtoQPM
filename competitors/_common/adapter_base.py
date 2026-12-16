"""The interface every baseline presents to evaluation code.

An adapter wraps the model object of the third-party code and exposes

* ``forward(x, ...)`` on normalised images, returning ``[logits, ...]``;
* ``proto_layer.prototypes``: the ``(K, D)`` prototype vectors, or ``None`` when
  the units are feature channels;
* ``class_weight_matrix()``: the ``(classes, K)`` class-to-prototype weights;
* ``num_classes``.

The same class loads a model from a training run (``checkpoint.pth`` and
``meta.json``) and from a released checkpoint, which stores every tensor
except the frozen backbone weights (see ``competitors/export.py``).
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

import torch
from torch import Tensor, nn


class ProtoLayerView(nn.Module):
    """Prototype vectors of a model in one common ``(K, D)`` layout.

    The tensor shares storage with the wrapped model's own prototype tensor, so
    changes to the model show up here. ``similarity_method`` names the measure
    the model compares patches with (``cosine`` or ``l2``); ``apply_relu`` tells
    whether its prototype activations are rectified.
    """

    def __init__(self, prototypes: Tensor, apply_relu: bool = False, similarity_method: str = "cosine"):
        super().__init__()
        if prototypes.ndim != 2:
            raise ValueError(f"Expected (K, D) prototypes, got shape {tuple(prototypes.shape)}")
        self.register_buffer("prototypes", prototypes, persistent=False)
        self.apply_relu = bool(apply_relu)
        self.similarity_method = similarity_method


def read_meta(checkpoint: str | Path) -> dict:
    """``meta.json`` written next to a training checkpoint (``{}`` if absent)."""
    path = Path(checkpoint).parent / "meta.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def merge_meta(config: dict | None, meta: dict | None) -> dict:
    """Config sections overlaid by ``meta.json``: what the run recorded wins."""
    config, meta = config or {}, meta or {}
    merged = {key: value for key, value in config.items() if key not in ("backbone", "model")}
    merged.update({key: value for key, value in meta.items() if key not in ("backbone", "model")})
    for section in ("backbone", "model"):
        merged[section] = {**(config.get(section) or {}), **(meta.get(section) or {})}
    return merged


class EvalAdapter(nn.Module, ABC):
    """Base class of the four baseline adapters."""

    METHOD: str = ""
    # State-dict prefix of the DINOv2 ViT inside the wrapped model.
    BACKBONE_PREFIX: str = ""

    proto_layer: ProtoLayerView | None
    selection: Tensor | None
    num_classes: int

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net                       # the third-party model
        self.proto_layer = None
        self.selection = None
        self.num_classes = 0

    # ---- construction ------------------------------------------------------

    @classmethod
    @abstractmethod
    def build(cls, meta: dict) -> nn.Module:
        """The third-party model for ``meta`` (``backbone`` and ``model`` sections),
        with the public backbone weights loaded and an untrained head."""

    @classmethod
    def read_checkpoint(cls, path: str | Path) -> tuple[dict[str, Tensor], dict]:
        """``(state dict, extra meta)`` of a training checkpoint of this method."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        return state, {}

    @classmethod
    def from_checkpoint(cls, checkpoint: str | Path, config: dict | None = None, **kwargs) -> "EvalAdapter":
        """Load ``checkpoint.pth`` of a training run (with its ``meta.json``)."""
        state, extra = cls.read_checkpoint(checkpoint)
        meta = merge_meta(merge_meta(config, extra), read_meta(checkpoint))
        net = cls.build(meta)
        net.load_state_dict(state, strict=True)
        return cls(net, **kwargs)

    @classmethod
    def learnable_backbone_keys(cls, net: nn.Module) -> set[str]:
        """Backbone tensors that training changed (the appended expansion blocks)."""
        return set()

    @classmethod
    def frozen_backbone_keys(cls, net: nn.Module) -> list[str]:
        """State-dict keys that hold unchanged public backbone weights."""
        learnable = cls.learnable_backbone_keys(net)
        return [key for key in net.state_dict() if key.startswith(cls.BACKBONE_PREFIX) and key not in learnable]

    # ---- what metrics read ---------------------------------------------------

    def class_weight_matrix(self) -> Tensor | None:
        """``(num_classes, K)`` weights between classes and the units that
        ``forward(..., with_final_features=True)`` returns, or ``None``."""
        return None

    def grounding_decision_matrix(self) -> Tensor | None:
        """A second ``(num_classes, K')`` matrix for models whose classifier
        differs from their class-to-prototype assignment (ProtoPool)."""
        return None

    @abstractmethod
    def forward(self, x: Tensor, *, with_feature_maps: bool = False, with_final_features: bool = False,
                ret_pre_feat_maps: bool = False, **kwargs) -> list[Tensor]:
        """``[logits, ...]``; the optional entries follow in this order when requested:

        * ``ret_pre_feat_maps``: ``(B, D, H, W)`` features the prototypes are compared with
        * ``with_feature_maps``: ``(B, K, H, W)`` activation map of every prototype
        * ``with_final_features``: ``(B, K)`` pooled prototype activations
        """


def adapter_class(method: str) -> type[EvalAdapter]:
    """The adapter class of a baseline (``competitors.<method>.adapter.ADAPTER``)."""
    import importlib

    from .upstream import check_name
    return importlib.import_module(f"competitors.{check_name(method)}.adapter").ADAPTER
