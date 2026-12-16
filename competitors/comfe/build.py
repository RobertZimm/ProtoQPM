"""Builds ComFe on the shared frozen DINOv2 backbone.

``ComFe`` (a Lightning module) and its head ``ComFeHead`` come from the fetched
ComFe code. That code creates its networks through Hydra; this factory supplies
the two it needs directly: the frozen backbone from ``protoqpm.backbone``,
presented as a patch-token extractor, and the head built from the keyword
arguments recorded with a run.
"""
from __future__ import annotations

import importlib.util
import inspect
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

from torch import nn

from .._common.backbone import BackboneAsTokens, load_frozen_backbone
from .._common.upstream import use_upstream


def activate_upstream() -> None:
    """Make the fetched ComFe package (``goo``) importable."""
    use_upstream("comfe")
    _provide_xformers_placeholder()


def _provide_xformers_placeholder() -> None:
    """Let ComFe import without the optional ``xformers`` package.

    ``ComFeHead`` imports xformers at module level but only uses it with
    ``use_xformers=True``; the paper's runs use PyTorch's own transformer
    decoder (``use_xformers: false``).
    """
    if "xformers" in sys.modules or importlib.util.find_spec("xformers") is not None:
        return

    class _Unavailable:
        def __init__(self, *args, **kwargs):
            raise ImportError("xformers is not installed; set use_xformers: false or install it.")

    package, factory = ModuleType("xformers"), ModuleType("xformers.factory")
    model_factory = ModuleType("xformers.factory.model_factory")
    model_factory.xFormer = model_factory.xFormerConfig = _Unavailable
    package.factory, factory.model_factory = factory, model_factory
    package.__path__, factory.__path__ = [], []
    sys.modules.update({"xformers": package, "xformers.factory": factory,
                        "xformers.factory.model_factory": model_factory})


def build_comfe(*, backbone: dict | None, num_classes: int, head_kwargs: dict[str, Any],
                img_size: int = 224) -> nn.Module:
    """ComFe for inference: frozen backbone plus a head built from ``head_kwargs``.

    ``head_kwargs`` are the arguments of ``ComFeHead`` (numbers of prototypes,
    temperatures, transformer size, ...; see ``configs/training/cub.yaml``).
    Loss, optimizer and scheduler are left out: training goes through the
    fetched code's own entry point (``train.py``), not through this factory.
    """
    activate_upstream()
    from goo.methods.interpretable.comfe import ComFe
    from goo.networks.clustering.comfe_head import ComFeHead

    tokens = BackboneAsTokens(load_frozen_backbone(backbone, img_size))
    dim = int(tokens.backbone.model.embed_dim)
    kwargs = {**head_kwargs, "num_classes": num_classes, "backbone_dim": dim}
    kwargs.setdefault("transformer_input_dim", dim)
    accepted = set(inspect.signature(ComFeHead.__init__).parameters) - {"self", "kwargs"}
    head = ComFeHead(**{key: value for key, value in kwargs.items() if key in accepted})

    networks = SimpleNamespace(backbone=lambda: tokens, base_clustering=lambda: head)
    return ComFe(num_classes=num_classes, networks=networks, loss=None, optimizer=None, scheduler=None,
                 scheduler_lightning=None, parameter_groups=None)
