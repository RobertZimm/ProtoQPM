"""Prototype baselines of the ProtoQPM paper on the frozen DINOv2 backbone.

This package holds only our own glue: adapters, build factories, training
wrappers and configs for ProtoPNet, ProtoPool, ComFe and ProtoNonParam. The
methods themselves are third-party code that is *not* part of this repository;
``python -m competitors.fetch_upstream`` clones each one at a pinned commit
into ``competitors/<name>/upstream/``. See ``docs/competitors.md``.
"""
from ._common.upstream import METHODS

__all__ = ["METHODS"]
