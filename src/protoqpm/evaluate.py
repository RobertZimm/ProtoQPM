"""Stage 5: the paper's interpretability metrics for a trained ProtoQPM model.

For the finetuned and the projected model (see :mod:`protoqpm.metrics`):

* train split: class independence (pooled scores of the selected prototypes),
  LCKA between the backbone patch tokens and the adapter embeddings, and
  Simulability (adapter embeddings vs. an independent DINOv3 reference backbone);
* test split: spatial diversity SD@k / SID@k (maps of the selected prototypes);
* the decision layer: structural grounding (CUB only).

The train split is iterated in order without augmentation, from the token cache.

A prototype-free model gets the same metrics on its features, which take the place
of the prototypes: the selected adapter channels for DINO-QPM, all backbone
dimensions (with the dense decision layer) for the linear probe. A feature's
Simulability activation is the raw value of its channel on a patch.
"""
from __future__ import annotations

import dataclasses
import logging
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Subset
from tqdm import tqdm

from . import metrics
from .config import BackboneConfig, Config
from .data import TokenDataset, build_cache, loader
from .model import ProtoQPM

log = logging.getLogger(__name__)


def reference_config(cfg: Config) -> Config:
    """The config whose token cache holds the reference backbone's tokens: same data
    and preprocessing as the model, backbone swapped for ``metrics.reference_*``."""
    m = cfg.metrics
    backbone = BackboneConfig(arch=m.reference_arch, model_type=m.reference_model_type,
                              weights_dir=cfg.backbone.weights_dir, weights=m.reference_weights)
    return dataclasses.replace(cfg, backbone=backbone)


def reference_dataset(cfg: Config, device: torch.device) -> TokenDataset:
    """Train-split tokens of the reference backbone (extracted and cached on first use)."""
    ref = reference_config(cfg)
    try:
        return TokenDataset(build_cache(ref, True, device))
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Simulability needs the reference backbone {ref.backbone.arch}/{ref.backbone.model_type}: {e}\n"
            "Download its weights (see the README), or set metrics.simulability=false to skip it.") from e


def train_subset(cfg: Config, data: Dataset) -> Dataset:
    """A seeded random subset for train splits above ``metrics.train_subsample`` (ImageNet)."""
    limit = cfg.metrics.train_subsample
    if limit <= 0 or len(data) <= limit:
        return data
    g = torch.Generator().manual_seed(cfg.experiment.seed)
    idx = torch.randperm(len(data), generator=g)[:limit]
    log.info("Metrics on a random subset of %d of %d train images", limit, len(data))
    return Subset(data, idx.tolist())


def _grid(n_patches: int) -> tuple[int, int]:
    side = math.isqrt(n_patches)
    if side * side != n_patches:
        raise ValueError(f"Expected a square patch grid, got {n_patches} patches")
    return side, side


@torch.no_grad()
def evaluate_model(cfg: Config, model: ProtoQPM, train: Dataset, test: Dataset, device: torch.device,
                   reference: Dataset | None = None, class_sim_gt=None) -> dict[str, float]:
    """All metrics for one model. ``reference``: the reference backbone's train tokens
    in the same order as ``train`` (``None`` skips Simulability)."""
    if not model.is_sparse and model.use_prototypes:
        raise ValueError("The metrics need the QPM-sparse (finetuned or projected) model")
    model = model.to(device).eval()
    m = cfg.metrics
    weight = model.classifier.weight.detach().cpu()
    # without a selection (linear probe, dense DINO-QPM model) every feature is a unit
    selection = model.selection.cpu() if model.is_sparse else torch.arange(weight.shape[1])
    num_classes = weight.shape[0]
    results: dict[str, float] = {}

    # -- train split: CI, LCKA (and the embeddings Simulability needs) -------------
    ci = metrics.ClassIndependence(num_classes)
    cka = cka_cos = None
    patches, row = None, 0
    n_images = len(train)
    for tokens, labels, _ in tqdm(loader(train, m.batch_size, False, cfg.data.num_workers),
                                  desc="Metrics (train)"):
        tokens = tokens.to(device)
        out = model(tokens)
        ci.update(out.scores[:, selection.to(device)], labels)
        x = tokens[:, :-1].reshape(-1, tokens.shape[-1])
        y = out.embeddings.reshape(-1, out.embeddings.shape[-1])
        if cka is None:
            cka = metrics.StreamingLinearCKA(x.shape[1], y.shape[1], device)
            if m.cka_cosine:
                cka_cos = metrics.StreamingLinearCKA(x.shape[1], y.shape[1], device)
        cka.update(x, y)
        if cka_cos is not None:
            cka_cos.update(F.normalize(x, dim=1), F.normalize(y, dim=1))
        if reference is not None:
            if patches is None:
                patches = torch.empty(n_images * out.embeddings.shape[1], y.shape[1], dtype=torch.float16)
            patches[row:row + y.shape[0]] = y.half().cpu()
            row += y.shape[0]
    results.update(ci.compute())
    results["linear_cka"] = cka.compute()
    if cka_cos is not None:
        results["cosine_cka"] = cka_cos.compute()

    # -- test split: spatial diversity --------------------------------------------
    sid = metrics.SpatialDiversity(weight, tuple(m.sid_ks))
    for tokens, labels, _ in tqdm(loader(test, m.batch_size, False, cfg.data.num_workers),
                                  desc="Metrics (test)"):
        out = model(tokens.to(device))
        sid.update(out.maps[:, selection.to(device)], labels)
    results.update(sid.compute())

    # -- decision layer: structural grounding --------------------------------------
    if class_sim_gt is not None:
        results["structural_grounding"] = metrics.structural_grounding(weight, class_sim_gt)

    # -- Simulability ----------------------------------------------------------------
    if reference is not None:
        ref = _reference_patches(reference, n_images, _grid(patches.shape[0] // n_images), m.batch_size)
        units = list(dict.fromkeys(selection.tolist()))
        if model.use_prototypes:
            sim = metrics.simulability(patches, model.prototypes.detach()[units], ref, m.simulability_bps)
        else:
            sim = metrics.feature_simulability(patches, units, ref, m.simulability_bps)
        results.update(sim)
    return results


def _reference_patches(reference: Dataset, n_images: int, model_hw: tuple[int, int],
                       batch_size: int) -> torch.Tensor:
    """Reference patch tokens remapped onto the model's patch grid, L2-normalised
    (fp32) and stored as fp16, one row per model patch."""
    out, row = None, 0
    for tokens, _, _ in tqdm(loader(reference, batch_size, False, 0), desc="Reference tokens"):
        rows = metrics.reference_rows(tokens[:, :-1], model_hw)
        if out is None:
            out = torch.empty(n_images * model_hw[0] * model_hw[1], rows.shape[1], dtype=torch.float16)
        out[row:row + rows.shape[0]] = rows
        row += rows.shape[0]
    return out


def class_similarity(cfg: Config):
    """CUB's ground-truth class similarity, or ``None`` for other datasets."""
    if cfg.data.dataset != "cub":
        return None
    from .data import _cub_root
    return metrics.cub_class_similarity(_cub_root(cfg.data.root))


def stage_metrics(cfg: Config, models: dict[str, ProtoQPM], train: TokenDataset, test: TokenDataset,
                  device: torch.device) -> dict[str, dict[str, float]]:
    """Metrics for each named model (``finetune`` and ``projection``; ``dense`` for the linear probe)."""
    reference = reference_dataset(cfg, device) if cfg.metrics.simulability else None
    if reference is not None and len(reference) != len(train):
        raise ValueError(f"Reference cache has {len(reference)} train images, the model cache {len(train)}")
    train_m = train_subset(cfg, train)
    reference_m = train_subset(cfg, reference) if reference is not None else None
    class_sim_gt = class_similarity(cfg)
    out = {}
    for name, model in models.items():
        log.info("[metrics] %s model", name)
        out[name] = evaluate_model(cfg, model, train_m, test, device, reference_m, class_sim_gt)
        log.info("[metrics] %s: %s", name, ", ".join(f"{k}={v:.4f}" for k, v in out[name].items()))
    return out
