"""Finetuning losses."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _cosine_self_similarity(x: torch.Tensor) -> torch.Tensor:
    x = F.normalize(x.reshape(-1, x.shape[-1]), dim=-1)
    return x @ x.t()


def conservation_of_similarity(frozen_patches: torch.Tensor, embeddings: torch.Tensor) -> torch.Tensor:
    """CoFS: keep the patch-to-patch cosine similarity structure of the frozen
    backbone. Mean absolute difference over all pairs of patches in the batch.

    frozen_patches: (B, N, D) backbone patch tokens; embeddings: (B, N, E).
    """
    diff = (_cosine_self_similarity(embeddings) - _cosine_self_similarity(frozen_patches)).abs()
    n = diff.shape[0]
    return diff.triu(diagonal=1).sum() / (n * (n - 1) / 2)


def representative_prototype(embeddings: torch.Tensor, prototypes: torch.Tensor,
                             selection: torch.Tensor | None, temperature: float = 0.3,
                             worst_k_fraction: float = 0.1, similarity_fn=None) -> torch.Tensor:
    """RPL: pull the (selected) prototypes towards their closest patch in the batch.

    The closeness of a prototype is a soft maximum (``τ·logsumexp(sim/τ)``) of
    its similarity over all patches (cosine, or ``similarity_fn(patches, prototypes)
    -> (M, K)``, the model's ``proto_similarity_method``); the loss is minus the mean over the
    ``worst_k_fraction`` least represented prototypes. Patches are detached, so
    only the prototypes move.
    """
    if selection is not None:
        prototypes = prototypes[selection]
    patches = embeddings.detach().reshape(-1, embeddings.shape[-1])
    if similarity_fn is None:
        sim = F.normalize(prototypes, dim=-1) @ F.normalize(patches, dim=-1).t()  # (K, B*N)
    else:
        sim = similarity_fn(patches, prototypes).t()                            # (K, B*N)
    closeness = temperature * torch.logsumexp(sim / temperature, dim=1)    # (K,)
    k = max(1, math.ceil(closeness.numel() * worst_k_fraction))
    return -torch.topk(closeness, k, largest=False).values.mean()
