"""Training losses: CoFS and prototype grounding (ProtoQPM), feature diversity and L1 (DINO-QPM)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _cosine_self_similarity(x: torch.Tensor) -> torch.Tensor:
    x = F.normalize(x.reshape(-1, x.shape[-1]), dim=-1)
    return x @ x.t()


def conservation_of_similarity(frozen_patches: torch.Tensor, embeddings: torch.Tensor,
                               pair_fraction: float = 1.0) -> torch.Tensor:
    """Conservation of Feature Similarity, L_CoFS = 1/|Π| Σ_{(i,j)∈Π} |S(F)_ij − S(Z)_ij|.

    Keeps the patch-to-patch cosine similarity structure S(Z) of the frozen
    backbone in the adapter's feature space F. Π is every pair of patches in the
    batch, or a uniform random fraction η = ``pair_fraction`` of them.

    frozen_patches: (B, N, D) backbone patch tokens Z; embeddings: (B, N, E) features F.
    """
    diff = (_cosine_self_similarity(embeddings) - _cosine_self_similarity(frozen_patches)).abs()
    n = diff.shape[0]
    if pair_fraction >= 1.0:
        return diff.triu(diagonal=1).sum() / (n * (n - 1) / 2)
    i, j = torch.triu_indices(n, n, offset=1, device=diff.device)
    m = max(1, math.ceil(pair_fraction * i.numel()))
    pick = torch.randperm(i.numel(), device=diff.device)[:m]
    return diff[i[pick], j[pick]].mean()


def prototype_grounding(embeddings: torch.Tensor, prototypes: torch.Tensor,
                             selection: torch.Tensor | None, temperature: float = 0.3,
                             worst_k_fraction: float = 0.1, similarity_fn=None) -> torch.Tensor:
    """Prototype grounding, L_PG: pull the (selected) prototypes towards their closest patch in the batch.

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


def feature_diversity(maps: torch.Tensor, features: torch.Tensor, logits: torch.Tensor,
                      weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Feature diversity loss of Q-SENN / QPM / DINO-QPM: the features that matter for the
    predicted class should localise on different patches.

    Every map is softmaxed over the patches and scaled by its feature's value relative to
    the sample's largest feature and by the feature's L2-normalised absolute weight for
    the predicted class; the loss is minus the sum over the patches of the maximum over
    the features, averaged over the batch.

    maps: (B, K, N); features: (B, K) the feature vector as the classifier got it;
    logits: (B, C); weight: (C, K) classifier weight.
    """
    relevant = weight.abs()[logits.argmax(dim=1)]                              # (B, K)
    relevant = relevant / (relevant.norm(dim=1) + 1e-5)[:, None]
    scale = features / features.max(dim=1).values.clamp(min=eps)[:, None]
    scaled = torch.softmax(maps, dim=-1) * scale[..., None] * relevant[..., None]
    return -scaled.amax(dim=1).sum() / maps.shape[0]


def l1_feature_maps(maps: torch.Tensor) -> torch.Tensor:
    """Mean absolute value of the feature maps ``(B, K, N)``."""
    return maps.abs().mean()


def l1_feature_vector(features: torch.Tensor, norm_with_max: bool = False, eps: float = 1e-10) -> torch.Tensor:
    """Mean absolute value of the feature vectors ``(B, K)``, optionally after dividing
    each vector by its maximum."""
    if norm_with_max:
        features = features / features.max(dim=1).values.clamp(min=eps)[:, None]
    return features.abs().mean()
