"""The ProtoQPM head that sits on top of the frozen backbone tokens.

tokens (B, N+1, D) --MLP--> patch embeddings (B, N, E)
                   --cosine to P prototypes, ReLU--> similarity maps (B, P, N)
                   --keep only above-mean activations--> prototype maps
                   --max over patches--> prototype scores (B, P)
                   --classifier--> logits (B, C)

The classifier is a dense linear layer after the first stage and, after the
QPM selection, a sparse binary layer over the selected prototypes on
standardised scores.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


class TokenBatchNorm(nn.Module):
    """BatchNorm1d over the channel axis of ``(B, L, C)`` token tensors."""

    def __init__(self, channels: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


class SparseClassifier(nn.Module):
    """QPM head: binary class-prototype assignment on standardised prototype scores."""

    def __init__(self, selection: torch.Tensor, weight: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.register_buffer("selection", torch.as_tensor(selection, dtype=torch.long))
        self.register_buffer("weight", torch.as_tensor(weight, dtype=torch.float32))  # (C, K) in {0, 1}
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))      # (K,)
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))        # (K,)

    def forward(self, scores: torch.Tensor) -> torch.Tensor:
        x = (scores[:, self.selection] - self.mean) / torch.clamp(self.std, min=1e-6)
        return x @ self.weight.t()


@dataclass
class Output:
    logits: torch.Tensor          # (B, C)
    scores: torch.Tensor          # (B, P) pooled prototype activations
    maps: torch.Tensor            # (B, P, N) prototype activation maps (after above-mean mask)
    embeddings: torch.Tensor      # (B, N, E) patch embeddings


class ProtoQPM(nn.Module):
    def __init__(self, num_classes: int, in_dim: int = 768, hidden_size: int = 2048,
                 embed_dim: int = 512, n_prototypes: int = 512, dropout: float = 0.2):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_size), TokenBatchNorm(hidden_size), nn.GELU(),
            nn.Linear(hidden_size, embed_dim), TokenBatchNorm(embed_dim), nn.GELU(),
        )
        self.prototypes = nn.Parameter(torch.empty(n_prototypes, embed_dim))
        nn.init.kaiming_uniform_(self.prototypes)
        self.dropout = nn.Dropout(dropout)
        self.classifier: nn.Module = nn.Linear(n_prototypes, num_classes)

    # -- head switching ---------------------------------------------------
    @property
    def is_sparse(self) -> bool:
        return isinstance(self.classifier, SparseClassifier)

    @property
    def selection(self) -> torch.Tensor | None:
        return self.classifier.selection if self.is_sparse else None

    def make_sparse(self, selection, weight, mean, std) -> None:
        """Replace the dense classifier with the fixed QPM assignment."""
        device = self.prototypes.device
        self.classifier = SparseClassifier(selection, weight, mean, std).to(device)
        self.dropout = nn.Identity()

    # -- forward ------------------------------------------------------------
    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        """Patch embeddings ``(B, N, E)``; the CLS token goes through the MLP
        (and its BatchNorm statistics) but is not used afterwards."""
        return self.mlp(tokens)[:, :-1]

    def prototype_maps(self, embeddings: torch.Tensor) -> torch.Tensor:
        sim = torch.einsum("bne,pe->bpn", F.normalize(embeddings, dim=-1), F.normalize(self.prototypes, dim=-1))
        sim = F.relu(sim)
        return sim * (sim > sim.mean(dim=-1, keepdim=True)).to(sim.dtype)

    def forward(self, tokens: torch.Tensor) -> Output:
        embeddings = self.embed(tokens)
        maps = self.prototype_maps(embeddings)
        scores = maps.max(dim=-1).values
        logits = self.classifier(self.dropout(scores))
        return Output(logits=logits, scores=scores, maps=maps, embeddings=embeddings)
