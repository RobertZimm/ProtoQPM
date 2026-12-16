"""The ProtoQPM head that sits on top of the frozen backbone tokens.

Five blocks, each set by the ``model`` config section (names as in the paper
where it names them):

    tokens (B, N+1, D)
      --[Adapter]-------- n_layers x (Linear [-> BatchNorm] -> activation) --> patch embeddings (B, N, E)
      --[Similarity]----- proto_similarity_method to n_prototypes prototypes [-> ReLU]  --> maps (B, P, N)
      --[Focus]---------- feature_maps_focus (above_mean_mask | center_relu | none)    --> maps (B, P, N)
      --[Pooling]-------- pooling_type (max | avg | smooth_max) over patches          --> scores (B, P)
      --[Classifier]----- dense linear, then the QPM sparse binary assignment          --> logits (B, C)

``E`` is ``model.n_features`` (``D`` when ``n_layers = 0``). The classifier is a
dense linear layer after the first stage and, after the QPM selection, a
sparse binary layer over the selected prototypes on (optionally) standardised
scores.

With ``model.use_prototypes = false`` the head has no prototypes (the DINO-QPM
and linear-probe baselines). The channels of the adapter output take the place
of the prototypes:

    tokens (B, N+1, D)
      --[Adapter]-------- as above, on all N+1 tokens       --> patch embeddings (B, N, E) = maps (B, E, N)
      --[Feature vector]- feature_vector: patch_mean (mean over the patches)
                          | global_token (the adapted global token)                   --> scores (B, E)
      --[Classifier]----- as above
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "leaky_relu": nn.LeakyReLU, "tanh": nn.Tanh,
               "sigmoid": nn.Sigmoid}
SIMILARITIES = ("cosine", "log_l2", "rbf")
FOCI = ("above_mean_mask", "center_relu", "none")
POOLINGS = ("max", "avg", "smooth_max")
SMOOTH_MAX_INIT = {"max": 10.0, "avg": 0.1, "close_to_avg": 1.0, "soft_max": 20.0, "very_soft": 0.01}
PROTO_INITS = ("standard", "normal")
FEATURE_VECTORS = ("patch_mean", "global_token")


class TokenBatchNorm(nn.Module):
    """BatchNorm1d over the channel axis of ``(B, L, C)`` token tensors."""

    def __init__(self, channels: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------

def build_adapter(in_dim: int, n_layers: int = 2, hidden_size: int = 2048, n_features: int = 512,
                  use_batch_norm: bool = True, activation: str = "gelu") -> tuple[nn.Module, int]:
    """``n_layers`` x (Linear [-> BatchNorm] -> activation); returns ``(module, out_dim)``.

    Layer widths: ``in_dim -> hidden_size -> ... -> hidden_size -> n_features``
    (one layer: ``in_dim -> n_features``; zero layers: identity, ``out_dim = in_dim``).
    """
    if activation not in ACTIVATIONS:
        raise ValueError(f"model.activation must be one of {sorted(ACTIVATIONS)}, got {activation!r}")
    if n_layers < 0:
        raise ValueError("model.n_layers must be >= 0")
    layers: list[nn.Module] = []
    width = in_dim
    for i in range(n_layers):
        out = n_features if i == n_layers - 1 else hidden_size
        layers.append(nn.Linear(width, out))
        if use_batch_norm:
            layers.append(TokenBatchNorm(out))
        layers.append(ACTIVATIONS[activation]())
        width = out
    return nn.Sequential(*layers), width


def similarity(embeddings: torch.Tensor, prototypes: torch.Tensor, method: str = "cosine",
               rbf_gamma: float = 1e-3, eps: float = 1e-8) -> torch.Tensor:
    """Raw prototype-patch similarity: ``(..., E)`` x ``(P, E)`` -> ``(..., P)``.

    * ``cosine``: cosine similarity, in [-1, 1]
    * ``log_l2``: ``log((d² + 1) / (d² + eps))`` of the Euclidean distance ``d`` (ProtoPNet)
    * ``rbf``:    ``exp(-proto_rbf_gamma · d²)``
    """
    if method == "cosine":
        return F.normalize(embeddings, dim=-1) @ F.normalize(prototypes, dim=-1).t()
    if method not in ("log_l2", "rbf"):
        raise ValueError(f"model.proto_similarity_method must be one of {SIMILARITIES}, got {method!r}")
    d2 = ((embeddings.pow(2).sum(-1, keepdim=True) - 2 * embeddings @ prototypes.t()
           + prototypes.pow(2).sum(-1)).clamp(min=0))
    if method == "log_l2":
        return torch.log((d2 + 1) / (d2 + eps))
    return torch.exp(-rbf_gamma * d2)


def apply_focus(maps: torch.Tensor, focus: str = "above_mean_mask") -> torch.Tensor:
    """Per-(sample, prototype) suppression of below-mean activations over the patches.

    * ``above_mean_mask``: ``x · 1[x > mean]`` (peaks keep their value)
    * ``center_relu``:     ``max(x - mean, 0)`` (peaks shifted down by the mean)
    * ``none``:            unchanged
    """
    if focus == "none":
        return maps
    mean = maps.mean(dim=-1, keepdim=True)
    if focus == "above_mean_mask":
        return maps * (maps > mean).to(maps.dtype)
    if focus == "center_relu":
        return (maps - mean).clamp(min=0)
    raise ValueError(f"model.feature_maps_focus must be one of {FOCI}, got {focus!r}")


class Pooling(nn.Module):
    """``(B, P, N)`` maps -> ``(B, P)`` scores: max, mean, or a learnable smooth max.

    ``smooth_max`` is the Boltzmann operator ``Σ x·e^{αx} / Σ e^{αx}`` with one
    learnable ``α`` per prototype, initialised by ``init_method``
    (α → ∞: max, α → 0: mean).
    """

    def __init__(self, pooling_type: str = "max", n_prototypes: int = 512, init_method: str = "max"):
        super().__init__()
        if pooling_type not in POOLINGS:
            raise ValueError(f"model.pooling_type must be one of {POOLINGS}, got {pooling_type!r}")
        self.pooling_type = pooling_type
        if pooling_type == "smooth_max":
            if init_method not in SMOOTH_MAX_INIT:
                raise ValueError(f"model.init_method must be one of {sorted(SMOOTH_MAX_INIT)}, got {init_method!r}")
            self.alpha = nn.Parameter(torch.full((n_prototypes,), SMOOTH_MAX_INIT[init_method]))

    def forward(self, maps: torch.Tensor) -> torch.Tensor:
        if self.pooling_type == "max":
            return maps.max(dim=-1).values
        if self.pooling_type == "avg":
            return maps.mean(dim=-1)
        weights = torch.softmax(self.alpha.view(1, -1, 1) * maps, dim=-1)
        return (maps * weights).sum(dim=-1)


class SparseClassifier(nn.Module):
    """QPM head: binary class-prototype assignment on (standardised) prototype scores."""

    def __init__(self, selection: torch.Tensor, weight: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.register_buffer("selection", torch.as_tensor(selection, dtype=torch.long))
        self.register_buffer("weight", torch.as_tensor(weight, dtype=torch.float32))  # (C, K) in {0, 1}
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))      # (K,)
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))        # (K,)

    def standardise(self, scores: torch.Tensor) -> torch.Tensor:
        return (scores[:, self.selection] - self.mean) / torch.clamp(self.std, min=1e-6)

    def forward(self, scores: torch.Tensor) -> torch.Tensor:
        return self.standardise(scores) @ self.weight.t()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

@dataclass
class Output:
    logits: torch.Tensor          # (B, C)
    scores: torch.Tensor          # (B, P) pooled prototype activations
    maps: torch.Tensor            # (B, P, N) prototype activation maps (after activation and focus)
    embeddings: torch.Tensor      # (B, N, E) patch embeddings
    head_input: torch.Tensor      # (B, P) the scores as the classifier got them (after the dense-stage dropout)
    # without prototypes (model.use_prototypes = false): P = E, scores = the feature vector,
    # maps = the patch embeddings as (B, E, N)


class ProtoQPM(nn.Module):
    def __init__(self, num_classes: int, in_dim: int = 768, n_layers: int = 2, hidden_size: int = 2048,
                 n_features: int = 512, use_batch_norm: bool = True, activation: str = "gelu",
                 n_prototypes: int = 512, proto_init_strat: str = "standard",
                 proto_similarity_method: str = "cosine", proto_rbf_gamma: float = 1e-3,
                 apply_relu: bool = True, feature_maps_focus: str = "above_mean_mask",
                 pooling_type: str = "max", init_method: str = "max", dropout: float = 0.2,
                 use_prototypes: bool = True, feature_vector: str = "patch_mean"):
        super().__init__()
        if proto_similarity_method not in SIMILARITIES:
            raise ValueError(f"model.proto_similarity_method must be one of {SIMILARITIES}, "
                             f"got {proto_similarity_method!r}")
        if feature_maps_focus not in FOCI:
            raise ValueError(f"model.feature_maps_focus must be one of {FOCI}, got {feature_maps_focus!r}")
        if feature_vector not in FEATURE_VECTORS:
            raise ValueError(f"model.feature_vector must be one of {FEATURE_VECTORS}, got {feature_vector!r}")
        self.mlp, embed_dim = build_adapter(in_dim, n_layers, hidden_size, n_features, use_batch_norm, activation)
        self.use_prototypes = use_prototypes
        self.feature_vector = feature_vector
        if use_prototypes:
            self.prototypes = nn.Parameter(torch.empty(n_prototypes, embed_dim))
            if proto_init_strat == "standard":
                nn.init.kaiming_uniform_(self.prototypes)
            elif proto_init_strat == "normal":
                nn.init.normal_(self.prototypes, mean=0.0, std=1.0)
            else:
                raise ValueError(f"model.proto_init_strat must be one of {PROTO_INITS}, got {proto_init_strat!r}")
            self.pooling = Pooling(pooling_type, n_prototypes, init_method)
        else:  # the adapter channels are the features the classifier (and the QPM) works on
            self.register_parameter("prototypes", None)
            n_prototypes = embed_dim
        self.similarity_method = proto_similarity_method
        self.rbf_gamma = proto_rbf_gamma
        self.apply_relu = apply_relu
        self.focus = feature_maps_focus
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
        device = self.classifier.weight.device
        self.classifier = SparseClassifier(selection, weight, mean, std).to(device)
        self.dropout = nn.Identity()

    # -- forward ------------------------------------------------------------
    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        """Patch embeddings ``(B, N, E)``. Only the N patch tokens are used: the global
        token (last position) is dropped before the adapter, so it does not enter
        its BatchNorm statistics either. (Without prototypes all tokens pass the
        adapter, see :meth:`features`.)"""
        if not self.use_prototypes:
            return self.mlp(tokens)[:, :-1]
        return self.mlp(tokens[:, :-1])

    def features(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Prototype-free head: patch embeddings ``(B, N, E)`` and the feature vector ``(B, E)``.

        All N+1 tokens pass the adapter (as in DINO-QPM, so the global token is part
        of the BatchNorm statistics in training); the feature vector is the mean of
        the adapted patch tokens (``patch_mean``) or the adapted global token
        (``global_token``)."""
        x = self.mlp(tokens)
        embeddings = x[:, :-1]
        return embeddings, (x[:, -1] if self.feature_vector == "global_token" else embeddings.mean(dim=1))

    def raw_similarity(self, embeddings: torch.Tensor, prototypes: torch.Tensor | None = None) -> torch.Tensor:
        """Similarity of every patch embedding to every prototype, ``(..., P)``, before ReLU/focus."""
        return similarity(embeddings, self.prototypes if prototypes is None else prototypes,
                          self.similarity_method, self.rbf_gamma)

    def prototype_maps(self, embeddings: torch.Tensor) -> torch.Tensor:
        maps = self.raw_similarity(embeddings).transpose(1, 2)  # (B, P, N)
        if self.apply_relu:
            maps = F.relu(maps)
        return apply_focus(maps, self.focus)

    def forward(self, tokens: torch.Tensor) -> Output:
        if self.use_prototypes:
            embeddings = self.embed(tokens)
            maps = self.prototype_maps(embeddings)
            scores = self.pooling(maps)
        else:
            embeddings, scores = self.features(tokens)
            maps = embeddings.transpose(1, 2)
        head_input = self.dropout(scores)
        logits = self.classifier(head_input)
        return Output(logits=logits, scores=scores, maps=maps, embeddings=embeddings, head_input=head_input)
