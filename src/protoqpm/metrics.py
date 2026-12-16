"""Interpretability metrics of the paper, ported from the research evaluation code.

Each metric is a small accumulator (``update`` per batch, ``compute`` at the end)
or a pure function, so the evaluation stage (:mod:`protoqpm.evaluate`) streams
the cached tokens once per split. Values are returned on the scale the research
code stores them (mostly [0, 1]); the paper's tables print them x100.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch


class StreamingLinearCKA:
    """Exact column-centred linear CKA, accumulated batch by batch in O(D^2) memory.

    ``CKA = ||Cxy||_F^2 / (||Cxx||_F ||Cyy||_F)`` with ``C = S - s s^T / n``. The
    per-batch Gram products run in float32, the running sums in float64 (as in the
    research ``StreamingLinearCKA``).
    """

    def __init__(self, d_x: int, d_y: int, device: str | torch.device = "cpu"):
        self.device = device
        self.sxx = torch.zeros(d_x, d_x, dtype=torch.float64, device=device)
        self.syy = torch.zeros(d_y, d_y, dtype=torch.float64, device=device)
        self.sxy = torch.zeros(d_x, d_y, dtype=torch.float64, device=device)
        self.sx = torch.zeros(d_x, dtype=torch.float64, device=device)
        self.sy = torch.zeros(d_y, dtype=torch.float64, device=device)
        self.n = 0

    @torch.no_grad()
    def update(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """Paired rows: ``x`` (b, d_x), ``y`` (b, d_y)."""
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"CKA rows must pair up: {x.shape[0]} vs {y.shape[0]}")
        xf = x.to(self.device, torch.float32)
        yf = y.to(self.device, torch.float32)
        self.sxx += (xf.T @ xf).double()
        self.syy += (yf.T @ yf).double()
        self.sxy += (xf.T @ yf).double()
        self.sx += xf.sum(dim=0).double()
        self.sy += yf.sum(dim=0).double()
        self.n += x.shape[0]

    def compute(self) -> float:
        if self.n < 2:
            return 0.0
        cxx = self.sxx - torch.outer(self.sx, self.sx) / self.n
        cyy = self.syy - torch.outer(self.sy, self.sy) / self.n
        cxy = self.sxy - torch.outer(self.sx, self.sy) / self.n
        num = cxy.pow(2).sum()
        den = cxx.norm() * cyy.norm()
        if den < 1e-10:
            return 1.0 if num < 1e-10 else 0.0
        return (num / den).item()


class ClassIndependence:
    """Class independence (QSENN / QPM): how far each prototype's activation mass
    spreads over the classes instead of sitting on one.

    ``features`` are the pooled scores of the selected prototypes on the train split
    (before the frozen standardisation). Per prototype, the min-shifted activation
    mass per class gives a class focus ``phi`` (columns sum to 1); ``max`` scores
    ``1 - max_c phi`` (the paper's CI), ``entropy`` the normalised entropy of phi.
    Keys: ``class_independence``, ``class_independence_min``,
    ``class_independence_entropy``, ``class_independence_entropy_min``.
    """

    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.class_sums = None
        self.class_counts = torch.zeros(num_classes, dtype=torch.int64)
        self.global_sum = None
        self.count = 0
        self.fmin = None

    def update(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        features, labels = features.detach().float().cpu(), labels.cpu()
        if self.class_sums is None:
            d = features.shape[1]
            self.class_sums = torch.zeros(self.num_classes, d, dtype=torch.float32)
            self.global_sum = torch.zeros(d, dtype=torch.float32)
            self.fmin = features.min(dim=0, keepdim=True)[0]
        else:
            self.fmin = torch.min(self.fmin, features.min(dim=0, keepdim=True)[0])
        for c in range(self.num_classes):
            mask = labels == c
            if mask.any():
                self.class_sums[c] += features[mask].sum(dim=0)
                self.class_counts[c] += int(mask.sum())
        self.global_sum += features.sum(dim=0)
        self.count += features.shape[0]

    def compute(self) -> dict[str, float]:
        if self.count == 0:
            return {}
        mass = self.class_sums - self.fmin * self.class_counts.unsqueeze(1)
        denom = torch.clamp(self.global_sum - self.fmin.squeeze() * self.count, min=1e-8)
        phi = torch.zeros_like(mass)
        for c in range(self.num_classes):
            if self.class_counts[c] > 0:
                phi[c] = mass[c] / denom
        log_c = math.log(self.num_classes) if self.num_classes > 1 else 1.0
        entropy = -(phi * torch.log(phi.clamp(min=1e-12))).sum(dim=0) / log_c
        indep_max = 1.0 - phi.max(dim=0)[0]
        return {"class_independence": indep_max.mean().item(),
                "class_independence_min": indep_max.min().item(),
                "class_independence_entropy": entropy.mean().item(),
                "class_independence_entropy_min": entropy.min().item()}


def cub_class_similarity(cub_root: str | Path) -> np.ndarray:
    """Ground-truth CUB class similarity: cosine of the 312 continuous class-attribute
    vectors (``attributes/class_attribute_labels_continuous.txt``), diagonal zeroed."""
    path = Path(cub_root).expanduser() / "attributes" / "class_attribute_labels_continuous.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Structural grounding needs the CUB attribute file {path}")
    data = np.array([[float(v) for v in line.split(" ")] for line in path.read_text().splitlines()])
    n = data.shape[0]
    sim = np.zeros((n, n))
    for i in range(n):  # same loop as the research code, for bit-identical float64 values
        for j in range(n):
            sim[i, j] = data[i, :] @ data[j, :] / (np.linalg.norm(data[i, :]) * np.linalg.norm(data[j, :]))
    sim[np.eye(n) == 1] = 0
    return sim


def structural_grounding(weight: torch.Tensor, class_sim_gt: np.ndarray, top_k: int = 25) -> float:
    """Structural grounding (QPM): the class similarity implied by the decision layer
    (cosine of the rows of the class x prototype matrix ``weight``) summed over the
    ``top_k`` most similar class pairs of the ground truth, relative to the
    ground-truth similarity of those pairs."""
    w = weight.detach().float().cpu()
    w = w / torch.norm(w, dim=1, keepdim=True)
    sim_model = (w @ w.T).numpy()
    iu = np.triu_indices(sim_model.shape[0], k=1)
    model_flat, gt_flat = sim_model[iu], class_sim_gt[iu]
    top = np.argsort(gt_flat)[::-1][:top_k]
    return float(np.sum(model_flat[top]) / np.sum(gt_flat[top]))


class SpatialDiversity:
    """Spatial diversity SD@k / SID@k (QPM), on the test split.

    Per image, the ``k`` prototypes assigned to its ground-truth class (``weight.topk``)
    and their (ReLU'd, above-mean-masked) maps: ``sid_max@k`` (the paper's SD@k) is
    the fraction of distinct argmax patches, ``sid_avg@k`` (SID@k) the summed
    cross-prototype maximum of the maps softmaxed after division by their mean
    absolute value. Images whose class has fewer than ``k`` prototypes are skipped,
    and a ``k`` above every class's count is dropped.
    """

    def __init__(self, weight: torch.Tensor, ks: tuple[int, ...] = (5, 7, 10)):
        self.weight = weight.detach().to(torch.float32).cpu()
        self.max_ks = torch.count_nonzero(self.weight, dim=1)
        self.ks = [k for k in ks if k <= int(self.max_ks.max())]
        self.sums = {mode: torch.zeros(len(self.ks)) for mode in ("avg", "max")}
        self.counts = torch.zeros(len(self.ks))

    def update(self, maps: torch.Tensor, labels: torch.Tensor) -> None:
        """``maps`` (B, P*, N): maps of the selected prototypes, columns as in ``weight``."""
        flat = maps.detach().float().cpu().reshape(*maps.shape[:2], -1)
        labels = labels.cpu()
        weights, sample_max_ks = self.weight[labels], self.max_ks[labels]
        for i, k in enumerate(self.ks):
            mask = sample_max_ks >= k
            n = int(mask.sum())
            if n == 0:
                break
            self.counts[i] += n
            flat_m = flat[mask]
            topk_idx = weights[mask].topk(k, dim=1)[1]
            sel = flat_m.gather(1, topk_idx.unsqueeze(-1).expand(-1, -1, flat_m.shape[-1]))
            args = sel.argmax(dim=-1).sort(dim=-1)[0]
            n_distinct = (1 + (args[:, 1:] != args[:, :-1]).sum(dim=-1) if k > 1
                          else torch.ones(args.shape[0], dtype=torch.long))
            self.sums["max"][i] += (n_distinct.float() / k).sum()
            soft = torch.softmax(sel / sel.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5), dim=-1)
            self.sums["avg"][i] += (soft.max(dim=1)[0].sum(dim=-1) / k).sum()

    def compute(self) -> dict[str, float]:
        out = {}
        for mode, sums in self.sums.items():
            for i, k in enumerate(self.ks):
                if self.counts[i] > 0:
                    out[f"sid_{mode}@{k}"] = (sums[i] / self.counts[i]).item()
        return out


# --- Simulability ----------------------------------------------------------------

def _split_from_order(order: torch.Tensor, n: int) -> torch.Tensor:
    """``n // 3`` highest, lowest and middle patches of an ascending argsort (unique)."""
    k = n // 3
    total = order.shape[0]
    mid_start = max(0, total // 2 - k // 2)
    mid = order[mid_start:min(total, mid_start + k)]
    return torch.cat([order[-k:], order[:k], mid]).unique()


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    """Spearman correlation with ordinal ranks (no tie averaging), as in the research code."""
    if a.shape[0] < 2:
        return 0.0
    ra = a.argsort().argsort().float()
    rb = b.argsort().argsort().float()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = ra.norm() * rb.norm()
    return (ra @ rb / denom).item() if denom > 0 else 0.0


def grid_index_map(model_hw: tuple[int, int], ref_hw: tuple[int, int]) -> torch.Tensor:
    """Nearest reference-grid patch for every model-grid patch (Python's half-to-even
    ``round``, as the research extractor does), flat indices ``(model_H * model_W,)``."""
    (mh, mw), (rh, rw) = model_hw, ref_hw
    idx = []
    for pos in range(mh * mw):
        h, w = divmod(pos, mw)
        bh = max(0, min(round(h * rh / mh), rh - 1))
        bw = max(0, min(round(w * rw / mw), rw - 1))
        idx.append(bh * rw + bw)
    return torch.tensor(idx, dtype=torch.long)


def reference_rows(tokens: torch.Tensor, model_hw: tuple[int, int]) -> torch.Tensor:
    """``(B, N_ref, D)`` reference patch tokens -> ``(B * H * W, D)`` rows on the model's
    ``H x W`` patch grid (see :func:`grid_index_map`), L2-normalised in fp32, stored as fp16."""
    side = math.isqrt(tokens.shape[1])
    if side * side != tokens.shape[1]:
        raise ValueError(f"Expected a square reference patch grid, got {tokens.shape[1]} patches")
    index = grid_index_map(model_hw, (side, side)).to(tokens.device)
    rows = torch.nn.functional.normalize(tokens[:, index].reshape(-1, tokens.shape[-1]).float(), dim=1)
    return rows.half()


def _simulability_scores(activations, reference: torch.Tensor, n: int) -> dict[str, float]:
    """Mean, min and max of the per-unit scores; ``activations`` yields one ``(M,)`` vector per unit."""
    scores = []
    for act in activations:
        selected = _split_from_order(torch.argsort(act), n)
        ref_k = reference[selected].float()
        act_k = act[selected]
        anchor = ref_k[torch.argmax(act_k)].unsqueeze(0)
        scores.append(spearman(act_k, (ref_k @ anchor.T).squeeze(1)))
    t = torch.tensor(scores, dtype=torch.float32)
    t = t[torch.isfinite(t)]
    if t.numel() == 0:
        t = torch.zeros(1)
    return {"simulability": t.mean().item(), "simulability_min": t.min().item(),
            "simulability_max": t.max().item()}


def simulability(patches: torch.Tensor, prototypes: torch.Tensor, reference: torch.Tensor,
                 bps: int = 100) -> dict[str, float]:
    """Prototype Simulability (the paper's "max, no ReLU" variant at ``bps`` basis points).

    ``patches`` (M, E): adapter embeddings of all train patches; ``prototypes``
    (K, E): the selected prototypes; ``reference`` (M, D): L2-normalised reference
    backbone (DINOv3) tokens of the same patches. Per prototype, its raw cosine
    activation over all M patches is ranked, ``bps / 10000 * M`` patches are taken
    (a third each from the top, bottom and middle), and the Spearman correlation
    between the activations and the reference similarity of those patches to the
    most activating one is the prototype's score. Returns the mean, min and max.
    """
    patches_norm = torch.nn.functional.normalize(patches.float(), dim=1)
    protos_norm = torch.nn.functional.normalize(prototypes.detach().cpu().float(), dim=1)
    n = int(bps / 10000.0 * patches_norm.shape[0])
    return _simulability_scores((patches_norm @ proto for proto in protos_norm), reference, n)


def feature_simulability(patches: torch.Tensor, channels, reference: torch.Tensor,
                         bps: int = 100) -> dict[str, float]:
    """Simulability of a model without prototype vectors (DINO-QPM, the linear probe,
    ComFe's class-prototype scores): the units are the ``channels`` of ``patches``
    (M, E), and a unit's activation on a patch is the raw value of its channel
    (no rectification). Everything else is as in :func:`simulability`.
    """
    n = int(bps / 10000.0 * patches.shape[0])
    return _simulability_scores((patches[:, int(c)].float() for c in channels), reference, n)
