"""QPM prototype selection and class assignment (Gurobi).

Given the dense model's prototype scores on the training set we build

* ``A`` (F, C): correlation of every prototype score with every class label,
* ``R`` (F, F): cosine similarity between the rows of ``A``,

and solve the mixed-integer quadratic program

    max  1000/(n_per_class·C) · Σ_{d,c} A[d,c]·s[d]·W[d,c]  −  z_R(s)
    s.t. Σ s = n_features,  every class uses exactly n_per_class prototypes,
         no two classes use the same set of prototypes,

where ``s`` selects prototypes and ``W`` assigns them to classes. As in the
original QPM, the problem is solved iteratively: first with a loose sparsity
budget, then the per-class budget (``ClassSparsity``) and the uniqueness of the
class assignments (``Deduplication``) are enforced by adding constraints and
re-solving with warm starts. ``z_R`` penalises co-selecting prototype pairs
whose similarity exceeds a clique-derived threshold.
"""
from __future__ import annotations

import logging
import sys
import time
from collections import defaultdict
from pathlib import Path

import gurobipy as gp
import networkx as nx
import numpy as np
import torch
from gurobipy import GRB
from networkx.algorithms.approximation import ramsey

log = logging.getLogger(__name__)

_OBJ_SCALE = 1000


# ---------------------------------------------------------------------------
# QPM constants
# ---------------------------------------------------------------------------

def feature_class_correlation(features: torch.Tensor, labels: torch.Tensor, n_classes: int) -> torch.Tensor:
    """Pearson correlation of every feature with every one-hot class indicator, (F, C)."""
    x = features.double()
    y = labels.long()
    n = x.shape[0]
    mean_x = x.mean(0)
    std_x = torch.sqrt(torch.clamp(x.var(0, unbiased=False), min=1e-10))
    p = torch.bincount(y, minlength=n_classes).double() / n
    class_sum = torch.zeros(x.shape[1], n_classes, dtype=x.dtype).index_add_(1, y, x.t())
    numerator = class_sum / n - mean_x[:, None] * p[None, :]
    denominator = std_x[:, None] * torch.sqrt(torch.clamp(p * (1 - p), min=1e-10))[None, :]
    return (numerator / torch.clamp(denominator, min=1e-10)).float()


def qpm_constants(features: torch.Tensor, labels: torch.Tensor, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    a = feature_class_correlation(features, labels, n_classes)
    a = a / a.abs().max()
    a_norm = torch.nn.functional.normalize(a, dim=1, eps=1e-8)
    r = a_norm @ a_norm.t()
    r = r / r.abs().max()
    return a.numpy(), r.numpy()


# ---------------------------------------------------------------------------
# Clique heuristics for the z_R term
# ---------------------------------------------------------------------------

def _disallowed_pairs(r: np.ndarray, threshold: float) -> dict[int, np.ndarray]:
    """``{i: [j > i with R[i, j] >= threshold]}``."""
    r = r.copy()
    np.fill_diagonal(r, 0)
    rows, cols = np.nonzero(r >= threshold)
    out = {}
    for i in np.unique(rows):
        js = cols[rows == i]
        js = js[js > i]
        if len(js):
            out[int(i)] = js
    return out


def _large_clique_size(graph: nx.Graph, check_size: int) -> int:
    """Pattabiraman et al. (2015) clique-size heuristic with early stop."""
    degrees = graph.degree

    def grow(candidates, size, best):
        while candidates:
            u = max(candidates, key=degrees)
            candidates.remove(u)
            candidates &= {v for v in graph[u] if degrees[v] >= best}
            size += 1
        return max(best, size)

    best = 0
    for u in (u for u in graph if degrees[u] >= check_size):
        best = grow({v for v in graph[u] if degrees[v] >= check_size}, 1, best)
        if best >= check_size:
            return best
    return best


def _deep_recursion(fn, *args, nodes: int):
    """Run ``fn(*args)`` in a thread with a large stack and a raised recursion limit.

    networkx's ``ramsey_R2`` recurses about once per node (several Python frames
    each), which exceeds Python's default limit of 1000 for a few hundred prototypes.
    """
    import threading

    result: dict = {}

    def target():
        try:
            result["value"] = fn(*args)
        except BaseException as e:  # re-raised in the caller
            result["error"] = e

    old_limit, old_stack = sys.getrecursionlimit(), threading.stack_size()
    sys.setrecursionlimit(max(old_limit, 10_000, 20 * nodes + 1_000))
    try:
        threading.stack_size(512 * 1024 * 1024)
        worker = threading.Thread(target=target)
        worker.start()
        worker.join()
    except (RuntimeError, ValueError, MemoryError):
        # no room for a large thread stack (strict ulimit): main thread, raised limit only
        result.clear()
        target()
    finally:
        threading.stack_size(old_stack)
        sys.setrecursionlimit(old_limit)
    if "error" in result:
        raise result["error"]
    return result["value"]


def _approx_max_clique(graph: nx.Graph, target: int) -> set:
    """Boppana & Halldórsson (1992) via independent sets of the complement, early stop."""
    return _deep_recursion(_approx_max_clique_impl, graph, target, nodes=graph.number_of_nodes())


def _approx_max_clique_impl(graph: nx.Graph, target: int) -> set:
    complement = nx.complement(graph)
    clique, iset = ramsey.ramsey_R2(complement)
    isets = [iset]
    while complement:
        complement.remove_nodes_from(clique)
        clique, iset = ramsey.ramsey_R2(complement)
        if iset:
            isets.append(iset)
        if len(max(isets, key=len)) >= target:
            break
    return max(isets, key=len)


def find_threshold(r: np.ndarray, target: int, steps: int = 100) -> tuple[float, set]:
    """Highest similarity threshold whose 'dissimilar enough' graph still holds
    a clique of ``target`` prototypes; returns ``(threshold, clique)``."""
    desired_edges = r.shape[0] ** 2 * (target - 2) / (target - 1)
    sym = r + r.T
    values = np.sort(sym.flatten())
    distance = desired_edges - (len(values) - np.count_nonzero(sym))
    step = distance / steps
    start = int(np.floor(desired_edges))
    threshold, chosen, last_sum, last_mat, last_graph = None, steps - 1, 0, None, None
    for i in range(steps):
        t = values[start - int(i * step)]
        adj = sym < t
        np.fill_diagonal(adj, False)
        if adj.sum() == last_sum:
            continue
        last_sum = adj.sum()
        if last_graph is None:
            graph = nx.from_numpy_array(adj)
        else:
            graph = last_graph
            graph.remove_edges_from(np.argwhere(adj != last_mat))
        size = _large_clique_size(graph, target)
        if size < target:
            if i == 0:
                chosen, threshold = 0, t
            else:
                chosen = i - 1
            break
        threshold = t
        last_graph, last_mat = graph, adj
        if size == target:
            chosen = i
            break
    for i in range(steps):
        idx = min(max(start - int((chosen - i) * step), 0), len(values) - 1)
        t = values[idx]
        adj = sym < t
        np.fill_diagonal(adj, False)
        clique = _approx_max_clique(nx.from_numpy_array(adj), target)
        if len(clique) >= target:
            return float(t), clique
    raise RuntimeError("Could not find a large enough clique of dissimilar prototypes.")


# ---------------------------------------------------------------------------
# Iterative refinement
# ---------------------------------------------------------------------------

def _read_solution(w: gp.MVar, s: gp.MVar):
    edges = torch.tensor(np.isclose(w.X, 1.0), dtype=torch.bool)
    selected = np.nonzero(np.isclose(s.X, 1.0))[0]
    return edges, selected, edges[selected]


def _nonzero_set(t: torch.Tensor) -> set:
    return {tuple(e.tolist()) for e in torch.nonzero(t)}


class _State:
    """Tracks the selected prototypes across refinement rounds."""

    def __init__(self, selected):
        self.relevant = selected
        self.last_selected = selected
        self.last_changed = 1
        self.prev_nonzeros = None

    def pre_optimize(self, edges, s):
        self.prev_nonzeros = _nonzero_set(edges * s.X)

    def update(self, s, edges):
        selected = np.nonzero(np.isclose(s.X, 1.0))[0]
        self.relevant = np.array(sorted(set(self.relevant) | set(selected)))
        self.last_changed = len(_nonzero_set(edges * s.X) - self.prev_nonzeros)
        self.last_selected = selected


def _start_solution(sub, w, selected):
    full = np.zeros_like(w.X)
    full[selected] = sub
    return full


class _Constraint:
    rerun_on_feature_change = False

    def __init__(self, state: _State, model: gp.Model, parameter):
        self.state, self.model, self.parameter = state, model, parameter
        self.prev_constraints = []

    def get_start_solution(self, sel_edges, a, w, last_one):
        sub = self.compute_start(sel_edges, a[self.state.last_selected]) if self.next_iter() else sel_edges
        return _start_solution(sub, w, self.state.last_selected) if last_one else sub


class ClassSparsity(_Constraint):
    """Every class must use at least ``parameter`` prototypes."""

    def __init__(self, state, model, parameter):
        super().__init__(state, model, parameter)
        self.classes = set()

    def check(self, sel_edges, selected):
        per_class = sel_edges.sum(dim=0)
        problematic = np.where(per_class < self.parameter)[0]
        self.missing = (self.parameter - per_class[problematic]).sum()
        self.current = set(problematic.tolist())
        self.classes |= self.current

    def next_iter(self):
        return self.missing > 0

    def add(self, existing, next_start, w, s):
        for c in self.prev_constraints:
            self.model.remove(c)
        feats = self.state.relevant
        self.prev_constraints = [
            self.model.addConstr(existing[feats, c].sum() >= self.parameter, f"min_sparsity_{c}")
            for c in self.classes]

    def compute_start(self, sel_edges, a_sel):
        k = self.parameter
        if int(sel_edges.sum() / sel_edges.shape[1]) == k:
            out = torch.zeros_like(sel_edges)
            for c in range(sel_edges.shape[1]):
                out[np.argsort(-a_sel[:, c])[:k], c] = 1
            return out
        out = sel_edges.clone()
        per_class = sel_edges.sum(dim=0)
        too_many = np.arange(len(per_class))[(per_class > k).numpy()]
        candidates = _SmallestK(self.missing)
        for c in too_many:
            rows = np.nonzero(sel_edges[:, c])[:, 0]
            values = a_sel[rows, c]
            for i in np.argsort(values)[:-k]:
                candidates.add(values[i], (c, rows[i]))
        for c, row in candidates.items():
            out[row, c] = 0
        for c in self.current:
            order = np.argsort(-a_sel[:, c])[:k]
            i = 0
            while out[:, c].sum() < k:
                if out[order[i], c] == 0:
                    out[order[i], c] = 1
                i += 1
        return out


class _SmallestK:
    """Keep the ``k`` smallest (value, item) pairs; deterministic tie-breaking."""

    def __init__(self, k):
        self.k, self.values, self.inserts = k, {}, 0

    def add(self, value, item):
        value = float(value)
        while value in self.values:
            self.inserts += 1
            value += 1e-10 * self.inserts
        if len(self.values) < self.k:
            self.values[value] = item
        else:
            largest = max(self.values)
            if largest > value:
                del self.values[largest]
                self.values[value] = item

    def items(self):
        return [self.values[v] for v in sorted(self.values)]


def _duplicates(sel_edges):
    pairs, classes = [], set()
    for i in range(sel_edges.shape[1]):
        for j in range(i + 1, sel_edges.shape[1]):
            if (sel_edges[:, i] == sel_edges[:, j]).all():
                pairs.append((i, j))
                classes |= {i, j}
    return pairs, classes


class Deduplication(_Constraint):
    """No two classes may be assigned the identical set of prototypes."""

    rerun_on_feature_change = True

    def __init__(self, state, model, parameter=True):
        super().__init__(state, model, parameter)
        self.prev_dups = {}

    def check(self, sel_edges, selected):
        self.duplicates, self.classes = _duplicates(sel_edges)

    def next_iter(self):
        return len(self.classes) > 0

    def add(self, existing, next_start, w, s):
        full = dict(self.prev_dups)
        for c1, c2 in self.duplicates:
            entries = np.union1d(np.nonzero(next_start[:, c1]), np.nonzero(next_start[:, c2]))
            if (c1, c2) in self.prev_dups:
                entries = np.union1d(entries, self.prev_dups[c1, c2])
            full[c1, c2] = entries
        for c in self.prev_constraints:
            self.model.remove(c)
        counts = defaultdict(int)
        for feats in full.values():
            counts[tuple(sorted(feats))] += 1
        constraints = []
        for c1, c2 in set(self.duplicates) | set(self.prev_dups):
            feats = full[c1, c2]
            if counts[tuple(sorted(feats))] > 2 ** len(feats):   # cannot all differ on these rows
                feats = self.state.relevant
            diff = self.model.addMVar(len(feats), lb=-1, vtype=GRB.INTEGER, name="diff")
            u = self.model.addVar(vtype=GRB.INTEGER, name="u")
            constraints += [
                self.model.addConstr(diff == existing[feats, c1] - existing[feats, c2]),
                self.model.addConstr(u == gp.norm(diff, 1)),
                self.model.addConstr(u >= 1, name=f"dedup_{c1}_{c2}"),
            ]
        self.prev_constraints, self.prev_dups = constraints, full

    def compute_start(self, sel_edges, a_sel):
        return _swap_deduplicate(sel_edges.clone(), torch.as_tensor(a_sel))


def _swap_deduplicate(edges: torch.Tensor, sim: torch.Tensor) -> torch.Tensor:
    """Greedy warm start: resolve duplicate classes by cheapest single swaps."""
    remaining, _ = _duplicates(edges)
    idx = 0
    while remaining:
        dist = torch.cdist(edges.t().float(), edges.t().float(), p=1)
        dist.fill_diagonal_(float("inf"))
        if idx >= len(remaining):
            return edges
        c1, c2 = remaining[idx]
        best, best_cost = None, torch.max(sim) + 1
        for c in (c1, c2):
            current = edges[:, c] * sim[:, c]
            unassigned = sim[:, c] * ~edges[:, c]
            for remove in torch.nonzero(current).squeeze(-1):
                candidates = torch.nonzero(~edges[:, c]).squeeze(-1).numpy()
                while True:
                    j = int(torch.argmax(unassigned[candidates]))
                    feature = int(candidates[j])
                    candidates = np.delete(candidates, j)
                    line = edges[:, c].clone()
                    line[feature], line[remove] = True, False
                    near = np.nonzero((dist[c] == 2).numpy())[0]
                    if not any((line == edges[:, k]).all() for k in near):
                        break
                cost = current[remove] - unassigned[feature]
                if cost <= best_cost:
                    best, best_cost = (c, feature, int(remove)), cost
        idx += 1
        if best is None:
            continue
        c, feature, remove = best
        edges[remove, c], edges[feature, c] = False, True
        idx = 0
        remaining, _ = _duplicates(edges)
    return edges


def _refine(model, constraints, w, s, existing, a, edges, selected, sel_edges):
    satisfied = []
    for active in constraints:
        total = satisfied + [active]
        active.check(sel_edges, selected)
        done = False
        while not done:
            while any(c.next_iter() for c in total):
                next_start = sel_edges.clone()
                for i, c in enumerate(total):
                    next_start = c.get_start_solution(next_start, a, w, last_one=i == len(total) - 1)
                for c in total:
                    c.add(existing, next_start, w, s)
                w.start = next_start
                start_s = np.zeros_like(s.X)
                start_s[selected] = 1
                s.start = start_s
                active.state.pre_optimize(edges, s)
                model.optimize()
                edges, selected, sel_edges = _read_solution(w, s)
                active.state.update(s, edges)
                for c in total:
                    c.check(sel_edges, selected)
            if active.state.last_changed == 0 or not active.rerun_on_feature_change:
                done = True
            else:
                for c in total:
                    c.add(existing, sel_edges, w, s)
                active.state.pre_optimize(edges, s)
                model.optimize()
                edges, selected, sel_edges = _read_solution(w, s)
                active.state.update(s, edges)
                for c in total:
                    c.check(sel_edges, selected)
        satisfied.append(active)
    return selected, sel_edges


# ---------------------------------------------------------------------------
# Solver entry point
# ---------------------------------------------------------------------------

def solve(a: np.ndarray, r: np.ndarray, n_features: int, n_per_class: int, mip_gap: float = 5e-3,
          time_limit: float = 10800.0, threads: int = 0, log_file: str | Path | None = None):
    """Solve the QPM program.

    Returns ``(selection, weight, info)``: the sorted indices of the selected
    prototypes (``n_features``,), the boolean assignment ``(n_classes,
    n_features)`` with exactly ``n_per_class`` ones per row, and solver stats.
    """
    start = time.perf_counter()
    n_orig, n_classes = a.shape
    if n_features > n_orig:
        raise ValueError(f"qpm.n_features={n_features} exceeds the number of prototypes ({n_orig}).")
    model = gp.Model("protoqpm")
    model.setParam("TimeLimit", time_limit)
    model.setParam("MIPGap", mip_gap)
    if threads:
        model.setParam("Threads", threads)
    if log_file is not None:
        model.setParam("LogFile", str(log_file))

    w = model.addMVar((n_orig, n_classes), vtype=GRB.BINARY, name="assignment")
    s = model.addMVar((n_orig, 1), vtype=GRB.BINARY, name="selection")
    existing = model.addMVar((n_orig, n_classes), vtype=GRB.BINARY, name="edges")
    model.addConstr(existing == w * s)
    model.addConstr(s.sum() == n_features)
    model.addConstr(existing.sum() <= n_classes * n_per_class)
    model.addConstrs(existing[:, c].sum() >= 1 for c in range(n_classes))

    objective = _OBJ_SCALE / (n_per_class * n_classes) * (existing * a).sum()

    r = r.copy()
    np.fill_diagonal(r, 0)
    threshold, clique = find_threshold(r, n_features)
    s_start = np.zeros(s.shape)
    s_start[list(clique)[:n_features]] = 1
    s.start = s_start
    scaled = r - r[r != 0].min()
    scaled = scaled / scaled.max()
    for i, js in _disallowed_pairs(r, threshold).items():
        objective -= (s[i, 0] * s[js, 0] * scaled[i, js]).sum()

    model.setObjective(objective, GRB.MAXIMIZE)
    model.optimize()
    initial_objective = model.ObjVal

    edges, selected, sel_edges = _read_solution(w, s)
    state = _State(selected)
    constraints = [ClassSparsity(state, model, n_per_class), Deduplication(state, model)]
    selected, sel_edges = _refine(model, constraints, w, s, existing, a, edges, selected, sel_edges)

    assert len(selected) == n_features
    assert int(sel_edges.sum()) == n_per_class * n_classes
    assert not _duplicates(sel_edges)[0]
    info = {
        "runtime_s": time.perf_counter() - start,
        "initial_objective": initial_objective,
        "final_objective": model.ObjVal,
        "mip_gap": model.MIPGap,
        "similarity_threshold": threshold,
        "assignment_objective": float((sel_edges.numpy() * a[selected]).sum()),
    }
    return np.asarray(selected, dtype=np.int64), sel_edges.t().contiguous(), info
