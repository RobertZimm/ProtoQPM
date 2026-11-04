"""The four ProtoQPM training stages.

1. ``dense``      train MLP + prototypes + dense linear classifier (cross-entropy)
2. ``qpm``        select ``n_features`` prototypes and assign ``n_per_class`` to every class
3. ``finetune``   train MLP + prototypes under the fixed sparse head
                  (cross-entropy + CoFS + RPL)
4. ``projection`` replace every prototype by its most similar training patch

Every stage writes its result into the run directory and is skipped when that
result already exists, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import csv
import json
import logging
import random
import time
from pathlib import Path

import numpy as np
import schedulefree
import torch
import torch.nn.functional as F
from tqdm import tqdm

from . import losses, qpm
from .config import Config
from .data import TokenDataset, loader, token_datasets
from .model import ProtoQPM

log = logging.getLogger(__name__)

STAGES = ("dense", "qpm", "finetune", "projection")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def build_model(cfg: Config, num_classes: int, in_dim: int) -> ProtoQPM:
    return ProtoQPM(num_classes=num_classes, in_dim=in_dim, hidden_size=cfg.model.hidden_size,
                    embed_dim=cfg.model.embed_dim, n_prototypes=cfg.model.n_prototypes,
                    dropout=cfg.dense.dropout)


@torch.no_grad()
def evaluate(model: ProtoQPM, data: TokenDataset, cfg: Config, device: torch.device) -> float:
    """Top-1 test accuracy in percent."""
    model.eval()
    correct = 0
    for tokens, labels, _ in loader(data, cfg.eval.batch_size, False, cfg.data.num_workers):
        logits = model(tokens.to(device)).logits
        correct += (logits.argmax(1).cpu() == labels).sum().item()
    return 100.0 * correct / len(data)


@torch.no_grad()
def prototype_scores(model: ProtoQPM, data: TokenDataset, cfg: Config, device: torch.device) -> torch.Tensor:
    """Pooled prototype activations ``(n_samples, n_prototypes)`` in dataset order."""
    model.eval()
    out = []
    for tokens, _, _ in tqdm(loader(data, cfg.eval.batch_size, False, cfg.data.num_workers),
                             desc="Prototype scores"):
        out.append(model(tokens.to(device)).scores.cpu())
    return torch.cat(out)


class CSVLog:
    def __init__(self, path: Path):
        self.path = path
        self.rows: list[dict] = []

    def add(self, **row) -> None:
        self.rows.append(row)
        keys = sorted({k for r in self.rows for k in r}, key=lambda k: (k != "epoch", k))
        with open(self.path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.rows)


def train_epochs(model: ProtoQPM, train: TokenDataset, test: TokenDataset, *, epochs: int,
                 batch_size: int, lr: float, weight_decay: float, loss_fn, cfg: Config,
                 device: torch.device, log_path: Path, stage: str) -> float:
    """Train with schedule-free AdamW. Returns the final test accuracy.

    The model is left at the schedule-free *evaluation* point (the averaged
    weights), which is also what gets evaluated and saved.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = schedulefree.AdamWScheduleFree(params, lr=lr, weight_decay=weight_decay)
    csv_log = CSVLog(log_path)
    acc = float("nan")
    for epoch in range(epochs):
        model.train()
        optimizer.train()
        sums, n = {}, 0
        bar = tqdm(loader(train, batch_size, True, cfg.data.num_workers), desc=f"{stage} {epoch + 1}/{epochs}")
        for tokens, labels, _ in bar:
            tokens, labels = tokens.to(device), labels.to(device)
            out = model(tokens)
            terms = loss_fn(model, tokens, labels, out)
            total = sum(terms.values())
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()
            b = labels.shape[0]
            n += b
            terms = {**{k: v.item() for k, v in terms.items()}, "loss": total.item(),
                     "train_acc": 100.0 * (out.logits.argmax(1) == labels).float().mean().item()}
            for k, v in terms.items():
                sums[k] = sums.get(k, 0.0) + v * b
            bar.set_postfix({k: f"{v / n:.3f}" for k, v in sums.items()})
        row = {"epoch": epoch + 1, **{k: v / n for k, v in sums.items()}}
        if epoch % cfg.eval.every_n_epochs == 0 or epoch + 1 == epochs:
            optimizer.eval()
            acc = evaluate(model, test, cfg, device)
            row["test_acc"] = acc
            log.info("[%s] epoch %d/%d  test accuracy %.2f%%", stage, epoch + 1, epochs, acc)
        csv_log.add(**row)
    optimizer.eval()
    model.eval()
    return acc


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------

def stage_dense(cfg: Config, train: TokenDataset, test: TokenDataset, device: torch.device) -> ProtoQPM:
    model = build_model(cfg, len(train.class_names), train.tokens.shape[-1]).to(device)

    def loss_fn(model, tokens, labels, out):
        return {"ce": F.cross_entropy(out.logits, labels)}

    acc = train_epochs(model, train, test, epochs=cfg.dense.epochs, batch_size=cfg.dense.batch_size,
                       lr=cfg.dense.lr, weight_decay=cfg.dense.weight_decay, loss_fn=loss_fn, cfg=cfg,
                       device=device, log_path=cfg.run_dir / "dense_log.csv", stage="dense")
    log.info("Dense model: %.2f%% test accuracy", acc)
    return model


def stage_qpm(cfg: Config, model: ProtoQPM, train: TokenDataset, device: torch.device) -> dict:
    scores = prototype_scores(model, train, cfg, device)
    labels = torch.as_tensor(train.labels)
    mean = scores.mean(0)
    std = scores.std(0, unbiased=False)
    a, r = qpm.qpm_constants(scores, labels, len(train.class_names))
    selection, weight, info = qpm.solve(
        a, r, cfg.qpm.n_features, cfg.qpm.n_per_class, mip_gap=cfg.qpm.mip_gap,
        time_limit=cfg.qpm.time_limit, threads=cfg.qpm.threads, log_file=cfg.run_dir / "gurobi.log")
    return {"selection": torch.as_tensor(selection), "weight": weight.float(),
            "mean": mean[selection], "std": std[selection], "info": info}


def stage_finetune(cfg: Config, model: ProtoQPM, train: TokenDataset, test: TokenDataset,
                   device: torch.device) -> ProtoQPM:
    ft = cfg.finetune

    def loss_fn(model, tokens, labels, out):
        terms = {"ce": F.cross_entropy(out.logits, labels)}
        if ft.cofs_weight > 0:
            terms["cofs"] = ft.cofs_weight * losses.conservation_of_similarity(tokens[:, :-1], out.embeddings)
        if ft.rpl_weight > 0:
            terms["rpl"] = ft.rpl_weight * losses.representative_prototype(
                out.embeddings, model.prototypes, model.selection, ft.rpl_temperature, ft.rpl_worst_k_fraction)
        return terms

    acc = train_epochs(model, train, test, epochs=ft.epochs, batch_size=ft.batch_size, lr=ft.lr,
                       weight_decay=ft.weight_decay, loss_fn=loss_fn, cfg=cfg, device=device,
                       log_path=cfg.run_dir / "finetune_log.csv", stage="finetune")
    log.info("Finetuned QPM model: %.2f%% test accuracy", acc)
    return model


@torch.no_grad()
def stage_projection(cfg: Config, model: ProtoQPM, train: TokenDataset, device: torch.device) -> list[dict]:
    """Replace each prototype by its nearest (cosine) training patch embedding."""
    model.eval()
    protos = torch.nn.functional.normalize(model.prototypes, dim=-1)
    best_sim = torch.full((protos.shape[0],), -float("inf"), device=device)
    best_patch = torch.zeros_like(model.prototypes)
    best_where = torch.zeros(protos.shape[0], 2, dtype=torch.long, device=device)  # (sample, patch)
    for tokens, _, idx in tqdm(loader(train, cfg.projection.batch_size, False, cfg.data.num_workers),
                               desc="Projecting prototypes"):
        emb = model.embed(tokens.to(device))                                # (B, N, E)
        flat = emb.reshape(-1, emb.shape[-1])
        sim = protos @ torch.nn.functional.normalize(flat, dim=-1).t()     # (P, B*N)
        top, arg = sim.max(dim=1)
        better = top > best_sim
        best_sim[better] = top[better]
        best_patch[better] = flat[arg[better]]
        n = emb.shape[1]
        best_where[better, 0] = idx.to(device)[arg[better] // n]
        best_where[better, 1] = arg[better] % n
    model.prototypes.data.copy_(best_patch)
    model.prototypes.requires_grad_(False)
    side = int(round((train.tokens.shape[1] - 1) ** 0.5))  # patch grid is side x side
    selected = set(model.selection.tolist()) if model.selection is not None else None
    info = []
    for p, (sample, patch) in enumerate(best_where.tolist()):
        info.append({
            "prototype": p,
            "selected": selected is None or p in selected,
            "image": train.paths[sample],
            "box": train.boxes[sample] if train.boxes else None,
            "patch_index": patch,
            "patch_row": patch // side,
            "patch_col": patch % side,
            "cosine_similarity": best_sim[p].item(),
        })
    return info


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def save_checkpoint(path: Path, model: ProtoQPM, cfg: Config, train: TokenDataset, **extra) -> None:
    torch.save({
        "format": "protoqpm-1",
        "config": cfg.to_dict(),
        "class_names": train.class_names,
        "in_dim": int(train.tokens.shape[-1]),
        "state_dict": model.state_dict(),
        **extra,
    }, path)


def load_checkpoint(path: str | Path, map_location="cpu") -> tuple[ProtoQPM, dict]:
    """Rebuild a model from any ProtoQPM checkpoint (dense, finetuned or final)."""
    from .config import from_dict
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    cfg = from_dict(ckpt["config"])
    model = build_model(cfg, len(ckpt["class_names"]), ckpt["in_dim"])
    state = ckpt["state_dict"]
    if "classifier.selection" in state:
        model.make_sparse(state["classifier.selection"], state["classifier.weight"],
                          state["classifier.mean"], state["classifier.std"])
    model.load_state_dict(state)
    if ckpt.get("projected"):
        model.prototypes.requires_grad_(False)
    model.eval()
    return model, ckpt


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run(cfg: Config, stages: tuple[str, ...] = STAGES, force: bool = False) -> dict:
    """Run (or resume) the ProtoQPM pipeline; returns the final results dict."""
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise ValueError(f"Unknown stages {sorted(unknown)}; choose from {STAGES}")
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.yaml")
    seed_everything(cfg.experiment.seed, cfg.experiment.deterministic)
    device = resolve_device(cfg.experiment.device)
    log.info("Run directory: %s (device %s)", run_dir, device)

    train, test = token_datasets(cfg, device)
    results_path = run_dir / "results.json"
    results = json.loads(results_path.read_text()) if results_path.is_file() and not force else {}

    def save_results():
        results_path.write_text(json.dumps(results, indent=2))

    paths = {s: run_dir / f"{s}.pt" for s in ("dense", "qpm", "finetune")}
    paths["projection"] = run_dir / "model.pt"

    def todo(stage: str) -> bool:
        return stage in stages and (force or not paths[stage].is_file())

    def need(stage: str) -> None:
        if not paths[stage].is_file():
            raise FileNotFoundError(f"Stage '{stage}' has not been run yet ({paths[stage]} missing).")

    # 1. dense
    if todo("dense"):
        t = time.time()
        model = stage_dense(cfg, train, test, device)
        results["dense_test_acc"] = evaluate(model, test, cfg, device)
        results["dense_minutes"] = (time.time() - t) / 60
        save_checkpoint(paths["dense"], model, cfg, train)
        save_results()

    # 2. QPM selection
    if todo("qpm"):
        need("dense")
        model, _ = load_checkpoint(paths["dense"])
        sol = stage_qpm(cfg, model.to(device), train, device)
        torch.save(sol, paths["qpm"])
        results["qpm"] = sol["info"]
        save_results()

    # 3. finetune
    if todo("finetune"):
        need("dense")
        need("qpm")
        model, _ = load_checkpoint(paths["dense"])
        sol = torch.load(paths["qpm"], weights_only=False)
        model.make_sparse(sol["selection"], sol["weight"], sol["mean"], sol["std"])
        model = model.to(device)
        seed_everything(cfg.experiment.seed + 1, cfg.experiment.deterministic)
        t = time.time()
        model = stage_finetune(cfg, model, train, test, device)
        results["finetune_test_acc"] = evaluate(model, test, cfg, device)
        results["finetune_minutes"] = (time.time() - t) / 60
        save_checkpoint(paths["finetune"], model, cfg, train)
        save_results()

    # 4. projection -> final model.pt
    if todo("projection"):
        need("finetune")
        model, _ = load_checkpoint(paths["finetune"])
        model = model.to(device)
        if cfg.projection.enabled:
            info = stage_projection(cfg, model, train, device)
            (run_dir / "prototypes.json").write_text(json.dumps(info, indent=2))
        else:
            info = None
        acc = evaluate(model, test, cfg, device)
        results["final_test_acc"] = acc
        results["projected"] = cfg.projection.enabled
        save_checkpoint(paths["projection"], model, cfg, train, projected=cfg.projection.enabled,
                        prototypes=info)
        save_results()
        log.info("Final model: %.2f%% test accuracy -> %s", acc, paths["projection"])
    return results
