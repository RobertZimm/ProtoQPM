"""The four ProtoQPM training stages.

1. ``dense``      train MLP + prototypes + dense linear classifier (cross-entropy)
2. ``qpm``        select N*_prot prototypes and assign N^c_prot of them to every class (BLDD layer)
3. ``finetune``   train MLP + prototypes under the fixed sparse head
                  (cross-entropy + λ_CoFS·CoFS + λ_PG·prototype grounding)
4. ``projection`` replace every prototype by its most similar training patch

Every stage writes its result into the run directory and is skipped when that
result already exists, so an interrupted run resumes where it stopped. See
:func:`run_paths` for the file layout.

The prototype-free baselines use the same stages: DINO-QPM
(``model.use_prototypes = false``) runs dense, qpm and finetune with the feature
diversity and L1 losses and has no projection; the linear probe
(``qpm.use_qpm = false``) is the dense stage alone.
"""
from __future__ import annotations

import csv
import json
import os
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

STAGES = ("dense", "qpm", "finetune", "projection", "metrics")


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
    m = cfg.model
    return ProtoQPM(num_classes=num_classes, in_dim=in_dim, n_layers=m.n_layers, hidden_size=m.hidden_size,
                    n_features=m.n_features, use_batch_norm=m.use_batch_norm, activation=m.activation,
                    n_prototypes=m.n_prototypes, proto_init_strat=m.proto_init_strat,
                    proto_similarity_method=m.proto_similarity_method, proto_rbf_gamma=m.proto_rbf_gamma,
                    apply_relu=m.apply_relu, feature_maps_focus=m.feature_maps_focus,
                    pooling_type=m.pooling_type, init_method=m.init_method, dropout=cfg.dense.dropout,
                    use_prototypes=m.use_prototypes, feature_vector=m.feature_vector)


def file_ext(cfg: Config) -> str:
    """Model name stem: ``qpm_<N*_prot>_<N^c_prot>_FinetunedModel``."""
    return f"qpm_{cfg.qpm.n_prototypes_selected}_{cfg.qpm.n_prototypes_per_class}_FinetunedModel"


def run_paths(cfg: Config) -> dict[str, Path]:
    """Files of one run::

        <run_dir>/config.yaml
        <run_dir>/Trained_DenseModel.pth, Results_DenseModel.json, training_logs_dense.csv
        <run_dir>/ft/qpm_constants_saved/{A,R,sel,weight,qpm_stats}.pt
        <run_dir>/ft/qpm_sol.json, gurobi.log
        <run_dir>/ft/<file_ext>.pth, Results_<file_ext>.json, training_logs_finetune.csv
        <run_dir>/ft/projection/prototype_info.json
        <run_dir>/ft/projection/models/<file_ext>_knn.pth      <- final model
        <run_dir>/ft/projection/Results_<file_ext>_knn.json
        <run_dir>/metrics.json                                         <- interpretability metrics
    """
    run, ext = cfg.run_dir, file_ext(cfg)
    ft = run / "ft"
    qpm_dir = ft / "qpm_constants_saved"
    proj = ft / "projection"
    return {
        "config": run / "config.yaml",
        "dense": run / "Trained_DenseModel.pth",
        "dense_results": run / "Results_DenseModel.json",
        "dense_log": run / "training_logs_dense.csv",
        "ft_dir": ft,
        "qpm_dir": qpm_dir,
        "qpm": qpm_dir / "weight.pt",          # the qpm stage is done when weight.pt exists
        "qpm_sol": ft / "qpm_sol.json",
        "gurobi_log": ft / "gurobi.log",
        "finetune": ft / f"{ext}.pth",
        "finetune_results": ft / f"Results_{ext}.json",
        "finetune_log": ft / "training_logs_finetune.csv",
        "prototype_info": proj / "prototype_info.json",
        "projection": proj / "models" / f"{ext}_knn.pth",
        "projection_results": proj / f"Results_{ext}_knn.json",
        "metrics": run / "metrics.json",
        "summary": run / "results.json",
    }


def uses_projection(cfg: Config) -> bool:
    """Projection needs the QPM stages and prototypes to project."""
    return cfg.projection.use_projection and cfg.qpm.use_qpm and cfg.model.use_prototypes


def final_stage(cfg: Config) -> str:
    """The stage that writes the model to use: ``projection``, ``finetune`` (no projection,
    or no prototypes) or ``dense`` (``qpm.use_qpm = false``)."""
    if not cfg.qpm.use_qpm:
        return "dense"
    return "projection" if uses_projection(cfg) else "finetune"


def final_model_path(cfg: Config) -> Path:
    """The model to use: the projected one, or the finetuned one without projection
    (the dense one without the QPM stages)."""
    return run_paths(cfg)[final_stage(cfg)]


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

def feature_loss_terms(stage_cfg, model: ProtoQPM, out) -> dict[str, torch.Tensor]:
    """The weighted DINO-QPM losses of a stage (``dense`` or ``finetune`` config section):
    feature diversity and L1 on the feature maps and the feature vector. They act on the
    features the classifier reads: all of them in the dense stage, the selected ones
    under the sparse head. Empty when all weights are 0 (ProtoQPM)."""
    c, terms = stage_cfg, {}
    if c.fdl_weight <= 0 and c.l1_fm_weight <= 0 and c.l1_fv_weight <= 0:
        return terms
    maps, features = out.maps, out.head_input
    if model.selection is not None:
        maps, features = maps[:, model.selection], features[:, model.selection]
    if c.fdl_weight > 0:
        terms["fdl"] = c.fdl_weight * losses.feature_diversity(maps, features, out.logits, model.classifier.weight)
    if c.l1_fm_weight > 0:
        terms["l1_fm"] = c.l1_fm_weight * losses.l1_feature_maps(maps)
    if c.l1_fv_weight > 0:
        terms["l1_fv"] = c.l1_fv_weight * losses.l1_feature_vector(features, c.l1_fv_norm_with_max)
    return terms


def stage_dense(cfg: Config, train: TokenDataset, test: TokenDataset, device: torch.device) -> ProtoQPM:
    model = build_model(cfg, len(train.class_names), train.tokens.shape[-1]).to(device)

    def loss_fn(model, tokens, labels, out):
        return {"ce": F.cross_entropy(out.logits, labels), **feature_loss_terms(cfg.dense, model, out)}

    acc = train_epochs(model, train, test, epochs=cfg.dense.epochs, batch_size=cfg.dense.batch_size,
                       lr=cfg.dense.start_lr, weight_decay=cfg.dense.weight_decay, loss_fn=loss_fn, cfg=cfg,
                       device=device, log_path=run_paths(cfg)["dense_log"], stage="dense")
    log.info("Dense model: %.2f%% test accuracy", acc)
    return model


def stage_qpm(cfg: Config, model: ProtoQPM, train: TokenDataset, device: torch.device) -> dict:
    """Solve the QPM and write ``qpm_constants_saved/{A,R,sel,weight,qpm_stats}.pt``."""
    q, paths = cfg.qpm, run_paths(cfg)
    scores = prototype_scores(model, train, cfg, device)
    labels = torch.as_tensor(train.labels)
    if q.standardise:
        mean, std = scores.mean(0), scores.std(0, unbiased=False)
    else:
        mean, std = torch.zeros(scores.shape[1]), torch.ones(scores.shape[1])
    a, r = qpm.qpm_constants(scores, labels, len(train.class_names))
    paths["qpm_dir"].mkdir(parents=True, exist_ok=True)
    _atomic_save(torch.as_tensor(a), paths["qpm_dir"] / "A.pt")
    _atomic_save(torch.as_tensor(r), paths["qpm_dir"] / "R.pt")
    _atomic_save({"mean": mean, "std": std}, paths["qpm_dir"] / "qpm_stats.pt")
    selection, weight, info = qpm.solve(
        a, r, q.n_prototypes_selected, q.n_prototypes_per_class, mip_gap=q.mip_gap, time_limit=q.time_limit,
        threads=q.gurobi_threads, log_file=paths["gurobi_log"])
    selection = torch.as_tensor(selection)
    _atomic_save(selection, paths["qpm_dir"] / "sel.pt")
    paths["qpm_sol"].write_text(json.dumps(info, indent=2))
    _atomic_save(weight.float(), paths["qpm"])  # written last: marks the stage as done
    return info


def load_qpm_solution(cfg: Config) -> dict:
    """``selection``, ``weight`` and the (selected) normalisation stats of the qpm stage."""
    d = run_paths(cfg)["qpm_dir"]
    selection = torch.load(d / "sel.pt", weights_only=True)
    stats = torch.load(d / "qpm_stats.pt", weights_only=True)
    return {"selection": selection, "weight": torch.load(d / "weight.pt", weights_only=True),
            "mean": stats["mean"][selection], "std": stats["std"][selection]}


def stage_finetune(cfg: Config, model: ProtoQPM, train: TokenDataset, test: TokenDataset,
                   device: torch.device) -> ProtoQPM:
    ft = cfg.finetune
    if ft.pg_weight > 0 and not model.use_prototypes:
        log.info("No prototypes (model.use_prototypes = false): the prototype grounding loss is skipped")

    def loss_fn(model, tokens, labels, out):
        terms = {"ce": F.cross_entropy(out.logits, labels), **feature_loss_terms(ft, model, out)}
        if ft.cofs_weight > 0:
            terms["cofs"] = ft.cofs_weight * losses.conservation_of_similarity(
                tokens[:, :-1], out.embeddings, ft.cofs_pair_fraction)
        if ft.pg_weight > 0 and model.use_prototypes:
            terms["pg"] = ft.pg_weight * losses.prototype_grounding(
                out.embeddings, model.prototypes, model.selection, ft.pg_temperature, ft.pg_worst_k_fraction,
                similarity_fn=model.raw_similarity)
        return terms

    acc = train_epochs(model, train, test, epochs=ft.epochs, batch_size=ft.batch_size, lr=ft.start_lr,
                       weight_decay=ft.weight_decay, loss_fn=loss_fn, cfg=cfg, device=device,
                       log_path=run_paths(cfg)["finetune_log"], stage="finetune")
    log.info("Finetuned QPM model: %.2f%% test accuracy", acc)
    return model


@torch.no_grad()
def stage_projection(cfg: Config, model: ProtoQPM, train: TokenDataset, device: torch.device) -> list[dict]:
    """Replace each prototype by its most similar training patch embedding (kNN, k = 1),
    using the model's ``proto_similarity_method``."""
    model.eval()
    protos = model.prototypes
    best_sim = torch.full((protos.shape[0],), -float("inf"), device=device)
    best_patch = torch.zeros_like(model.prototypes)
    best_where = torch.zeros(protos.shape[0], 2, dtype=torch.long, device=device)  # (sample, patch)
    for tokens, _, idx in tqdm(loader(train, cfg.projection.batch_size, False, cfg.data.num_workers),
                               desc="Projecting prototypes"):
        emb = model.embed(tokens.to(device))                                # (B, N, E)
        flat = emb.reshape(-1, emb.shape[-1])
        sim = model.raw_similarity(flat).t()                               # (P, B*N)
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
            "similarity": best_sim[p].item(),
        })
    return info


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def _atomic_save(obj, path: Path) -> None:
    """torch.save to a temporary file, then rename: a job killed mid-write never
    leaves a truncated file that a resumed run would treat as finished."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(path: Path, model: ProtoQPM, cfg: Config, train: TokenDataset, **extra) -> None:
    """Self-contained checkpoint: config, class names and weights, usable without the run directory."""
    _atomic_save({
        "format": "protoqpm-1",
        "config": cfg.to_dict(),
        "class_names": train.class_names,
        "in_dim": int(train.tokens.shape[-1]),
        "state_dict": model.state_dict(),
        **extra,
    }, path)


def load_checkpoint(path: str | Path, map_location="cpu") -> tuple[ProtoQPM, dict]:
    """Rebuild a model from any ProtoQPM checkpoint (dense, finetuned or final).

    ``path`` is a ``.pth`` or ``.safetensors`` file, or the name of a released
    model (``dinov2_base_reg/cub/200_6/seed_2847391``), which is downloaded on first use."""
    from . import hub
    from .config import from_dict
    path = hub.resolve(path)
    if path.suffix == ".safetensors":
        ckpt = hub.load_safetensors(path, map_location)
    else:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
    cfg = from_dict(ckpt["config"])
    model = build_model(cfg, len(ckpt["class_names"]), ckpt["in_dim"])
    state = ckpt["state_dict"]
    if "classifier.selection" in state:
        model.make_sparse(state["classifier.selection"], state["classifier.weight"],
                          state["classifier.mean"], state["classifier.std"])
    model.load_state_dict(state)
    if ckpt.get("projected") and model.use_prototypes:
        model.prototypes.requires_grad_(False)
    model.eval()
    return model, ckpt


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def run(cfg: Config, stages: tuple[str, ...] = STAGES, force: bool = False) -> dict:
    """Run (or resume) the ProtoQPM pipeline; returns the summary dict (``results.json``)."""
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise ValueError(f"Unknown stages {sorted(unknown)}; choose from {STAGES}")
    paths = run_paths(cfg)
    paths["ft_dir"].mkdir(parents=True, exist_ok=True)
    cfg.save(paths["config"])
    seed_everything(cfg.experiment.seed, cfg.experiment.deterministic)
    device = resolve_device(cfg.experiment.device)
    log.info("Run directory: %s (device %s)", cfg.run_dir, device)

    train, test = token_datasets(cfg, device)
    summary_path = paths["summary"]
    results = json.loads(summary_path.read_text()) if summary_path.is_file() and not force else {}

    def save_results():
        _write_json(summary_path, results)

    def todo(stage: str) -> bool:
        if stage not in stages:
            return False
        if not cfg.qpm.use_qpm:  # only the dense stage; the linear probe also gets its metrics
            if stage != "dense" and (stage != "metrics" or cfg.model.use_prototypes):
                return False
        if not force and paths[stage].is_file():
            log.info("Stage '%s' already done (%s exists), skipping.", stage, paths[stage])
            return False
        return True

    def need(stage: str) -> None:
        if not paths[stage].is_file():
            raise FileNotFoundError(f"Stage '{stage}' has not been run yet ({paths[stage]} missing).")

    # 1. dense
    if todo("dense"):
        t = time.time()
        model = stage_dense(cfg, train, test, device)
        acc, minutes = evaluate(model, test, cfg, device), (time.time() - t) / 60
        save_checkpoint(paths["dense"], model, cfg, train)
        _write_json(paths["dense_results"], {"accuracy": acc, "minutes": minutes})
        results.update(dense_test_acc=acc, dense_minutes=minutes)
        save_results()

    # 2. QPM selection
    if todo("qpm"):
        need("dense")
        model, _ = load_checkpoint(paths["dense"])
        results["qpm"] = stage_qpm(cfg, model.to(device), train, device)
        save_results()

    # 3. finetune
    if todo("finetune"):
        need("dense")
        need("qpm")
        model, _ = load_checkpoint(paths["dense"])
        sol = load_qpm_solution(cfg)
        model.make_sparse(sol["selection"], sol["weight"], sol["mean"], sol["std"])
        model = model.to(device)
        seed_everything(cfg.experiment.seed + 1, cfg.experiment.deterministic)
        t = time.time()
        model = stage_finetune(cfg, model, train, test, device)
        acc, minutes = evaluate(model, test, cfg, device), (time.time() - t) / 60
        save_checkpoint(paths["finetune"], model, cfg, train)
        _write_json(paths["finetune_results"], {"accuracy": acc, "minutes": minutes})
        results.update(finetune_test_acc=acc, finetune_minutes=minutes)
        save_results()

    # 4. projection -> ft/projection/models/<file_ext>_knn.pth
    if uses_projection(cfg) and todo("projection"):
        need("finetune")
        model, _ = load_checkpoint(paths["finetune"])
        model = model.to(device)
        info = stage_projection(cfg, model, train, device)
        _write_json(paths["prototype_info"], info)
        acc = evaluate(model, test, cfg, device)
        paths["projection"].parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(paths["projection"], model, cfg, train, projected=True, prototypes=info)
        _write_json(paths["projection_results"], {"accuracy": acc})
        results["projection_test_acc"] = acc
        save_results()
    # 5. interpretability metrics of the finetuned and the projected model (the dense
    #    model for the linear probe) -> metrics.json
    if todo("metrics"):
        from .evaluate import stage_metrics
        if not cfg.qpm.use_qpm:
            names = ("dense",)
        else:
            names = ("finetune", "projection") if uses_projection(cfg) else ("finetune",)
        models = {}
        for name in names:
            need(name)
            models[name] = load_checkpoint(paths[name])[0]
        values = stage_metrics(cfg, models, train, test, device)
        _write_json(paths["metrics"], values)
        results["metrics"] = values
        save_results()
    if "projection" in stages or not uses_projection(cfg):
        final = final_model_path(cfg)
        if final.is_file():
            results["final_test_acc"] = results.get(f"{final_stage(cfg)}_test_acc")
            results["final_model"] = str(final)
            save_results()
            log.info("Final model: %.2f%% test accuracy -> %s", results["final_test_acc"], final)
    return results
