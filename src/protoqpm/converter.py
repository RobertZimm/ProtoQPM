"""Convert checkpoints in the legacy ProtoQPM format into ProtoQPM checkpoints.

A legacy run stores bare state dicts plus side files::

    <log_dir>/config.yaml                                   resolved Hydra config
    <log_dir>/Trained_DenseModel.pth                        dense model
    <log_dir>/ft/.../qpm_constants_saved/sel.pt, weight.pt  QPM selection and (C, K) assignment
    <log_dir>/ft/.../qpm_<nf>_<npc>_FinetunedModel.pth      finetuned QPM model
    <log_dir>/ft/.../projection/models/<...>_knn.pth        projected (final) model
    <log_dir>/ft/.../projection/prototype_info.json

:func:`convert` takes one of the ``.pth`` files (or a run folder, then the most
advanced model in it is used), finds ``config.yaml`` and ``qpm_constants_saved``
in the parent folders, and writes a
self-contained ProtoQPM checkpoint that ``protoqpm evaluate`` / ``predict`` /
:func:`protoqpm.load_checkpoint` accept.

    protoqpm convert /path/to/run/ft/projection/models/qpm_200_6_FinetunedModel_knn.pth \\
        cub_dinov2.pth --set data.root=/data/CUB_200_2011

An output name ending in ``.safetensors`` writes that format instead of ``.pth``.

Supported are the ProtoQPM head (linear MLP adapter + prototype layer + dense or
QPM classifier) and the two prototype-free baselines trained with the same code:
DINO-QPM (``model.use_prototypes: false``: adapter, mean over the patches, dense
or QPM classifier) and the linear probe (no adapter, one linear layer on the
global token). Anything else is refused with the offending config key.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
import yaml

from .backbone import get_spec
from .config import Config, from_dict, parse_override

log = logging.getLogger(__name__)

# legacy dataset name -> (ProtoQPM data.dataset, number of classes)
LEGACY_DATASETS = {
    "CUB2011": ("cub", 200), "TravelingBirds": ("imagefolder", 200), "ImageNet": ("imagefolder", 1000),
    "StanfordCars": ("imagefolder", 196), "FGVCAircraft": ("imagefolder", 100),
    "Fitzpatrick17k": ("imagefolder", 114), "CIFAR10": ("imagefolder", 10), "CIFAR100": ("imagefolder", 100),
    "Flowers102": ("imagefolder", 102), "Food101": ("imagefolder", 101), "OxfordPets": ("imagefolder", 37),
    "StanfordDogs": ("imagefolder", 120),
}

# legacy dataset name -> data.dataset_stats (datasets not listed used ImageNet statistics)
_LEGACY_STATS = {"CUB2011": "cub2011", "TravelingBirds": "traveling_birds", "StanfordCars": "stanford_cars",
                   "FGVCAircraft": "fgvc_aircraft"}

# legacy config value that must hold for the model to be representable here:
# (section, key): allowed values (missing keys count as the first value)
_REQUIRED = {
    ("model", "proto_method"): ("other",),
    ("model", "arch"): ("linear",),
    ("model", "arch_type"): ("normal",),
    ("model", "residual"): (False,),
    ("model", "scale_feat_vec"): (False,),
    ("model", "relu_after_scaling"): (False,),
    ("model", "relu_after_normalisation"): (False,),
    ("model", "proto_pre_pooling_mode"): (None,),
    ("model", "masking"): (None,),
    ("model", "learn_masking"): (False,),
}

_MODEL_KEYS = ("n_layers", "hidden_size", "n_features", "use_batch_norm", "activation", "n_prototypes",
               "proto_init_strat", "proto_similarity_method", "proto_rbf_gamma", "apply_relu",
               "feature_maps_focus", "pooling_type", "init_method")
# the adapter keys, all a prototype-free model takes from the legacy model section
_ADAPTER_KEYS = ("n_layers", "hidden_size", "n_features", "use_batch_norm", "activation")
# legacy model.feat_vec_type of a prototype-free model -> model.feature_vector
# ("max_pooling" is a patch mean in the legacy code too; "auto" depends on the backbone)
_FEATURE_VECTORS = {"avg_pooling": "patch_mean", "max_pooling": "patch_mean", "normal": "global_token"}
# legacy dense.<key> -> ProtoQPM dense.<key>
_DENSE_KEYS = {"epochs": "epochs", "batch_size": "batch_size", "start_lr": "start_lr",
               "weight_decay": "weight_decay", "dropout": "dropout", "fdl": "fdl_weight",
               "l1_fm_weight": "l1_fm_weight", "l1_fv_weight": "l1_fv_weight",
               "norm_with_max": "l1_fv_norm_with_max"}
# legacy finetune.<key> -> (ProtoQPM section, key); names follow the paper
_FINETUNE_KEYS = {
    "n_features": ("qpm", "n_prototypes_selected"), "n_per_class": ("qpm", "n_prototypes_per_class"),
    "use_normalisation": ("qpm", "standardise"), "mip_gap": ("qpm", "mip_gap"),
    "time_limit": ("qpm", "time_limit"),
    "epochs": ("finetune", "epochs"), "batch_size": ("finetune", "batch_size"),
    "start_lr": ("finetune", "start_lr"), "weight_decay": ("finetune", "weight_decay"),
    "cofs_weight": ("finetune", "cofs_weight"), "cofs_pair_random_fraction": ("finetune", "cofs_pair_fraction"),
    "rpl_weight": ("finetune", "pg_weight"), "rpl_temperature": ("finetune", "pg_temperature"),
    "rpl_worst_k_fraction": ("finetune", "pg_worst_k_fraction"),
    "fdl": ("finetune", "fdl_weight"), "l1_fm_weight": ("finetune", "l1_fm_weight"),
    "l1_fv_weight": ("finetune", "l1_fv_weight"), "norm_with_max": ("finetune", "l1_fv_norm_with_max"),
}
_FLOAT_KEYS = {"start_lr", "weight_decay", "dropout", "mip_gap", "time_limit", "cofs_weight", "cofs_pair_fraction",
               "pg_weight", "pg_temperature", "pg_worst_k_fraction", "fdl_weight", "l1_fm_weight", "l1_fv_weight"}


# ---------------------------------------------------------------------------
# Locating the files of a legacy run
# ---------------------------------------------------------------------------

def _search_up(start: Path, name: str, levels: int = 6) -> Path | None:
    folder = start if start.is_dir() else start.parent
    for _ in range(levels + 1):
        if (folder / name).exists():
            return folder / name
        if folder.parent == folder:
            break
        folder = folder.parent
    return None


def find_model(path: str | Path) -> Path:
    """The ``.pth`` to convert: ``path`` itself, or the most advanced model in a run folder."""
    path = Path(path).expanduser()
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"{path} does not exist")
    for pattern in ("**/projection/models/*_knn.pth", "**/*_FinetunedModel.pth", "Trained_DenseModel.pth"):
        hits = sorted(path.glob(pattern))
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            listing = "\n  ".join(str(h) for h in hits)
            raise ValueError(f"{path} holds several models matching {pattern}; pass one of them:\n  {listing}")
    raise FileNotFoundError(f"No legacy model (*_knn.pth, *_FinetunedModel.pth, Trained_DenseModel.pth) under {path}")


def load_legacy_config(model_path: Path, config_path: str | Path | None = None) -> dict:
    path = Path(config_path).expanduser() if config_path else _search_up(model_path, "config.yaml")
    if path is None or not path.is_file():
        raise FileNotFoundError(f"No config.yaml found above {model_path}; pass it with --legacy-config")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    model = cfg.setdefault("model", {})
    if "use_prototypes" in cfg:  # legacy configs keep both forms in sync
        model.setdefault("use_prototypes", cfg["use_prototypes"])
    log.info("Legacy config: %s", path)
    return cfg


# ---------------------------------------------------------------------------
# Config mapping
# ---------------------------------------------------------------------------

def uses_prototypes(rcfg: dict) -> bool:
    return bool((rcfg.get("model") or {}).get("use_prototypes", True))


def is_linear_probe(rcfg: dict) -> bool:
    """The legacy linear probe: no prototypes, no adapter; its forward is the bare linear
    layer on the feature vector (no dropout)."""
    model = rcfg.get("model") or {}
    return not uses_prototypes(rcfg) and not rcfg.get("mlp", True) and int(model.get("n_layers", 2)) == 0


def _feature_vector(rcfg: dict) -> str:
    """model.feature_vector of a prototype-free legacy model."""
    kind = (rcfg.get("model") or {}).get("feat_vec_type", "avg_pooling")
    if kind == "auto":  # the global token if the backbone has a CLS token, else the patch mean
        spec = get_spec(rcfg.get("arch", "dinov2"), rcfg.get("model_type", "base_reg"))
        return "global_token" if spec.has_cls_token else "patch_mean"
    return _FEATURE_VECTORS[kind]


def check_supported(rcfg: dict) -> None:
    problems = []
    for (section, key), allowed in _REQUIRED.items():
        value = (rcfg.get(section) or {}).get(key, allowed[0])
        if value not in allowed:
            problems.append(f"{section}.{key} = {value!r} (supported: {list(allowed)})")
    if not uses_prototypes(rcfg):
        kind = (rcfg.get("model") or {}).get("feat_vec_type", "avg_pooling")
        if kind != "auto" and kind not in _FEATURE_VECTORS:
            problems.append(f"model.feat_vec_type = {kind!r} (supported without prototypes: "
                            f"{['auto', *_FEATURE_VECTORS]})")
    if float((rcfg.get("model") or {}).get("relu_shift", 0.0) or 0.0) > 0:
        problems.append("model.relu_shift > 0 (shifted ReLU is not supported)")
    if rcfg.get("sldd_mode", "qpm") != "qpm":
        problems.append(f"sldd_mode = {rcfg.get('sldd_mode')!r} (only qpm)")
    if problems:
        raise ValueError("This legacy model cannot be represented by ProtoQPM:\n  " + "\n  ".join(problems))


def legacy_to_config(rcfg: dict, overrides: list[str] | None = None) -> Config:
    """ProtoQPM :class:`Config` with the legacy run's settings (+ ``section.key=value`` overrides)."""
    model, data = rcfg.get("model") or {}, rcfg.get("data") or {}
    dataset = rcfg.get("dataset", "CUB2011")
    layout = LEGACY_DATASETS.get(dataset, ("imagefolder", None))[0]
    raw: dict[str, dict[str, Any]] = {
        "experiment": {"name": f"{dataset}_{rcfg.get('arch', 'dinov2')}_{rcfg.get('model_type', '')}".rstrip("_")},
        "data": {"dataset": layout, "img_size": int(data.get("img_size", 224))},
        "backbone": {"arch": rcfg.get("arch", "dinov2"), "model_type": rcfg.get("model_type", "base_reg")},
        "model": {k: model[k] for k in _MODEL_KEYS if k in model},
        "dense": {new: rcfg["dense"][k] for k, new in _DENSE_KEYS.items() if k in (rcfg.get("dense") or {})},
        "qpm": {},
        "finetune": {},
        "projection": {},
    }
    projection = rcfg.get("projection")  # a mapping; "???" (unset) in runs without a projection phase
    if isinstance(projection, dict):
        raw["projection"]["use_projection"] = bool(projection.get("use_projection", True))
    if not uses_prototypes(rcfg):
        # the legacy config still lists prototype-layer keys (e.g. feature_maps_focus); they are unused
        raw["model"] = {**{k: model[k] for k in _ADAPTER_KEYS if k in model},
                        "use_prototypes": False, "feature_vector": _feature_vector(rcfg)}
        raw["projection"]["use_projection"] = False
        if is_linear_probe(rcfg):
            raw["dense"]["dropout"] = 0.0
            raw["qpm"]["use_qpm"] = False
    if layout == "cub":
        raw["data"]["crop_to_bbox"] = bool(data.get("crop", True))
    # data.input_norm: "imagenet" = ImageNet statistics only; anything else (the
    # default "legacy_minmax") = per-dataset statistics, then a per-image min-max
    if data.get("input_norm") == "imagenet":
        raw["data"]["normalization"] = "imagenet"
    else:
        raw["data"]["normalization"] = "dataset_minmax"
        raw["data"]["dataset_stats"] = _LEGACY_STATS.get(dataset) or "imagenet"
    if isinstance(rcfg.get("seed"), int):
        raw["experiment"]["seed"] = rcfg["seed"]
    for key, (section, new) in _FINETUNE_KEYS.items():
        value = (rcfg.get("finetune") or {}).get(key)
        if value is not None:
            raw[section][new] = value
    if (rcfg.get("finetune") or {}).get("cofs_pair_fraction") is not None:
        log.warning("Legacy finetune.cofs_pair_fraction (selective CoFS pair ranking) has no ProtoQPM "
                    "equivalent; it only affects training, the converted model is unaffected")
    for section in ("dense", "qpm", "finetune"):  # legacy YAML may store ints where floats are expected
        for key in list(raw[section]):
            if key in _FLOAT_KEYS:
                raw[section][key] = float(raw[section][key])
    if "proto_rbf_gamma" in raw["model"]:
        raw["model"]["proto_rbf_gamma"] = float(raw["model"]["proto_rbf_gamma"])
    cfg = from_dict(raw)
    get_spec(cfg.backbone.arch, cfg.backbone.model_type)  # fail early on unknown backbones
    for text in overrides or []:
        section, key, value = parse_override(text)
        cfg = from_dict({section: {key: value}}, cfg)
    return cfg


# ---------------------------------------------------------------------------
# State dict mapping
# ---------------------------------------------------------------------------

def _mlp_index_map(rcfg: dict) -> dict[int, int]:
    """Legacy ``seq`` index -> ProtoQPM ``mlp`` index.

    Legacy: per layer Linear, [BatchNorm], activation, [Dropout if use_dropout and not last];
    ProtoQPM has no dropout modules inside the adapter (dropout only acts in training).
    """
    model = rcfg.get("model") or {}
    n_layers = int(model.get("n_layers", 2))
    bn, drop = bool(model.get("use_batch_norm", True)), bool(model.get("use_dropout", False))
    mapping, r, p = {}, 0, 0
    for i in range(n_layers):
        for _ in range(2 + bn):  # linear, [bn], activation
            mapping[r] = p
            r += 1
            p += 1
        if drop and i < n_layers - 1:
            r += 1
    return mapping


def convert_state_dict(state: dict[str, torch.Tensor], rcfg: dict, qpm_dir: Path | None) -> tuple[dict, dict | None]:
    """Legacy state dict -> (ProtoQPM state dict, sparse head or None)."""
    seq_map = _mlp_index_map(rcfg)
    out: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if key.startswith("seq."):
            idx, rest = key[4:].split(".", 1)
            if int(idx) not in seq_map:
                raise KeyError(f"Unexpected adapter parameter {key}")
            out[f"mlp.{seq_map[int(idx)]}.{rest}"] = value
        elif key == "proto_layer.prototypes":
            if value.dim() != 2:
                raise ValueError("Multi-embedding prototypes are not supported")
            out["prototypes"] = value
        elif key == "proto_layer.alpha":
            out["pooling.alpha"] = value
        elif key in ("sldd_layer.weight", "sldd_layer.bias"):
            out["classifier." + key.split(".", 1)[1]] = value
    if uses_prototypes(rcfg) and "prototypes" not in out:
        raise KeyError("No proto_layer.prototypes in the checkpoint: not a prototype model")
    if not uses_prototypes(rcfg) and ("prototypes" in out or "pooling.alpha" in out):
        raise KeyError("The config says model.use_prototypes = False, but the checkpoint holds a prototype layer")

    sparse = None
    if "sldd_layer.layer.weight" in state:
        if "sldd_layer.layer.bias" in state:
            raise ValueError("QPM head with a bias is not supported")
        if qpm_dir is None:
            raise FileNotFoundError("Finetuned model, but no qpm_constants_saved/ folder (sel.pt) found above it")
        selection = torch.as_tensor(torch.load(qpm_dir / "sel.pt", map_location="cpu", weights_only=False)).long()
        weight = torch.as_tensor(state["sldd_layer.layer.weight"]).float()
        stored = torch.as_tensor(torch.load(qpm_dir / "weight.pt", map_location="cpu", weights_only=False)).float()
        if stored.shape != weight.shape or not torch.equal(stored, weight):
            log.warning("weight.pt differs from the weights in the checkpoint; using the checkpoint's")
        k = len(selection)
        mean = state.get("sldd_layer.mean", state.get("linear.mean"))
        std = state.get("sldd_layer.std", state.get("linear.std"))
        use_norm = bool((rcfg.get("finetune") or {}).get("use_normalisation", True))
        if not use_norm or mean is None or std is None:
            mean, std = torch.zeros(k), torch.ones(k)
        sparse = {"selection": selection, "weight": weight, "mean": torch.as_tensor(mean).float(),
                  "std": torch.as_tensor(std).float()}
    return out, sparse


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _prototype_sources(legacy_info: dict, selected: set[int] | None) -> list[dict]:
    """The legacy ``prototype_info.json`` in the form of ``train.prototype_info``.

    The image is kept relative to the dataset, as ``<class folder>/<file name>``:
    the absolute path of the machine the model was trained on is of no use elsewhere."""
    sources = []
    for key in sorted(legacy_info, key=int):
        entry, p = legacy_info[key], int(key)
        location = entry.get("spatial_location") or {}
        sources.append({
            "prototype": p,
            "selected": selected is None or p in selected,
            "image": "/".join(Path(entry["img_path"]).parts[-2:]),
            "box": None,
            "patch_index": entry.get("spatial_idx"),
            "patch_row": location.get("h"),
            "patch_col": location.get("w"),
        })
    return sources


def _class_names(cfg: Config, n_classes: int) -> list[str]:
    if cfg.data.root:
        from .data import load_split
        names = load_split(cfg, train=True).class_names
        if len(names) != n_classes:
            raise ValueError(f"The dataset at data.root has {len(names)} classes, the model {n_classes}")
        return names
    log.warning("No data.root given: class names are class_000 ... (pass --set data.root=... for real names)")
    return [f"class_{i:03d}" for i in range(n_classes)]


def convert(legacy_path: str | Path, out_path: str | Path, overrides: list[str] | None = None,
            legacy_config: str | Path | None = None) -> Path:
    """Convert a legacy model file (or run folder) into a ProtoQPM checkpoint at ``out_path``."""
    from .train import build_model  # local import: train imports heavy modules

    model_path = find_model(legacy_path)
    rcfg = load_legacy_config(model_path, legacy_config)
    check_supported(rcfg)
    cfg = legacy_to_config(rcfg, overrides)
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    qpm_dir = _search_up(model_path, "qpm_constants_saved")
    new_state, sparse = convert_state_dict(state, rcfg, qpm_dir)

    expected = get_spec(cfg.backbone.arch, cfg.backbone.model_type).embed_dim
    first = new_state.get("mlp.0.weight")
    if first is not None:
        in_dim = int(first.shape[1])
    elif "prototypes" in new_state:
        in_dim = int(new_state["prototypes"].shape[1])
    elif "classifier.weight" in new_state:  # no adapter, no prototypes: the linear probe
        in_dim = int(new_state["classifier.weight"].shape[1])
    else:
        in_dim = expected
    if in_dim != expected:
        raise ValueError(f"Adapter input width {in_dim} does not match {cfg.backbone.arch}/"
                         f"{cfg.backbone.model_type} ({expected})")
    n_classes = int(sparse["weight"].shape[0] if sparse else new_state["classifier.weight"].shape[0])
    known = LEGACY_DATASETS.get(rcfg.get("dataset", ""), (None, None))[1]
    if known is not None and known != n_classes:
        raise ValueError(f"{rcfg['dataset']} has {known} classes but the model has {n_classes}")

    model = build_model(cfg, n_classes, in_dim)
    if sparse:
        model.make_sparse(sparse["selection"], sparse["weight"], sparse["mean"], sparse["std"])
        new_state.update({f"classifier.{k}": v for k, v in sparse.items()})
    missing, unexpected = model.load_state_dict(new_state, strict=False)
    missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch. Missing: {missing}, unexpected: {unexpected}")

    projected = "projection" in model_path.parts
    info_path = _search_up(model_path, "prototype_info.json", levels=2) if projected else None
    selected = set(sparse["selection"].tolist()) if sparse else None
    prototypes = _prototype_sources(json.loads(info_path.read_text()), selected) if info_path else None
    if projected:
        model.prototypes.requires_grad_(False)
    out_path = Path(out_path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "format": "protoqpm-1",
        "config": cfg.to_dict(),
        "class_names": _class_names(cfg, n_classes),
        "in_dim": in_dim,
        "state_dict": model.state_dict(),
        "projected": projected,
        "prototypes": prototypes,
        "converted_from": model_path.name,
    }
    if out_path.suffix == ".safetensors":
        from .hub import save_safetensors
        save_safetensors(ckpt, out_path)
    else:
        torch.save(ckpt, out_path)
    family = "ProtoQPM" if cfg.model.use_prototypes else "linear probe" if is_linear_probe(rcfg) else "DINO-QPM"
    log.info("Converted %s (%s, %s, %d classes) -> %s", model_path, family, "QPM" if sparse else "dense",
             n_classes, out_path)
    return out_path
