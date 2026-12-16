"""YAML configuration.

The dataclasses below are the schema; ``default.yaml`` (shipped with the
package) documents every key with the same defaults. A user config only needs
the keys it changes; unknown keys are rejected so typos never pass silently.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


# The five seeds of the paper's multi-seed results, in the order they were used:
# runs with fewer seeds take the first ones (the three ImageNet-1k seeds are the first three).
PAPER_SEEDS = (2847391, 6190452, 3748291, 9182736, 5647382)


@dataclass
class ExperimentConfig:
    name: str = "protoqpm"
    output_dir: str = "runs"
    seed: int = 2847391
    seeds: list[int] = field(default_factory=lambda: list(PAPER_SEEDS))
    device: str = "auto"
    deterministic: bool = False


@dataclass
class DataConfig:
    dataset: str = "cub"
    root: str = ""
    crop_to_bbox: bool = True
    train_dir: str = "train"
    test_dir: str = "test"
    img_size: int = 224
    normalization: str = "imagenet"
    dataset_stats: str = "cub2011"
    cache_dir: str = "~/.cache/protoqpm/features"
    num_workers: int = 4
    extract_batch_size: int = 64


@dataclass
class BackboneConfig:
    arch: str = "dinov2"
    model_type: str = "base_reg"
    weights_dir: str = "~/.cache/protoqpm/weights"
    weights: str = ""


@dataclass
class ModelConfig:
    # adapter
    n_layers: int = 2
    hidden_size: int = 2048
    n_features: int = 512
    use_batch_norm: bool = True
    activation: str = "gelu"
    # prototypes and similarity
    n_prototypes: int = 512
    proto_init_strat: str = "standard"
    proto_similarity_method: str = "cosine"
    proto_rbf_gamma: float = 1e-3
    apply_relu: bool = True
    # focus and pooling
    feature_maps_focus: str = "above_mean_mask"
    pooling_type: str = "max"
    init_method: str = "max"
    # prototype-free baselines (DINO-QPM, linear probe)
    use_prototypes: bool = True
    feature_vector: str = "patch_mean"


@dataclass
class DenseConfig:
    epochs: int = 15
    batch_size: int = 32
    start_lr: float = 1e-3
    weight_decay: float = 7e-4
    dropout: float = 0.2
    fdl_weight: float = 0.0             # feature diversity loss (DINO-QPM)
    l1_fm_weight: float = 0.0           # L1 on the feature maps (DINO-QPM)
    l1_fv_weight: float = 0.0           # L1 on the feature vector (DINO-QPM)
    l1_fv_norm_with_max: bool = False


@dataclass
class QPMConfig:
    """Quadratic-program selection of the BLDD layer (paper notation in brackets)."""
    use_qpm: bool = True                # False: the run ends after the dense stage (linear probe)
    n_prototypes_selected: int = 200    # N*_prot
    n_prototypes_per_class: int = 6     # N^c_prot
    standardise: bool = True            # fixed training-set standardisation before the BLDD layer
    mip_gap: float = 5e-3
    time_limit: float = 10800.0
    gurobi_threads: int = 0


@dataclass
class FinetuneConfig:
    epochs: int = 15
    batch_size: int = 16
    start_lr: float = 5e-3
    weight_decay: float = 8e-4
    cofs_weight: float = 1.0            # λ_CoFS
    cofs_pair_fraction: float = 1.0     # η: uniform random fraction of patch pairs CoFS averages over
    pg_weight: float = 1.0              # λ_PG, prototype grounding loss
    pg_temperature: float = 0.3         # τ
    pg_worst_k_fraction: float = 0.1    # κ
    fdl_weight: float = 0.0             # feature diversity loss (DINO-QPM)
    l1_fm_weight: float = 0.0           # L1 on the feature maps (DINO-QPM)
    l1_fv_weight: float = 0.0           # L1 on the feature vector (DINO-QPM)
    l1_fv_norm_with_max: bool = False


@dataclass
class ProjectionConfig:
    use_projection: bool = True
    batch_size: int = 64


@dataclass
class EvalConfig:
    batch_size: int = 64
    every_n_epochs: int = 5


@dataclass
class MetricsConfig:
    batch_size: int = 100               # batch size of the metric passes (as in the research evaluation)
    sid_ks: list[int] = field(default_factory=lambda: [5, 7, 10])
    simulability: bool = True
    simulability_bps: int = 100         # basis points of all train patches each prototype is scored on
    reference_arch: str = "dinov3"      # independent reference backbone of Simulability
    reference_model_type: str = "base"
    reference_weights: str = ""
    cka_cosine: bool = False            # also the cosine-kernel CKA (the paper's ImageNet column)
    train_subsample: int = 50000        # larger train splits (ImageNet) use a seeded random subset of this size


@dataclass
class Config:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    dense: DenseConfig = field(default_factory=DenseConfig)
    qpm: QPMConfig = field(default_factory=QPMConfig)
    finetune: FinetuneConfig = field(default_factory=FinetuneConfig)
    projection: ProjectionConfig = field(default_factory=ProjectionConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)

    @property
    def run_dir(self) -> Path:
        return Path(self.experiment.output_dir).expanduser() / self.experiment.name

    def to_dict(self) -> dict[str, dict[str, Any]]:
        return dataclasses.asdict(self)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, default_flow_style=False)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_yaml())


DEFAULT_YAML = Path(__file__).with_name("default.yaml")


# Keys with a fixed set of values; checked when a config is loaded. ``null`` in
# YAML is accepted for keys that allow "none".
CHOICES: dict[tuple[str, str], tuple[str, ...]] = {
    ("data", "dataset"): ("cub", "imagefolder"),
    ("data", "normalization"): ("imagenet", "backbone", "dataset_minmax"),
    ("data", "dataset_stats"): ("imagenet", "cub2011", "traveling_birds", "stanford_cars", "fgvc_aircraft"),
    ("model", "activation"): ("relu", "gelu", "leaky_relu", "tanh", "sigmoid"),
    ("model", "proto_init_strat"): ("standard", "normal"),
    ("model", "proto_similarity_method"): ("cosine", "log_l2", "rbf"),
    ("model", "feature_maps_focus"): ("above_mean_mask", "center_relu", "none"),
    ("model", "pooling_type"): ("max", "avg", "smooth_max"),
    ("model", "init_method"): ("max", "avg", "close_to_avg", "soft_max", "very_soft"),
    ("model", "feature_vector"): ("patch_mean", "global_token"),
}


def _coerce(section: str, key: str, value: Any, expected: type) -> Any:
    choices = CHOICES.get((section, key))
    if choices is not None:
        if value is None and "none" in choices:
            value = "none"
        if value not in choices:
            raise ValueError(f"{section}.{key} must be one of {list(choices)}, got {value!r}")
        return value
    if expected is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if expected is float and isinstance(value, str):
        try:  # PyYAML (YAML 1.1) reads 1e-3 without a dot as a string
            return float(value)
        except ValueError:
            pass
    if not isinstance(value, expected) or (expected is int and isinstance(value, bool)):
        hint = " (quote it to make it a string)" if expected is str else ""
        raise TypeError(f"{section}.{key} must be {expected.__name__}, got {value!r}{hint}")
    return value


def _coerce_int_list(section: str, key: str, value: Any) -> list[int]:
    if isinstance(value, int) and not isinstance(value, bool):
        value = [value]
    if not isinstance(value, list) or not value or any(not isinstance(v, int) or isinstance(v, bool) for v in value):
        raise TypeError(f"{section}.{key} must be a non-empty list of ints, got {value!r}")
    return list(value)


def from_dict(raw: dict[str, Any], base: Config | None = None) -> Config:
    """Merge a nested ``{section: {key: value}}`` dict onto ``base`` (defaults)."""
    cfg = dataclasses.replace(base) if base is not None else Config()
    sections = {f.name: f for f in dataclasses.fields(Config)}
    for section, values in raw.items():
        if section not in sections:
            raise KeyError(f"Unknown config section {section!r}. Valid: {sorted(sections)}")
        if values is None:  # a section whose keys are all commented out
            continue
        if not isinstance(values, dict):
            raise TypeError(f"Config section {section!r} must be a mapping of key: value")
        current = dataclasses.replace(getattr(cfg, section))
        types = {f.name: f.type for f in dataclasses.fields(current)}
        for key, value in values.items():
            if key not in types:
                raise KeyError(f"Unknown key {section}.{key}. Valid: {sorted(types)}")
            if types[key] == "list[int]":
                setattr(current, key, _coerce_int_list(section, key, value))
                continue
            expected = {"int": int, "float": float, "bool": bool, "str": str}[types[key]]
            setattr(current, key, _coerce(section, key, value, expected))
        setattr(cfg, section, current)
    return cfg


def parse_override(text: str) -> tuple[str, str, Any]:
    """Parse ``section.key=value``; the value uses YAML syntax, so bare words are strings."""
    if "=" not in text or "." not in text.split("=", 1)[0]:
        raise ValueError(f"Override must look like section.key=value, got {text!r}")
    dotted, raw_value = text.split("=", 1)
    section, key = dotted.strip().split(".", 1)
    try:
        value = yaml.safe_load(raw_value.strip())
    except yaml.YAMLError:
        value = raw_value.strip()
    if value is None and not raw_value.strip():
        value = ""
    return section, key, value


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Defaults <- YAML file at ``path`` <- ``section.key=value`` overrides."""
    cfg = Config()
    if path is not None:
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raise TypeError(f"{path}: a config must be a mapping of sections")
        cfg = from_dict(raw, cfg)
    for text in overrides or []:
        section, key, value = parse_override(text)
        cfg = from_dict({section: {key: value}}, cfg)
    return cfg
