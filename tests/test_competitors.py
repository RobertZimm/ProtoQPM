"""The prototype baselines in ``competitors/``.

The first part runs everywhere: configs, the released-checkpoint format, the
fetch script (with git replaced by a fake) and the method-independent helpers.
The second part builds the real models and is skipped for every method whose
third-party code has not been fetched (``python -m competitors.fetch_upstream``).
No test downloads anything: models are built on a randomly initialised
DINOv2 ViT-S/14 written to a temporary file.
"""
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:       # `competitors` is a top-level folder, not an installed package
    sys.path.insert(0, str(REPO))

from competitors import export, fetch_upstream  # noqa: E402
from competitors._common import upstream  # noqa: E402
from competitors._common.adapter_base import ProtoLayerView, merge_meta  # noqa: E402
from competitors._common.backbone import VGGChannelStub, backbone_args, tokens_to_map  # noqa: E402
from competitors._common.data import eval_transform, norm_stats, train_transform  # noqa: E402
from competitors._common.training_config import (  # noqa: E402
    add_common_args, apply_override, load_yaml_config, resolve_training_params)

ROOT = REPO / "competitors"
METHODS = upstream.METHODS
CLASSES = {"CUB2011": 200, "StanfordCars": 196}


def needs_upstream(*names):
    missing = [name for name in names if not upstream.has_upstream(name)]
    return pytest.mark.skipif(bool(missing), reason=(
        f"third-party code of {', '.join(missing)} is not fetched "
        f"(run: python -m competitors.fetch_upstream {' '.join(missing)})"))


# ---------------------------------------------------------------------------
# Configs and pins
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("dataset", ["cub", "cars"])
def test_shipped_configs_load(method, dataset):
    train = load_yaml_config(ROOT / method / "configs" / "training" / f"{dataset}.yaml")
    evaluation = load_yaml_config(ROOT / method / "configs" / f"{dataset}_dinov2_basereg.yaml")
    for config in (train, evaluation):
        assert config["dataset"] in CLASSES
        assert config["backbone"]["arch"] == "dinov2" and config["backbone"]["model_type"] == "base_reg"
        assert "/home/" not in json.dumps(config)
    assert train["dataset"] == evaluation["dataset"]
    assert train["train"]["batch_size"] > 0 and train["train"]["epochs"] > 0
    assert evaluation["model"]["num_classes"] == CLASSES[evaluation["dataset"]]
    assert evaluation["data"]["normalization"] == "dataset"
    assert evaluation["data"]["test_resize"] == ("square" if dataset == "cub" else "center_crop")


def test_training_configs_carry_the_paper_settings():
    def cfg(method, dataset):
        return load_yaml_config(ROOT / method / "configs" / "training" / f"{dataset}.yaml")

    assert cfg("protopnet", "cub")["model"]["num_prototypes"] == 1000
    assert cfg("protopnet", "cars")["model"]["num_prototypes"] == 980
    assert cfg("protopnet", "cars")["train"]["push_start"] == 40
    assert cfg("protopool", "cub")["train"]["gumbel_schedule"] == "geometric"
    assert cfg("protopool", "cub")["train"]["epochs"] == 140
    assert cfg("protopool", "cars")["train"]["gumbel_schedule"] == "sqrt"
    assert cfg("proto_non_param", "cub")["train"]["epochs"] == 6
    assert cfg("proto_non_param", "cub")["backbone"]["block_expansion"]["n_splits"] == 1
    assert cfg("comfe", "cub")["model"]["head"]["num_classes_prototypes"] == 600
    assert cfg("comfe", "cars")["model"]["head"]["num_classes_prototypes"] == 588
    assert float(cfg("proto_non_param", "cars")["train"]["backbone_lr"]) == 1e-4


def test_config_overrides_and_validation(tmp_path):
    config = {"dataset": "CUB2011", "train": {"batch_size": 4, "epochs": 2}}
    apply_override(config, "train.epochs=3")
    apply_override(config, "data.train_dir=/x/y")
    apply_override(config, "backbone.block_expansion.n_splits=1")
    assert config["train"]["epochs"] == 3 and config["data"]["train_dir"] == "/x/y"
    assert config["backbone"]["block_expansion"]["n_splits"] == 1
    with pytest.raises(ValueError):
        apply_override(config, "no-equals-sign")

    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"dataset": "CUB2011", "slurm": {}}))
    with pytest.raises(KeyError, match="slurm"):
        load_yaml_config(path)


def test_resolve_training_params(tmp_path):
    import argparse
    parser = argparse.ArgumentParser()
    add_common_args(parser, ROOT / "protopnet" / "configs" / "training" / "cars.yaml")
    args = parser.parse_args(["--out", str(tmp_path / "run"), "--seed", "7", "--weights-dir", "/w",
                              "--set", "train.epochs=3"])
    params = resolve_training_params(args)
    assert (params.seed, params.dataset, params.num_classes, params.epochs) == (7, "StanfordCars", 196, 3)
    assert params.batch_size == 64 and params.img_size == 224 and params.out_dir.is_dir()
    assert params.config["backbone"]["weights_dir"] == "/w"

    from protoqpm.config import PAPER_SEEDS
    assert parser.parse_args(["--out", "x"]).seed == PAPER_SEEDS[0]


@pytest.mark.parametrize("method", METHODS)
def test_pins(method):
    pin = upstream.read_pin(method)
    assert pin["repo"].startswith("https://github.com/")
    assert len(pin["commit"]) == 40 and int(pin["commit"], 16) >= 0
    assert pin["licence"]


def test_upstream_code_is_ignored_and_absent_from_the_tree():
    assert "*/upstream/" in (ROOT / ".gitignore").read_text().split()
    assert upstream.read_pin("proto_non_param")["licence"] == "no licence file"
    for method in METHODS:      # no vendored copy, no private module
        for file in (ROOT / method).glob("*.py"):
            text = file.read_text()
            assert "vfm_xai" not in text and "/home/" not in text


def test_missing_upstream_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv(upstream.ENV_ROOT, str(tmp_path))
    assert upstream.upstream_dir("comfe") == tmp_path / "comfe" and not upstream.has_upstream("comfe")
    with pytest.raises(upstream.UpstreamMissing, match="fetch_upstream comfe"):
        upstream.use_upstream("comfe")
    with pytest.raises(ValueError):
        upstream.upstream_dir("resnet")


def test_use_upstream_switches_between_methods(tmp_path, monkeypatch):
    monkeypatch.setenv(upstream.ENV_ROOT, str(tmp_path))
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in ("protopnet", "protopool"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "model.py").write_text(f"NAME = {name!r}\n")
    try:
        upstream.use_upstream("protopnet")
        import model
        assert model.NAME == "protopnet"
        upstream.use_upstream("protopool")
        import model
        assert model.NAME == "protopool"
        assert str(tmp_path / "protopnet") not in sys.path
    finally:
        sys.modules.pop("model", None)


# ---------------------------------------------------------------------------
# Fetch script (git replaced by a fake)
# ---------------------------------------------------------------------------

class FakeGit:
    def __init__(self, head=None, fail=()):
        self.calls, self.head, self.fail = [], head, tuple(fail)

    def __call__(self, args, cwd=None):
        self.calls.append((tuple(args), cwd))
        if args[0] in self.fail:
            raise fetch_upstream.FetchError(f"git {args[0]} failed")
        if args[0] == "init":
            (Path(cwd) / ".git").mkdir()
        if args[0] == "rev-parse":
            return self.head
        return ""

    def commands(self):
        return [args[0] for args, _ in self.calls]


def test_fetch_clones_the_pinned_commit(tmp_path, monkeypatch):
    pin = upstream.read_pin("protopool")
    git = FakeGit(head=pin["commit"])
    monkeypatch.setattr(fetch_upstream, "_git", git)
    dest = fetch_upstream.fetch("protopool", tmp_path / "protopool")
    assert dest == tmp_path / "protopool"
    assert git.commands() == ["init", "remote", "fetch", "checkout", "rev-parse"]
    assert git.calls[1][0] == ("remote", "add", "origin", pin["repo"])
    assert pin["commit"] in git.calls[2][0]

    git.calls.clear()               # second call: already there, nothing is fetched
    fetch_upstream.fetch("protopool", dest)
    assert git.commands() == ["rev-parse"]


def test_fetch_rejects_a_wrong_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_upstream, "_git", FakeGit(head="0" * 40))
    with pytest.raises(fetch_upstream.FetchError, match="is pinned"):
        fetch_upstream.fetch("comfe", tmp_path / "comfe")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "file").write_text("x")
    with pytest.raises(fetch_upstream.FetchError, match="--force"):
        fetch_upstream.fetch("comfe", tmp_path / "other")
    assert (tmp_path / "other" / "file").exists()


def test_fetch_applies_patches_and_falls_back_to_a_full_fetch(tmp_path, monkeypatch):
    pin = upstream.read_pin("protopnet")
    git = FakeGit(head=pin["commit"])
    state = {"first": True}

    def flaky(args, cwd=None):      # the shallow fetch by hash fails once
        if args[0] == "fetch" and state.pop("first", False):
            git.calls.append((tuple(args), cwd))
            raise fetch_upstream.FetchError("no fetch by hash")
        return git(args, cwd)

    patch = tmp_path / "0001-fix.patch"
    patch.write_text("")
    monkeypatch.setattr(fetch_upstream, "_git", flaky)
    monkeypatch.setattr(fetch_upstream, "patches_of", lambda name: [patch])
    fetch_upstream.fetch("protopnet", tmp_path / "protopnet")
    assert git.commands() == ["init", "remote", "fetch", "fetch", "checkout", "rev-parse", "apply"]
    assert git.calls[-1][0][-1] == str(patch)


def test_fetch_command_line(tmp_path, monkeypatch, capsys):
    fetched = []
    monkeypatch.setattr(fetch_upstream, "fetch",
                        lambda name, dest=None, force=False: fetched.append((name, dest, force)))
    assert fetch_upstream.main([]) == 0
    assert [name for name, _, _ in fetched] == list(METHODS)
    fetched.clear()
    assert fetch_upstream.main(["comfe", "--dest", str(tmp_path), "--force"]) == 0
    assert fetched == [("comfe", tmp_path / "comfe", True)]
    with pytest.raises(SystemExit):
        fetch_upstream.main(["resnet"])

    monkeypatch.setattr(fetch_upstream, "_git", FakeGit(head=None))
    assert fetch_upstream.main(["--check", "--dest", str(tmp_path)]) == 1      # nothing fetched there
    assert "missing" in capsys.readouterr().out


def test_commit_matching():
    full = "81bf2b70cb60e4f36e25e8be386eb616b7459321"
    assert fetch_upstream._matches(full, full) and fetch_upstream._matches(full, "81bf2b7")
    assert not fetch_upstream._matches(full, full[:-1] + "0") and not fetch_upstream._matches(full, "")


# ---------------------------------------------------------------------------
# Released-checkpoint format
# ---------------------------------------------------------------------------

def _fake_state():
    torch.manual_seed(0)
    prototypes = torch.randn(6, 8, 1, 1)
    return {
        "features.backbone.blocks.0.weight": torch.randn(8, 8),
        "features.backbone.blocks.0.bias": torch.randn(8),
        "features.backbone.blocks.1.weight": torch.randn(8, 8),      # an inserted, trained block
        "prototype_vectors": prototypes,
        "prototype_view": prototypes.view(6, 8),                     # shares memory with the tensor above
        "last_layer.weight": torch.randn(3, 6),
        "counter": torch.tensor(7),
    }


def test_release_round_trip(tmp_path):
    state = _fake_state()
    frozen = ["features.backbone.blocks.0.weight", "features.backbone.blocks.0.bias"]
    kept, removed = export.split_state(state, frozen)
    assert removed == frozen and set(kept) == set(state) - set(frozen)

    config = {"method": "protopnet", "dataset": "CUB2011", "seed": 2847391, "num_classes": 3,
              "upstream": {"commit": "a" * 40}, "model": {"prototype_shape": [6, 8, 1, 1]}}
    out = export.write_release(tmp_path / "release", kept, config)
    assert sorted(p.name for p in out.iterdir()) == ["config.json", "model.safetensors"]
    assert export.is_release(out) and export.is_release(out / "model.safetensors")
    assert not export.is_release(tmp_path / "checkpoint.pth")

    for path in (out, out / "model.safetensors"):
        tensors, loaded = export.read_release(path)
        assert loaded == {"format_version": export.FORMAT_VERSION, **config}
        assert set(tensors) == set(kept)
        assert all(torch.equal(tensors[key], kept[key]) and tensors[key].dtype == kept[key].dtype for key in kept)

    backbone = {key: state[key] for key in frozen}
    full = export.merge_state(tensors, backbone)
    assert set(full) == set(state) and all(torch.equal(full[key], state[key]) for key in state)
    with pytest.raises(KeyError):
        export.merge_state(tensors, {"prototype_vectors": torch.zeros(1)})


def test_release_errors(tmp_path):
    state = _fake_state()
    with pytest.raises(KeyError, match="not in the checkpoint"):
        export.split_state(state, ["features.backbone.blocks.9.weight"])
    with pytest.raises(FileNotFoundError):
        export.read_release(tmp_path)
    out = export.write_release(tmp_path / "r", {"a": torch.zeros(1)}, {"method": "comfe"})
    (out / "config.json").write_text(json.dumps({"format_version": 99, "method": "comfe"}))
    with pytest.raises(ValueError, match="format_version"):
        export.read_release(out)


# ---------------------------------------------------------------------------
# Method-independent helpers
# ---------------------------------------------------------------------------

def test_helpers():
    tokens = torch.arange(2 * 16 * 3, dtype=torch.float32).reshape(2, 16, 3)
    grid = tokens_to_map(tokens)
    assert grid.shape == (2, 3, 4, 4) and torch.equal(grid[0, :, 1, 2], tokens[0, 6])
    with pytest.raises(ValueError):
        tokens_to_map(torch.zeros(1, 15, 3))

    torch.manual_seed(3)
    expected = torch.rand(4)
    torch.manual_seed(3)
    stub = VGGChannelStub(12)       # must not consume random numbers
    assert torch.equal(torch.rand(4), expected)
    assert str(stub).upper().startswith("VGG")
    assert [m for m in stub.modules() if isinstance(m, torch.nn.Conv2d)][-1].out_channels == 12

    prototypes = torch.randn(5, 7)
    view = ProtoLayerView(prototypes, similarity_method="l2")
    assert view.prototypes is prototypes and "prototypes" not in view.state_dict()
    with pytest.raises(ValueError):
        ProtoLayerView(torch.randn(5, 7, 1, 1))

    merged = merge_meta({"dataset": "CUB2011", "backbone": {"arch": "dinov2", "weights_dir": "/w"},
                         "model": {"num_classes": 200, "n_prototypes": 5}},
                        {"model": {"n_prototypes": 3}, "backbone": {"model_type": "base_reg"}})
    assert merged["model"] == {"num_classes": 200, "n_prototypes": 3}
    assert merged["backbone"] == {"arch": "dinov2", "weights_dir": "/w", "model_type": "base_reg"}

    args = backbone_args({"model_type": "small_reg"})
    assert (args.arch, args.model_type, args.weights) == ("dinov2", "small_reg", "") and args.weights_dir


def test_transforms_and_statistics():
    from PIL import Image
    from protoqpm.backbone import DATASET_STATS, IMAGENET_MEAN
    image = Image.new("RGB", (300, 200), (120, 30, 200))
    assert norm_stats("CUB2011")[0] == IMAGENET_MEAN
    mean, std = norm_stats("StanfordCars", "dataset")
    assert (mean, std) == DATASET_STATS["stanford_cars"]
    with pytest.raises(ValueError):
        norm_stats("CUB2011", "none")
    for resize in ("square", "center_crop"):
        assert eval_transform(224, mean, std, resize)(image).shape == (3, 224, 224)
    raw = eval_transform(64, normalize=False)(image)
    assert 0 <= raw.min() and raw.max() <= 1
    for augmentation in ("none", "feature_aug", "random_resized_crop"):
        assert train_transform(96, mean, std, augmentation)(image).shape == (3, 96, 96)
    with pytest.raises(ValueError):
        train_transform(96, mean, std, "mixup")


def test_protopool_schedule_and_regulariser():
    from competitors.protopool.train import GUMBEL_END, gumbel_scale, orthogonality_loss
    assert gumbel_scale(0, "geometric", 10, 70) == 0 and gumbel_scale(9, "geometric", 10, 70) == 0
    assert gumbel_scale(10, "geometric", 10, 70) == pytest.approx(2.0)
    assert gumbel_scale(45, "geometric", 10, 70) == pytest.approx(2.0 * 500 ** 0.5)
    assert gumbel_scale(80, "geometric", 10, 70) == GUMBEL_END
    assert gumbel_scale(0, "sqrt", 5, 15) == 0
    assert gumbel_scale(1, "sqrt", 5, 15) == pytest.approx(1e3 / 15 ** 0.5)
    assert gumbel_scale(15, "sqrt", 5, 15) == GUMBEL_END
    with pytest.raises(ValueError):
        gumbel_scale(0, "linear", 5, 15)

    distinct = torch.zeros(2, 4, 3)         # every slot of a class holds another prototype
    for slot in range(3):
        distinct[:, slot, slot] = 1
    assert orthogonality_loss(distinct).item() == pytest.approx(0, abs=1e-6)
    same = torch.zeros(2, 4, 3)
    same[:, 0, :] = 1
    assert orthogonality_loss(same).item() == pytest.approx(2, abs=1e-6)


def test_comfe_training_command(tmp_path):
    from competitors.comfe.train import hydra_overrides
    config = load_yaml_config(ROOT / "comfe" / "configs" / "training" / "cars.yaml",
                              [f"data.root={tmp_path}", "backbone.weights_dir=/w"])
    params = SimpleNamespace(dataset="StanfordCars", seed=5, out_dir=tmp_path / "run", epochs=50, batch_size=64,
                             img_size=224, num_classes=196)
    overrides = hydra_overrides(params, config)
    assert "+model/dataset=cars" in overrides and "+experiment=comfe_canonical_cars" in overrides
    assert f"model.dataset.data_dir={tmp_path.as_posix()}" in overrides and "seed=5" in overrides
    assert "model.networks.networks.base_clustering.num_classes=196" in overrides
    assert "model.networks.networks.base_clustering.num_classes_prototypes=588" in overrides
    assert "model.networks.networks.backbone.weights_dir=/w" in overrides
    for name in ("model/dataset/cars.yaml", "model/networks/canonical.yaml", "R/experiment/comfe_canonical_cars.yaml"):
        assert yaml.safe_load((ROOT / "comfe" / "hydra_overlay" / name).read_text())
    with pytest.raises(ValueError, match="data.root"):
        hydra_overrides(params, load_yaml_config(ROOT / "comfe" / "configs" / "training" / "cars.yaml",
                                                 ["data.root="]))


# ---------------------------------------------------------------------------
# The real models (need the fetched third-party code)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def vit_small(tmp_path_factory):
    """A randomly initialised DINOv2 ViT-S/14 with registers, saved like the public weight file."""
    from protoqpm.upstream.dinov2.models import vision_transformer as vits
    torch.manual_seed(0)
    model = vits.vit_small(patch_size=14, img_size=518, num_register_tokens=4, init_values=1e-5, block_chunks=0)
    path = tmp_path_factory.mktemp("weights") / "dinov2_vits14_reg4_random.pth"
    torch.save(model.state_dict(), path)
    yield {"arch": "dinov2", "model_type": "small_reg", "weights": str(path)}
    path.unlink()                   # 88 MB; pytest would keep it with the temporary folder


@pytest.fixture
def workdir(tmp_path):
    """Temporary folder that is emptied after the test (the checkpoints written there are large)."""
    yield tmp_path
    shutil.rmtree(tmp_path, ignore_errors=True)


SMALL_MODELS = {
    "protopnet": {"num_classes": 4, "prototype_shape": [8, 16, 1, 1], "img_size": 224},
    "protopool": {"num_classes": 4, "num_prototypes": 6, "num_descriptive": 2, "proto_depth": 16},
    "proto_non_param": {"num_classes": 4, "n_prototypes": 2},
    "comfe": {"num_classes": 4, "img_size": 224, "comfe_kwargs": {
        "n_img_prototypes": 3, "num_classes_prototypes": 8, "background_prototypes": 4, "patches": 16,
        "background_class": True, "transformer_layers": 1, "transformer_heads": 2, "use_xformers": False}},
}
# interpretable units: prototypes (ProtoPNet), pool size (ProtoPool), classes x prototypes
# (ProtoNonParam); ComFe: its class prototypes including those of the background class
UNITS = {"protopnet": 8, "protopool": 6, "proto_non_param": 8, "comfe": None}
REQUIRES = {"protopnet": ("protopnet", "proto_non_param"), "protopool": ("protopool", "proto_non_param"),
            "proto_non_param": ("proto_non_param",), "comfe": ("comfe",)}


def _meta(method, backbone):
    backbone = dict(backbone)
    if method != "comfe":
        backbone["block_expansion"] = {"enabled": True, "n_splits": 1 if method == "proto_non_param" else 3}
    return {"backbone": backbone, "model": dict(SMALL_MODELS[method])}


def _trained_checkpoint(method, meta, folder):
    """A stand-in for a training run: every non-backbone tensor is perturbed, then saved."""
    from competitors._common.adapter_base import adapter_class
    adapter = adapter_class(method)
    net = adapter.build(meta)
    frozen = set(adapter.frozen_backbone_keys(net))
    torch.manual_seed(1)
    with torch.no_grad():
        for key, value in net.state_dict().items():
            if key not in frozen and value.is_floating_point():
                value.add_(0.05 * torch.randn_like(value))
    folder.mkdir(parents=True, exist_ok=True)
    state = {key: value.clone() for key, value in net.state_dict().items()}
    if method == "comfe":           # ComFe checkpoints are Lightning checkpoints
        torch.save({"state_dict": state, "hyper_parameters": {}}, folder / "checkpoint.pth")
    else:
        torch.save(state, folder / "checkpoint.pth")
    (folder / "meta.json").write_text(json.dumps({**meta, "run": {"seed": 11}}))
    return folder / "checkpoint.pth", frozen


@pytest.mark.parametrize("method", [pytest.param(m, marks=needs_upstream(*REQUIRES[m])) for m in METHODS])
def test_model_export_and_reload(method, vit_small, workdir):
    tmp_path = workdir
    from competitors._common.adapter_base import adapter_class
    meta = _meta(method, vit_small)
    checkpoint, frozen = _trained_checkpoint(method, meta, tmp_path / "run")
    original = adapter_class(method).from_checkpoint(checkpoint).eval()

    summary = export.export_checkpoint(method, checkpoint, tmp_path / "release", dataset="CUB2011")
    tensors, config = export.read_release(tmp_path / "release")
    assert summary["tensors_removed"] == len(frozen) > 100 and not frozen & set(tensors)
    assert summary["bytes_after"] < summary["bytes_before"] / 2
    assert config["method"] == method and config["seed"] == 11 and config["num_classes"] == 4
    assert config["upstream"]["commit"] == upstream.read_pin(method)["commit"]
    assert len(config["backbone"]["weights_sha256"]) == 64
    # block expansion: the inserted blocks are trained and therefore released
    assert (config["kept"]["backbone_tensors"] > 0) == (method != "comfe")

    released = export.load_released(tmp_path / "release", weights=vit_small["weights"])
    torch.manual_seed(2)
    images = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        expected = original(images, ret_pre_feat_maps=True, with_feature_maps=True, with_final_features=True)
        actual = released(images, ret_pre_feat_maps=True, with_feature_maps=True, with_final_features=True)
        plain = released(images)
    assert len(plain) == 1 and all(torch.equal(a, b) for a, b in zip(actual, expected))
    logits, features, maps, pooled = actual
    units = UNITS[method] or released.comfe.head.cluster_class.shape[0]
    assert logits.shape == (2, 4) and torch.allclose(plain[0], logits, atol=1e-5)
    assert features.shape[0] == 2 and features.shape[2:] == (16, 16)
    assert maps.shape == (2, units, 16, 16) and pooled.shape == (2, units)
    assert released.proto_layer.prototypes.shape[0] >= units and released.num_classes == 4
    assert released.class_weight_matrix().shape == (4, units)

    # a changed backbone tensor must stop the export
    state = torch.load(checkpoint, weights_only=False)
    tensors_of = state["state_dict"] if method == "comfe" else state
    key = sorted(frozen)[0]
    tensors_of[key] = tensors_of[key] + 1
    torch.save(state, checkpoint)
    with pytest.raises(RuntimeError, match="differ from the public weights"):
        export.export_checkpoint(method, checkpoint, tmp_path / "release2")


@needs_upstream("protopnet", "protopool", "proto_non_param")
def test_block_expansion_keeps_the_backbone_function(vit_small):
    """Inserted blocks start as the identity, so the expanded backbone equals the public one."""
    from competitors._common.backbone import load_frozen_backbone
    from competitors.proto_non_param.expanded_backbone import build_expanded_backbone
    expanded = build_expanded_backbone(vit_small, n_splits=3).eval()
    assert len(expanded.dino.blocks) == 15 and not any(p.requires_grad for p in expanded.parameters())
    expanded.set_requires_grad()
    trainable = {name for name, p in expanded.dino.named_parameters() if p.requires_grad}
    assert trainable == set(expanded.learnable_param_names)
    assert {int(name.split(".")[1]) for name in trainable} == {4, 9, 14}

    images = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        tokens = expanded.forward_features(images)["x_norm_patchtokens"]
    assert tokens.shape == (1, 256, 384)
    # Same function as the backbone protoqpm loads from the same file, once the positional
    # embedding is interpolated the way the ProtoNonParam code does it (antialiased, no offset).
    reference = load_frozen_backbone(vit_small).model
    reference.interpolate_antialias, reference.interpolate_offset = True, 0.0
    with torch.no_grad():
        public_tokens = reference.forward_features(images)["x_norm_patchtokens"]
    assert torch.allclose(tokens, public_tokens, atol=1e-4)


@needs_upstream("protopool", "proto_non_param")
def test_protopool_training_draws_the_plain_backbone_first(vit_small):
    """A seed gives the head it gets when the plain backbone is constructed before the model."""
    from competitors.proto_non_param.expanded_backbone import draw_plain_backbone_init
    from competitors.protopool.build import build_protopool
    from protoqpm.upstream.dinov2.models import vision_transformer as vits

    def head(prepare):
        torch.manual_seed(3)
        prepare()
        return build_protopool(backbone=vit_small, **SMALL_MODELS["protopool"]).state_dict()

    reference = head(lambda: vits.vit_small(patch_size=14, img_size=518, num_register_tokens=4,
                                            init_values=1e-5, block_chunks=0))
    drawn = head(lambda: draw_plain_backbone_init(vit_small))
    assert all(torch.equal(drawn[key], reference[key]) for key in reference)
    assert not torch.equal(head(lambda: None)["prototype_vectors"], reference["prototype_vectors"])


@needs_upstream("protopool")
def test_protopool_push_and_loss(vit_small):
    from competitors.protopool.adapter import ProtoPoolAdapter
    from competitors.protopool.train import push_prototypes
    upstream.use_upstream("protopool")
    net = ProtoPoolAdapter.build(_meta("protopool", vit_small)).eval()
    torch.manual_seed(0)
    images, labels = torch.randn(4, 3, 224, 224), torch.tensor([0, 1, 2, 3])
    push_prototypes(net, [(images, labels)], torch.device("cpu"))
    with torch.no_grad():
        features = net.conv_features(images).permute(0, 2, 3, 1).reshape(-1, 16)
    used = {int(p) for slots in net.get_map_class_to_prototypes() for p in slots}
    for proto in range(6):
        vector = net.prototype_vectors[proto].flatten()
        if proto in used:       # a pushed prototype is one of the training patches
            assert (features - vector).abs().sum(dim=1).min() < 1e-5
        else:
            assert torch.count_nonzero(vector) == 0


# ---------------------------------------------------------------------------
# Interpretability metrics (competitors/metrics.py)
# ---------------------------------------------------------------------------

class _Tokens(torch.nn.Module):
    """Stand-in for a frozen backbone: images -> (patch tokens on a side x side grid, None)."""

    def __init__(self, side, dim, seed):
        super().__init__()
        self.side = side
        self.mix = torch.nn.Parameter(torch.randn(3, dim, generator=torch.Generator().manual_seed(seed)))

    def forward(self, images):
        pooled = torch.nn.functional.adaptive_avg_pool2d(images, self.side)      # (B, 3, side, side)
        return pooled.flatten(2).transpose(1, 2) @ self.mix, None


class _ToyAdapter(torch.nn.Module):
    """The adapter interface on a 4 x 4 grid: 5 prototypes in 6 dimensions, 3 classes."""

    def __init__(self, prototypes=True):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.features = _Tokens(4, 6, seed=1)
        self.prototypes = torch.randn(5, 6, generator=g)
        self.proto_layer = ProtoLayerView(self.prototypes) if prototypes else None
        self.selection = None if prototypes else torch.arange(6)
        self.num_classes = 3
        self.weight = torch.tensor([[1.0, 1, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 0, 1, 1]])

    def class_weight_matrix(self):
        return self.weight

    def grounding_decision_matrix(self):
        return self.weight + 0.5

    def forward(self, x, *, with_feature_maps=False, with_final_features=False, ret_pre_feat_maps=False):
        tokens = self.features(x)[0]                                              # (B, 16, 6)
        feats = tokens.transpose(1, 2).reshape(len(x), 6, 4, 4)
        maps = (torch.nn.functional.normalize(tokens, dim=-1)
                @ torch.nn.functional.normalize(self.prototypes, dim=-1).t()).transpose(1, 2).reshape(len(x), 5, 4, 4)
        pooled = maps.flatten(2).max(dim=2).values
        out = [pooled @ self.weight.t()]
        out += [feats] if ret_pre_feat_maps else []
        out += [maps] if with_feature_maps else []
        out += [pooled] if with_final_features else []
        return out


def _toy_loaders():
    g = torch.Generator().manual_seed(3)
    make = lambda n: torch.utils.data.DataLoader(torch.utils.data.TensorDataset(
        torch.randn(n, 3, 32, 32, generator=g), torch.arange(n) % 3), batch_size=5)
    return make(12), make(6)


def test_metrics_of_an_adapter_are_the_protoqpm_metrics():
    """competitors.metrics hands the adapter's tensors to protoqpm.metrics, in the documented roles."""
    from protoqpm import metrics as M
    from competitors.metrics import compute_metrics
    adapter, backbone, reference = _ToyAdapter(), _Tokens(4, 7, seed=2), _Tokens(3, 4, seed=4)
    train, test = _toy_loaders()
    gt = torch.rand(3, 3, generator=torch.Generator().manual_seed(5)).numpy()
    out = compute_metrics(adapter, train, test, torch.device("cpu"), backbone=backbone, reference=reference,
                          class_sim_gt=gt, sid_ks=(2, 5), bps=2000)

    images, labels = train.dataset.tensors
    with torch.no_grad():
        _, feats, maps, pooled = adapter(images, ret_pre_feat_maps=True, with_feature_maps=True,
                                         with_final_features=True)
        tokens = backbone(images)[0].reshape(-1, 7)
        ref = M.reference_rows(reference(images)[0], (4, 4))
    rows = feats.permute(0, 2, 3, 1).reshape(-1, 6)
    ci = M.ClassIndependence(3)
    ci.update(pooled, labels)
    assert {k: out[k] for k in ci.compute()} == pytest.approx(ci.compute())
    for key, y in (("linear_cka", rows), ("linear_cka_prototype_maps", maps.permute(0, 2, 3, 1).reshape(-1, 5))):
        cka = M.StreamingLinearCKA(7, y.shape[1])
        cka.update(tokens, y)
        assert out[key] == pytest.approx(cka.compute(), abs=1e-6)
    expected = M.simulability(rows.half(), adapter.prototypes, ref, 2000)
    assert {k: out[k] for k in expected} == pytest.approx(expected)
    assert out["structural_grounding"] == pytest.approx(M.structural_grounding(adapter.weight, gt))
    assert out["structural_grounding_decision"] == pytest.approx(M.structural_grounding(adapter.weight + 0.5, gt))
    assert "sid_max@2" in out and "sid_max@5" not in out and 0 <= out["accuracy"] <= 1

    # what is not given is skipped
    bare = compute_metrics(adapter, train, test, torch.device("cpu"))
    assert not {"linear_cka", "simulability", "structural_grounding"} & set(bare) and "class_independence" in bare

    # units that are channels (no prototype vectors): the raw channel value is the activation
    channels = _ToyAdapter(prototypes=False)
    out = compute_metrics(channels, train, test, torch.device("cpu"), reference=reference, bps=2000)
    expected = M.feature_simulability(rows.half(), range(6), ref, 2000)
    assert {k: out[k] for k in expected} == pytest.approx(expected)


def test_metrics_class_similarity_inputs(tmp_path):
    import numpy as np
    from competitors.metrics import class_similarity
    assert class_similarity(None, None) is None
    np.save(tmp_path / "sim.npy", np.eye(3))
    assert class_similarity(None, str(tmp_path / "sim.npy")).shape == (3, 3)
    with pytest.raises(FileNotFoundError, match="attribute"):
        class_similarity(str(tmp_path), None)


@pytest.mark.parametrize("method,unit_space", [
    pytest.param(m, u, marks=needs_upstream(*REQUIRES[m]))
    for m, u in [("protopnet", None), ("protopool", None), ("proto_non_param", None), ("comfe", "backbone"),
                 ("comfe", "deployed")]])
def test_metrics_on_the_real_models(method, unit_space, vit_small, workdir):
    from competitors._common.adapter_base import adapter_class
    from competitors._common.backbone import load_frozen_backbone
    from competitors.metrics import compute_metrics
    checkpoint, _ = _trained_checkpoint(method, _meta(method, vit_small), workdir / "run")
    config = {"model": {"comfe_unit_space": unit_space}} if unit_space else None
    adapter = adapter_class(method).from_checkpoint(checkpoint, config).eval()
    g = torch.Generator().manual_seed(0)
    make = lambda n: torch.utils.data.DataLoader(torch.utils.data.TensorDataset(
        torch.randn(n, 3, 224, 224, generator=g), torch.arange(n) % 4), batch_size=4)
    out = compute_metrics(adapter, make(8), make(4), torch.device("cpu"), backbone=load_frozen_backbone(vit_small),
                          reference=_Tokens(14, 8, seed=1), sid_ks=(2,), bps=500)
    for key in ("class_independence", "class_independence_min", "linear_cka", "linear_cka_prototype_maps",
                "simulability", "accuracy"):
        assert key in out and out[key] == out[key], key        # present and not NaN
    assert 0 <= out["linear_cka"] <= 1 + 1e-6 and abs(out["simulability"]) <= 1 + 1e-6
    if method == "comfe":
        # in the backbone unit space the features are the frozen backbone tokens themselves
        assert (out["linear_cka"] == pytest.approx(1.0, abs=1e-4)) == (unit_space == "backbone")
        assert (adapter.proto_layer is None) == (unit_space == "deployed")


def test_released_names(monkeypatch, tmp_path):
    from competitors import export
    name = "baselines/protopnet/dinov2_base_reg/cub/seed_2847391"
    assert export.is_released_name(name) and export.is_release(name)
    for bad in ("baselines/dino_qpm/dinov2_base_reg/cub/50_5/seed_1", "protopnet/dinov2_base_reg/cub/seed_1",
                "baselines/protopnet/dinov2_base_reg/cub/seed_x", "dinov2_base_reg/cub/200_6/seed_2847391"):
        assert not export.is_released_name(bad)
    with pytest.raises(ValueError):
        export.download("not/a/name")
    # a released name is downloaded file by file into one folder, which release_paths then reads
    folder = tmp_path / name
    export.write_release(folder, {"w": torch.zeros(2)}, {"method": "protopnet"})
    calls = []
    monkeypatch.setattr(export, "download", lambda n: calls.append(n) or folder)
    weights, config = export.release_paths(name)
    assert calls == [name] and weights == folder / export.WEIGHTS_NAME and config == folder / export.CONFIG_NAME
