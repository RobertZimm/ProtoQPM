"""The prototype-free baselines: DINO-QPM and the linear probe."""
import json

import pytest
import torch
import yaml

from protoqpm import hub, losses
from protoqpm.config import load_config
from protoqpm.converter import check_supported, convert, legacy_to_config
from protoqpm.evaluate import reference_config
from protoqpm.model import ProtoQPM
from protoqpm.train import final_stage, load_checkpoint, run

from test_protoqpm import _gurobi_available, _write_fake_cache

C, D, K = 200, 768, 8


def _dino_qpm(**kw):
    return ProtoQPM(num_classes=5, in_dim=24, n_layers=3, hidden_size=32, n_features=16, activation="relu",
                    use_prototypes=False, **kw)


def test_prototype_free_head():
    model = _dino_qpm().eval()
    tokens = torch.randn(3, 10, 24)
    out = model(tokens)
    x = model.mlp(tokens)  # all tokens pass the adapter
    assert model.prototypes is None and "prototypes" not in model.state_dict()
    assert out.logits.shape == (3, 5) and out.maps.shape == (3, 16, 9) and out.embeddings.shape == (3, 9, 16)
    assert torch.equal(out.embeddings, x[:, :-1]) and torch.equal(out.maps, x[:, :-1].transpose(1, 2))
    assert torch.allclose(out.scores, x[:, :-1].mean(1)) and torch.equal(out.head_input, out.scores)
    assert torch.allclose(out.logits, model.classifier(out.scores))
    assert torch.equal(model.embed(tokens), out.embeddings)

    sel, weight = torch.tensor([1, 4, 7]), torch.eye(5, 3)
    mean, std = torch.randn(3), torch.rand(3) + 0.5
    model.make_sparse(sel, weight, mean, std)
    out = model(tokens)
    assert model.is_sparse and torch.allclose(out.logits, ((out.scores[:, sel] - mean) / std) @ weight.t())

    with_global = _dino_qpm(feature_vector="global_token").eval()
    assert torch.allclose(with_global(tokens).scores, with_global.mlp(tokens)[:, -1])
    with pytest.raises(ValueError, match="feature_vector"):
        _dino_qpm(feature_vector="cls")


def test_prototype_free_head_trains_on_all_tokens():
    """As in DINO-QPM the global token passes the adapter, so it is part of the BatchNorm statistics."""
    model = _dino_qpm().train()
    tokens = torch.randn(4, 10, 24)
    other = tokens.clone()
    other[:, -1] += 10
    assert not torch.allclose(model(tokens).scores, model(other).scores)
    out = model(tokens)
    assert not torch.equal(out.head_input, out.scores)  # dense-stage dropout
    out.logits.sum().backward()
    assert model.mlp[0].weight.grad is not None


def test_linear_probe_head():
    probe = ProtoQPM(num_classes=5, in_dim=24, n_layers=0, use_prototypes=False, feature_vector="global_token",
                     dropout=0.0)
    tokens = torch.randn(3, 10, 24)
    out = probe(tokens)
    assert set(probe.state_dict()) == {"classifier.weight", "classifier.bias"}
    assert torch.allclose(out.logits, tokens[:, -1] @ probe.classifier.weight.t() + probe.classifier.bias)
    assert out.maps.shape == (3, 24, 9)
    mean = ProtoQPM(num_classes=5, in_dim=24, n_layers=0, use_prototypes=False)
    assert torch.allclose(mean(tokens).scores, tokens[:, :-1].mean(1))


def test_defaults_keep_the_prototype_head():
    """The new arguments do not change how a ProtoQPM model is built (same parameters, same random draws)."""
    torch.manual_seed(0)
    a = ProtoQPM(num_classes=3, in_dim=8, hidden_size=12, n_features=6, n_prototypes=5)
    torch.manual_seed(0)
    b = ProtoQPM(num_classes=3, in_dim=8, hidden_size=12, n_features=6, n_prototypes=5, use_prototypes=True,
                 feature_vector="global_token")
    assert list(a.state_dict()) == list(b.state_dict()) and "prototypes" in a.state_dict()
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    cfg = load_config(None)
    assert cfg.model.use_prototypes and cfg.qpm.use_qpm and final_stage(cfg) == "projection"
    assert cfg.dense.fdl_weight == cfg.finetune.fdl_weight == cfg.finetune.l1_fm_weight == 0
    with pytest.raises(ValueError, match="feature_vector"):
        load_config(None, ["model.feature_vector=cls"])


def test_feature_losses():
    b, k, n, c = 4, 6, 9, 5
    maps = torch.rand(b, k, n, requires_grad=True)
    feats = maps.mean(-1)
    logits = torch.randn(b, c)
    weight = torch.randn(c, k)

    # feature diversity, written out per sample
    expected = 0.0
    for i in range(b):
        w = weight[logits[i].argmax()].abs()
        w = w / (w.norm() + 1e-5)
        scaled = torch.softmax(maps[i], dim=-1) * (feats[i] / feats[i].max())[:, None] * w[:, None]
        expected = expected - scaled.max(dim=0).values.sum() / b
    loss = losses.feature_diversity(maps, feats, logits, weight)
    assert torch.allclose(loss, expected, atol=1e-6) and -n <= loss.item() < 0
    loss.backward()
    assert maps.grad is not None

    # features that peak on different patches give a lower loss than features sharing one patch
    peaked = torch.full((1, 3, 3), -1e4)
    peaked[0, torch.arange(3), torch.arange(3)] = 1e4
    same = torch.full((1, 3, 3), -1e4)
    same[0, :, 0] = 1e4
    args = (torch.ones(1, 3), torch.tensor([[1.0, 0.0]]), torch.ones(2, 3))
    assert losses.feature_diversity(peaked, *args) < losses.feature_diversity(same, *args)

    assert torch.allclose(losses.l1_feature_maps(maps), maps.abs().mean())
    v = torch.tensor([[1.0, -2.0, 4.0], [0.5, 0.5, 0.0]])
    assert torch.allclose(losses.l1_feature_vector(v), torch.tensor(8.0 / 6))
    assert torch.allclose(losses.l1_feature_vector(v, norm_with_max=True),
                          torch.tensor((0.25 + 0.5 + 1 + 1 + 1 + 0) / 6))


# ---------------------------------------------------------------------------
# Converter
# ---------------------------------------------------------------------------

def _legacy_cfg(probe=False):
    """The config of a legacy DINO-QPM run (or linear-probe run), reduced to the keys that matter."""
    cfg = {
        "arch": "dinov2", "model_type": "base_reg", "dataset": "CUB2011", "sldd_mode": "qpm",
        "use_prototypes": False, "seed": 3, "mlp": True, "ft": True,
        "data": {"img_size": 224, "crop": True},
        "model": {"n_layers": 4, "hidden_size": 32, "n_features": 16, "use_batch_norm": True,
                  "use_dropout": False, "activation": "relu", "arch": "linear", "arch_type": "normal",
                  "feat_vec_type": "avg_pooling", "feature_maps_focus": "above_mean_mask", "masking": None,
                  "residual": False, "scale_feat_vec": False, "use_prototypes": False},
        "dense": {"epochs": 10, "batch_size": 32, "start_lr": 0.001, "weight_decay": 0.0007, "dropout": 0.2,
                  "fdl": 0.5, "l1_fm_weight": 0, "l1_fv_weight": 0, "norm_with_max": True, "rpl_weight": 0},
        "finetune": {"n_features": K, "n_per_class": 2, "epochs": 25, "start_lr": 0.005, "weight_decay": 0.0008,
                     "batch_size": 16, "mip_gap": 0.005, "time_limit": 10800, "fdl": 1, "l1_fm_weight": 5,
                     "l1_fv_weight": 1, "norm_with_max": False, "cofs_weight": 0, "rpl_weight": 0,
                     "dropout": 0, "retrain_normalisation": False},
        "projection": "???",
    }
    if probe:
        cfg.update(mlp=False, ft=False)
        cfg["model"].update(n_layers=0, feat_vec_type="auto")
        cfg["dense"]["fdl"] = 0
    return cfg


def _to_legacy(state):
    return {("seq." + k[4:] if k.startswith("mlp.") else "sldd_layer." + k[11:]): v for k, v in state.items()}


def test_convert_dino_qpm(tmp_path):
    run_dir = tmp_path / "dense_dataset-CUB2011_abc" / "3"
    ft = run_dir / "ft" / "finetune_def"
    (ft / "qpm_constants_saved").mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(_legacy_cfg()))
    (ft / "config.yaml").write_text(yaml.safe_dump(_legacy_cfg()))
    model = ProtoQPM(num_classes=C, in_dim=D, n_layers=4, hidden_size=32, n_features=16, activation="relu",
                     use_prototypes=False)
    with torch.no_grad():  # non-trivial BatchNorm statistics
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm1d):
                m.running_mean.normal_()
                m.running_var.uniform_(0.5, 2)
    model.eval()
    torch.save(_to_legacy(model.state_dict()), run_dir / "Trained_DenseModel.pth")
    sel = torch.randperm(16)[:K]
    weight = torch.rand(C, K) > 0.7
    mean, std = torch.randn(K), torch.rand(K) + 0.5
    torch.save(sel.numpy(), ft / "qpm_constants_saved/sel.pt")  # the legacy files: an array and a bool matrix
    torch.save(weight, ft / "qpm_constants_saved/weight.pt")
    legacy = {k: v for k, v in _to_legacy(model.state_dict()).items() if k.startswith("seq.")}
    legacy.update({"sldd_layer.layer.weight": weight.float(), "sldd_layer.mean": mean, "sldd_layer.std": std})
    torch.save(legacy, ft / f"qpm_{K}_2_FinetunedModel.pth")
    x = torch.randn(2, 17, D)

    dense, ckpt = load_checkpoint(convert(run_dir / "Trained_DenseModel.pth", tmp_path / "dense.pth"))
    assert not dense.is_sparse and not dense.use_prototypes and torch.equal(dense(x).logits, model(x).logits)
    cfg = ckpt["config"]
    assert cfg["model"]["use_prototypes"] is False and cfg["model"]["feature_vector"] == "patch_mean"
    assert cfg["model"]["n_layers"] == 4 and cfg["model"]["activation"] == "relu"
    assert cfg["dense"]["fdl_weight"] == 0.5 and cfg["dense"]["l1_fv_norm_with_max"] is True
    assert cfg["finetune"]["fdl_weight"] == 1.0 and cfg["finetune"]["l1_fm_weight"] == 5.0
    assert cfg["finetune"]["l1_fv_weight"] == 1.0 and cfg["finetune"]["pg_weight"] == 0.0
    assert cfg["qpm"]["use_qpm"] and not cfg["projection"]["use_projection"]
    assert cfg["qpm"]["n_prototypes_selected"] == K and cfg["experiment"]["seed"] == 3

    out = convert(run_dir, tmp_path / "final.safetensors")  # run folder -> the finetuned model
    final, ckpt = load_checkpoint(out)
    model.make_sparse(sel, weight.float(), mean, std)
    assert final.is_sparse and not ckpt["projected"] and ckpt["prototypes"] is None
    assert torch.allclose(final(x).logits, model(x).logits, atol=1e-6)
    assert torch.equal(final.selection, sel) and len(ckpt["class_names"]) == C
    assert ckpt["converted_from"] == f"qpm_{K}_2_FinetunedModel.pth"


def test_convert_linear_probe(tmp_path):
    run_dir = tmp_path / "dense_dataset-CUB2011_abc" / "3"
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(_legacy_cfg(probe=True)))
    weight, bias = torch.randn(C, D), torch.randn(C)
    torch.save({"sldd_layer.weight": weight, "sldd_layer.bias": bias}, run_dir / "Trained_DenseModel.pth")
    probe, ckpt = load_checkpoint(convert(run_dir, tmp_path / "probe.safetensors"))
    x = torch.randn(2, 17, D)
    assert torch.allclose(probe(x).logits, x[:, -1] @ weight.t() + bias, atol=1e-5)
    cfg = ckpt["config"]
    assert cfg["model"]["n_layers"] == 0 and cfg["model"]["feature_vector"] == "global_token"
    assert cfg["model"]["use_prototypes"] is False and cfg["qpm"]["use_qpm"] is False
    assert cfg["dense"]["dropout"] == 0.0 and cfg["dense"]["epochs"] == 10 and ckpt["in_dim"] == D
    probe.train()  # no dropout: training and evaluation mode agree
    assert torch.allclose(probe(x).logits, x[:, -1] @ weight.t() + bias, atol=1e-5)

    no_cls = _legacy_cfg(probe=True)  # a backbone without a CLS token: "auto" is the patch mean
    no_cls.update(arch="siglip2", model_type="base")
    assert legacy_to_config(no_cls).model.feature_vector == "patch_mean"


def test_unsupported_baselines_are_refused(tmp_path):
    bad = _legacy_cfg()
    bad["model"]["feat_vec_type"] = "mean_avg_pooling"
    with pytest.raises(ValueError, match="feat_vec_type"):
        check_supported(bad)
    bad = _legacy_cfg()
    bad["model"]["arch_type"] = "concat"
    with pytest.raises(ValueError, match="arch_type"):
        check_supported(bad)
    bad = _legacy_cfg()
    bad["model"]["scale_feat_vec"] = True
    with pytest.raises(ValueError, match="scale_feat_vec"):
        check_supported(bad)
    # a prototype checkpoint under a prototype-free config
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config.yaml").write_text(yaml.safe_dump(_legacy_cfg(probe=True)))
    torch.save({"sldd_layer.weight": torch.randn(C, D), "sldd_layer.bias": torch.randn(C),
                "proto_layer.prototypes": torch.randn(4, D)}, run_dir / "Trained_DenseModel.pth")
    with pytest.raises(KeyError, match="prototype"):
        convert(run_dir, tmp_path / "x.pth")


# ---------------------------------------------------------------------------
# Released names
# ---------------------------------------------------------------------------

def test_baseline_names():
    for name in ("baselines/dino_qpm/dinov2_base_reg/cub/50_5/seed_2847391",
                 "baselines/dino_qpm/dinov2_base_reg/imagenet/50_5/seed_6190452/dense",
                 "baselines/linear_probe/dinov2_base_reg/cars/seed_2847391",
                 "dinov2_base_reg/cub/200_6/seed_2847391", "dinov3_base/cars/100_5/seed_3748291/finetune"):
        assert hub.is_released_name(name), name
    for name in ("baselines/dino_qpm/dinov2_base_reg/cub/seed_2847391",            # no budget
                 "baselines/dino_qpm/dinov2_base_reg/cub/50_5/seed_2847391/finetune",
                 "baselines/linear_probe/dinov2_base_reg/cub/50_5/seed_2847391",   # the probe has no budget
                 "baselines/linear_probe/dinov2_base_reg/cub/seed_2847391/dense",
                 "baselines/protopnet/dinov2_base_reg/cub/seed_2847391",
                 "dino_qpm/dinov2_base_reg/cub/50_5/seed_2847391",
                 "dinov2_base_reg/cub/200_6/seed_2847391/dense", "runs/cub/final.pth"):
        assert not hub.is_released_name(name), name
    with pytest.raises(FileNotFoundError, match="baselines/linear_probe"):
        hub.resolve("baselines/linear_probe/cub/seed_1")
    with pytest.raises(ValueError, match="baselines/dino_qpm"):
        hub.download("not/a/name")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _overrides(tmp_path, name):
    return [f"experiment.output_dir={json.dumps(str(tmp_path / 'runs'))}", f"experiment.name={name}",
            "experiment.device=cpu", f"data.cache_dir={json.dumps(str(tmp_path / 'cache'))}",
            f"data.root={json.dumps(str(tmp_path))}", "data.num_workers=0"]


def test_shipped_baseline_configs():
    from pathlib import Path
    configs = Path(__file__).parents[1] / "configs"
    cfg = load_config(configs / "dino_qpm_cub.yaml")
    assert not cfg.model.use_prototypes and cfg.model.n_layers == 4 and final_stage(cfg) == "finetune"
    assert (cfg.dense.epochs, cfg.dense.fdl_weight, cfg.finetune.epochs) == (10, 0.5, 25)
    assert (cfg.finetune.fdl_weight, cfg.finetune.l1_fm_weight, cfg.finetune.l1_fv_weight) == (1.0, 5.0, 1.0)
    assert (cfg.qpm.n_prototypes_selected, cfg.qpm.n_prototypes_per_class) == (50, 5)
    cfg = load_config(configs / "linear_probe_cub.yaml")
    assert cfg.model.n_layers == 0 and cfg.model.feature_vector == "global_token" and final_stage(cfg) == "dense"


def test_linear_probe_pipeline(tmp_path):
    cfg = load_config(None, _overrides(tmp_path, "probe") + [
        "model.use_prototypes=false", "model.feature_vector=global_token", "model.n_layers=0",
        "dense.epochs=3", "dense.dropout=0.0", "qpm.use_qpm=false", "metrics.sid_ks=[2]",
        "data.dataset=imagefolder"])
    _write_fake_cache(cfg, True, 12)
    _write_fake_cache(cfg, False, 4)
    _write_fake_cache(reference_config(cfg), True, 12, n_tokens=10, dim=8, seed=5)  # 3x3 reference grid
    results = run(cfg)
    assert set(results) == {"dense_test_acc", "dense_minutes", "final_test_acc", "final_model", "metrics"}
    # the metrics of the dense model, with every backbone dimension as a unit
    probe = results["metrics"]["dense"]
    assert set(results["metrics"]) == {"dense"} and probe["linear_cka"] == pytest.approx(1.0)
    assert {"class_independence", "sid_max@2", "simulability"} <= set(probe)
    assert results["final_test_acc"] == results["dense_test_acc"] > 50
    assert results["final_model"] == str(cfg.run_dir / "Trained_DenseModel.pth")
    assert not any((cfg.run_dir / "ft").iterdir())
    model, _ = load_checkpoint(results["final_model"])
    assert not model.is_sparse and set(model.state_dict()) == {"classifier.weight", "classifier.bias"}
    assert run(cfg) == results  # resuming does not redo anything


def test_dino_qpm_dense_stage(tmp_path):
    """The dense stage with the feature diversity loss (no Gurobi needed)."""
    cfg = load_config(None, _overrides(tmp_path, "dq") + [
        "model.use_prototypes=false", "model.n_layers=2", "model.activation=relu", "model.hidden_size=32",
        "model.n_features=16", "dense.epochs=2", "dense.fdl_weight=0.5", "dense.l1_fv_weight=0.1",
        "dense.l1_fm_weight=0.1"])
    _write_fake_cache(cfg, True, 12)
    _write_fake_cache(cfg, False, 4)
    results = run(cfg, stages=("dense",))
    assert "dense_test_acc" in results and "final_test_acc" not in results
    header = (cfg.run_dir / "training_logs_dense.csv").read_text().splitlines()[0].split(",")
    assert {"ce", "fdl", "l1_fm", "l1_fv"} <= set(header)


def test_dino_qpm_finetune_and_metrics(tmp_path):
    """finetune and metrics under a given selection (the files of the qpm stage, written by hand: no Gurobi)."""
    from protoqpm.train import run_paths
    cfg = load_config(None, _overrides(tmp_path, "dq") + [
        "model.use_prototypes=false", "model.n_layers=2", "model.activation=relu", "model.hidden_size=32",
        "model.n_features=8", "dense.epochs=2", "dense.fdl_weight=0.5", "finetune.epochs=2",
        "finetune.fdl_weight=1.0", "finetune.l1_fm_weight=5.0", "finetune.l1_fv_weight=1.0",
        "finetune.cofs_weight=0.0", "qpm.n_prototypes_selected=4", "qpm.n_prototypes_per_class=2",
        "data.dataset=imagefolder"])
    _write_fake_cache(cfg, True, 12)
    _write_fake_cache(cfg, False, 4)
    _write_fake_cache(reference_config(cfg), True, 12, n_tokens=10, dim=8, seed=5)  # 3x3 reference grid
    run(cfg, stages=("dense",))
    qpm_dir = run_paths(cfg)["qpm_dir"]
    qpm_dir.mkdir(parents=True)
    torch.save(torch.tensor([0, 2, 5, 7]), qpm_dir / "sel.pt")
    torch.save({"mean": torch.zeros(8), "std": torch.ones(8)}, qpm_dir / "qpm_stats.pt")
    torch.save(torch.tensor([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]]).float(), qpm_dir / "weight.pt")
    results = run(cfg, stages=("finetune", "projection", "metrics"))
    assert results["final_test_acc"] == results["finetune_test_acc"]
    assert results["final_model"] == str(cfg.run_dir / "ft/qpm_4_2_FinetunedModel.pth")
    assert not (cfg.run_dir / "ft/projection").exists() and "projection_test_acc" not in results
    model, ckpt = load_checkpoint(results["final_model"])
    assert model.is_sparse and model.selection.tolist() == [0, 2, 5, 7] and not ckpt.get("projected")
    assert set(results["metrics"]) == {"finetune"}
    assert {"linear_cka", "class_independence", "simulability"} <= set(results["metrics"]["finetune"])
    assert abs(results["metrics"]["finetune"]["simulability"]) <= 1 + 1e-6
    header = (cfg.run_dir / "ft/training_logs_finetune.csv").read_text().splitlines()[0].split(",")
    assert {"ce", "fdl", "l1_fm", "l1_fv"} <= set(header) and "pg" not in header


@pytest.mark.skipif(not _gurobi_available(), reason="no usable Gurobi license")
def test_dino_qpm_pipeline(tmp_path):
    cfg = load_config(None, _overrides(tmp_path, "dq") + [
        "model.use_prototypes=false", "model.n_layers=2", "model.activation=relu", "model.hidden_size=32",
        "model.n_features=8", "dense.epochs=3", "dense.fdl_weight=0.5", "finetune.epochs=2",
        "finetune.fdl_weight=1.0", "finetune.l1_fm_weight=5.0", "finetune.l1_fv_weight=1.0",
        "finetune.cofs_weight=0.0", "qpm.n_prototypes_selected=4", "qpm.n_prototypes_per_class=2",
        "qpm.time_limit=30.0"])  # projection.use_projection and finetune.pg_weight stay at their defaults
    _write_fake_cache(cfg, True, 12)
    _write_fake_cache(cfg, False, 4)
    import numpy as np
    (tmp_path / "images.txt").write_text("")
    (tmp_path / "attributes").mkdir()
    (tmp_path / "attributes/class_attribute_labels_continuous.txt").write_text(
        "\n".join(" ".join(str(v) for v in row) for row in np.random.RandomState(0).rand(3, 5)))
    results = run(cfg)
    assert results["final_test_acc"] == results["finetune_test_acc"]
    assert results["final_model"] == str(cfg.run_dir / "ft/qpm_4_2_FinetunedModel.pth")
    assert not (cfg.run_dir / "ft/projection").exists()
    model, ckpt = load_checkpoint(results["final_model"])
    assert model.is_sparse and len(model.selection) == 4 and (model.classifier.weight.sum(1) == 2).all()
    assert set(results["metrics"]) == {"finetune"} and "simulability" not in results["metrics"]["finetune"]
    assert "linear_cka" in results["metrics"]["finetune"]
    header = (cfg.run_dir / "ft/training_logs_finetune.csv").read_text().splitlines()[0].split(",")
    assert {"ce", "fdl", "l1_fm", "l1_fv"} <= set(header) and "pg" not in header


def test_feature_simulability_scores_the_raw_channel_value():
    """Without prototype vectors a unit is a channel; its activation is the channel's value."""
    from protoqpm import metrics
    g = torch.Generator().manual_seed(0)
    patches = torch.randn(3000, 6, generator=g)
    reference = torch.nn.functional.normalize(torch.randn(3000, 8, generator=g), dim=1)
    # a prototype that is a signed unit vector reads the same channel up to the patch norm
    plain = torch.nn.functional.normalize(patches, dim=1)
    by_channel = metrics.feature_simulability(plain, [1, 4], reference, bps=1000)
    by_prototype = metrics.simulability(patches, torch.eye(6)[[1, 4]], reference, bps=1000)
    assert by_channel == by_prototype
    # the sign matters: no rectification, so the negated channel ranks the patches the other way round
    assert metrics.feature_simulability(-plain, [1], reference, bps=1000) != \
        metrics.feature_simulability(plain, [1], reference, bps=1000)
    one = metrics.feature_simulability(plain, [2], reference, bps=1000)
    assert one["simulability"] == one["simulability_min"] == one["simulability_max"]
