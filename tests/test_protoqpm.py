"""Fast tests on synthetic cached features (no backbone download, no GPU).

The pipeline test needs a working Gurobi license; the size-limited license
shipped with recent ``gurobipy`` wheels is enough for the tiny problem here.
"""
import json
import sys
import numpy as np
import pytest
import torch
import yaml

from protoqpm import losses
from protoqpm.config import DEFAULT_YAML, Config, from_dict, load_config
from protoqpm.data import cache_dir
from protoqpm.model import ProtoQPM
from protoqpm.train import load_checkpoint, run


def test_default_yaml_matches_schema():
    with open(DEFAULT_YAML) as f:
        assert from_dict(yaml.safe_load(f)).to_dict() == Config().to_dict()


def test_overrides_and_validation(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text('finetune:\n  epochs: 3\n  weight_decay: 1e-3\ndata:\n  root: "/data"\nmodel:\n')
    cfg = load_config(path, ["finetune.start_lr=1", "experiment.name=abc"])
    assert cfg.finetune.epochs == 3 and cfg.finetune.start_lr == 1.0 and cfg.experiment.name == "abc"
    assert cfg.finetune.weight_decay == 1e-3  # YAML 1.1 reads 1e-3 as a string; it is coerced
    assert load_config(None, ["finetune.start_lr=1e-4"]).finetune.start_lr == 1e-4
    with pytest.raises(KeyError):
        load_config(None, ["finetune.epoch=3"])
    with pytest.raises(TypeError):
        load_config(None, ["finetune.epochs=abc"])
    with pytest.raises(ValueError, match="pooling_type"):
        load_config(None, ["model.pooling_type=median"])
    assert load_config(None, ["model.feature_maps_focus=null"]).model.feature_maps_focus == "none"
    assert from_dict(yaml.safe_load(cfg.to_yaml())) == cfg
    assert Config().experiment.seeds == [2847391, 6190452, 3748291, 9182736, 5647382]
    assert Config().experiment.seed == 2847391
    assert load_config(None, ["experiment.seeds=[1, 2]"]).experiment.seeds == [1, 2]
    with pytest.raises(TypeError):
        load_config(None, ["experiment.seeds=[1, abc]"])


def test_model_shapes_and_sparse_head():
    model = ProtoQPM(num_classes=5, in_dim=24, hidden_size=32, n_features=16, n_prototypes=10).eval()
    tokens = torch.randn(3, 17, 24)
    out = model(tokens)
    assert out.logits.shape == (3, 5) and out.maps.shape == (3, 10, 16) and out.embeddings.shape == (3, 16, 16)
    sel = torch.tensor([1, 4, 7])
    weight = torch.eye(5, 3)
    model.make_sparse(sel, weight, torch.zeros(3), torch.ones(3))
    out2 = model(tokens)
    assert torch.allclose(out2.logits, out2.scores[:, sel] @ weight.t())


@pytest.mark.parametrize("opts", [
    {},
    {"n_layers": 0},
    {"n_layers": 1, "use_batch_norm": False, "activation": "relu"},
    {"n_layers": 3, "activation": "tanh"},
    {"proto_similarity_method": "log_l2", "feature_maps_focus": "center_relu", "pooling_type": "avg"},
    {"proto_similarity_method": "rbf", "apply_relu": False, "feature_maps_focus": "none",
     "pooling_type": "smooth_max", "init_method": "soft_max", "proto_init_strat": "normal"},
])
def test_head_options(opts):
    model = ProtoQPM(num_classes=4, in_dim=24, hidden_size=32, n_features=16, n_prototypes=6, **opts)
    out = model(torch.randn(3, 10, 24))
    embed = 24 if opts.get("n_layers") == 0 else 16
    assert out.logits.shape == (3, 4) and out.maps.shape == (3, 6, 9) and out.embeddings.shape == (3, 9, embed)
    out.logits.sum().backward()
    assert model.prototypes.grad is not None
    if opts.get("pooling_type") == "smooth_max":
        assert model.pooling.alpha.grad is not None


def test_default_head_matches_reference():
    """Default options = the original ProtoQPM head (cosine, ReLU, above-mean mask, max)."""
    model = ProtoQPM(num_classes=3, in_dim=8, hidden_size=12, n_features=6, n_prototypes=5).eval()
    tokens = torch.randn(2, 5, 8)
    emb = model.mlp(tokens[:, :-1])
    sim = torch.einsum("bne,pe->bpn", torch.nn.functional.normalize(emb, dim=-1),
                       torch.nn.functional.normalize(model.prototypes, dim=-1)).relu()
    ref = (sim * (sim > sim.mean(-1, keepdim=True))).max(-1).values
    assert torch.allclose(model(tokens).scores, ref, atol=1e-6)


def test_global_token_is_ignored():
    """Changing the global token changes nothing, in training (BatchNorm) or evaluation."""
    model = ProtoQPM(num_classes=3, in_dim=8, hidden_size=12, n_features=6, n_prototypes=5)
    tokens = torch.randn(4, 5, 8)
    other = tokens.clone()
    other[:, -1] = torch.randn(4, 8) * 100
    for train in (True, False):
        model.train(train)
        torch.manual_seed(0)
        a = model(tokens).logits
        torch.manual_seed(0)
        b = model(other).logits
        assert torch.allclose(a, b)
    bn = model.mlp[1].bn
    model.train()
    before = bn.running_mean.clone()
    model(tokens)
    model2 = ProtoQPM(num_classes=3, in_dim=8, hidden_size=12, n_features=6, n_prototypes=5)
    model2.load_state_dict({**model.state_dict(), "mlp.1.bn.running_mean": before,
                            "mlp.1.bn.num_batches_tracked": model2.mlp[1].bn.num_batches_tracked})
    model2.train()(other)
    assert torch.allclose(model2.mlp[1].bn.running_mean, bn.running_mean)


def test_losses():
    frozen = torch.randn(2, 9, 8)
    assert losses.conservation_of_similarity(frozen, frozen) < 1e-6
    other = torch.randn(2, 9, 8)
    full = losses.conservation_of_similarity(frozen, other)
    assert 0 < losses.conservation_of_similarity(frozen, other, pair_fraction=0.25) < 2 and full > 0
    emb = torch.randn(2, 9, 4)
    protos = torch.randn(6, 4, requires_grad=True)
    loss = losses.prototype_grounding(emb, protos, torch.tensor([0, 2, 5]), 0.3, 0.5)
    loss.backward()
    assert protos.grad[[1, 3, 4]].abs().sum() == 0  # only selected prototypes move


def _write_fake_cache(cfg, train, n_per_class, n_classes=3, n_tokens=17, dim=24, seed=0):
    rng = np.random.RandomState(seed + int(train))
    labels = np.repeat(np.arange(n_classes), n_per_class)
    centers = np.random.RandomState(123).randn(n_classes, dim)
    tokens = rng.randn(len(labels), n_tokens, dim) + 2 * centers[labels][:, None]
    out = cache_dir(cfg, train)
    out.mkdir(parents=True)
    np.save(out / "tokens.npy", tokens.astype(np.float16))
    np.save(out / "labels.npy", labels)
    meta = {"paths": [f"img_{i}.jpg" for i in range(len(labels))],
            "class_names": [f"class_{c}" for c in range(n_classes)], "boxes": None}
    (out / "meta.json").write_text(json.dumps(meta))


def _gurobi_available():
    try:
        import gurobipy as gp
        gp.Model().dispose()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _gurobi_available(), reason="no usable Gurobi license")
def test_full_pipeline(tmp_path):
    cfg = load_config(None, [
        f"experiment.output_dir={json.dumps(str(tmp_path / 'runs'))}", "experiment.device=cpu",
        f"data.cache_dir={json.dumps(str(tmp_path / 'cache'))}", f"data.root={json.dumps(str(tmp_path))}",
        "data.num_workers=0", "model.hidden_size=32", "model.n_features=16", "model.n_prototypes=8",
        "dense.epochs=3", "finetune.epochs=2", "qpm.n_prototypes_selected=4", "qpm.n_prototypes_per_class=2", "qpm.time_limit=30.0",
    ])
    _write_fake_cache(cfg, True, 12)
    _write_fake_cache(cfg, False, 4)
    from protoqpm.evaluate import reference_config
    _write_fake_cache(reference_config(cfg), True, 12, n_tokens=10, dim=8)
    (tmp_path / "images.txt").write_text("")
    (tmp_path / "attributes").mkdir()
    (tmp_path / "attributes/class_attribute_labels_continuous.txt").write_text(
        "\n".join(" ".join(str(v) for v in row) for row in np.random.RandomState(0).rand(3, 5)))
    results = run(cfg)
    for key in ("dense_test_acc", "finetune_test_acc", "final_test_acc", "qpm", "metrics"):
        assert key in results
    run_dir = cfg.run_dir
    for name in ("config.yaml", "Trained_DenseModel.pth", "Results_DenseModel.json", "training_logs_dense.csv",
                 "ft/qpm_constants_saved/sel.pt", "ft/qpm_constants_saved/weight.pt",
                 "ft/qpm_constants_saved/qpm_stats.pt", "ft/qpm_sol.json",
                 "ft/qpm_4_2_FinetunedModel.pth", "ft/Results_qpm_4_2_FinetunedModel.json",
                 "ft/training_logs_finetune.csv", "ft/projection/prototype_info.json",
                 "ft/projection/Results_qpm_4_2_FinetunedModel_knn.json", "metrics.json"):
        assert (run_dir / name).is_file(), name
    model, ckpt = load_checkpoint(run_dir / "ft/projection/models/qpm_4_2_FinetunedModel_knn.pth")
    assert model.is_sparse and len(model.selection) == 4
    assert (model.classifier.weight.sum(1) == 2).all()
    assert ckpt["projected"] and len(ckpt["prototypes"]) == 8
    assert set(results["metrics"]) == {"finetune", "projection"}
    assert "simulability" in results["metrics"]["projection"]
    # resuming does not redo anything
    assert run(cfg)["final_test_acc"] == results["final_test_acc"]


def test_clique_search_survives_deep_recursion():
    """ramsey_R2 recurses once per node; 1500 nodes exceed Python's default limit of 1000."""
    import networkx as nx
    from protoqpm import qpm
    clique = qpm._approx_max_clique(nx.complete_graph(1500), 10)
    assert len(clique) >= 10
    assert sys.getrecursionlimit() == 1000  # restored afterwards
