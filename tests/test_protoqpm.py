"""Fast tests on synthetic cached features (no backbone download, no GPU).

The pipeline test needs a working Gurobi license; the size-limited license
shipped with recent ``gurobipy`` wheels is enough for the tiny problem here.
"""
import json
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
    cfg = load_config(path, ["finetune.lr=1", "experiment.name=abc"])
    assert cfg.finetune.epochs == 3 and cfg.finetune.lr == 1.0 and cfg.experiment.name == "abc"
    assert cfg.finetune.weight_decay == 1e-3  # YAML 1.1 reads 1e-3 as a string; it is coerced
    assert load_config(None, ["finetune.lr=1e-4"]).finetune.lr == 1e-4
    with pytest.raises(KeyError):
        load_config(None, ["finetune.epoch=3"])
    with pytest.raises(TypeError):
        load_config(None, ["finetune.epochs=abc"])
    assert from_dict(yaml.safe_load(cfg.to_yaml())) == cfg


def test_model_shapes_and_sparse_head():
    model = ProtoQPM(num_classes=5, in_dim=24, hidden_size=32, embed_dim=16, n_prototypes=10).eval()
    tokens = torch.randn(3, 17, 24)
    out = model(tokens)
    assert out.logits.shape == (3, 5) and out.maps.shape == (3, 10, 16) and out.embeddings.shape == (3, 16, 16)
    sel = torch.tensor([1, 4, 7])
    weight = torch.eye(5, 3)
    model.make_sparse(sel, weight, torch.zeros(3), torch.ones(3))
    out2 = model(tokens)
    assert torch.allclose(out2.logits, out2.scores[:, sel] @ weight.t())


def test_losses():
    frozen = torch.randn(2, 9, 8)
    assert losses.conservation_of_similarity(frozen, frozen) < 1e-6
    emb = torch.randn(2, 9, 4)
    protos = torch.randn(6, 4, requires_grad=True)
    loss = losses.representative_prototype(emb, protos, torch.tensor([0, 2, 5]), 0.3, 0.5)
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
        "data.num_workers=0", "model.hidden_size=32", "model.embed_dim=16", "model.n_prototypes=8",
        "dense.epochs=3", "finetune.epochs=2", "qpm.n_features=4", "qpm.n_per_class=2", "qpm.time_limit=30.0",
    ])
    _write_fake_cache(cfg, True, 12)
    _write_fake_cache(cfg, False, 4)
    results = run(cfg)
    for key in ("dense_test_acc", "finetune_test_acc", "final_test_acc", "qpm"):
        assert key in results
    model, ckpt = load_checkpoint(cfg.run_dir / "model.pt")
    assert model.is_sparse and len(model.selection) == 4
    assert (model.classifier.weight.sum(1) == 2).all()
    assert ckpt["projected"] and len(ckpt["prototypes"]) == 8
    # resuming does not redo anything
    assert run(cfg)["final_test_acc"] == results["final_test_acc"]
