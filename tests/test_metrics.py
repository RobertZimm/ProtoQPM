"""Interpretability metrics: closed-form cases and the metrics stage on a fake cache."""
import json

import numpy as np
import pytest
import torch

from protoqpm import metrics
from protoqpm.config import load_config
from protoqpm.evaluate import reference_config, stage_metrics
from protoqpm.model import ProtoQPM
from test_protoqpm import _write_fake_cache


def _reference_cka(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    return ((x.T @ y).norm() ** 2 / ((x.T @ x).norm() * (y.T @ y).norm())).item()


def test_streaming_cka_matches_the_direct_formula_and_its_invariances():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(300, 12, generator=g, dtype=torch.float64)
    y = x[:, :8] @ torch.randn(8, 6, generator=g, dtype=torch.float64) + 0.3 * torch.randn(300, 6, generator=g,
                                                                                             dtype=torch.float64)
    cka = metrics.StreamingLinearCKA(12, 6)
    for i in range(0, 300, 64):  # batching does not matter
        cka.update(x[i:i + 64], y[i:i + 64])
    assert cka.compute() == pytest.approx(_reference_cka(x, y), abs=1e-5)
    q, _ = torch.linalg.qr(torch.randn(6, 6, generator=g, dtype=torch.float64))
    same = metrics.StreamingLinearCKA(12, 6)
    same.update(x, 3.0 * y @ q + 5.0)  # orthogonal transform, isotropic scale, offset
    assert same.compute() == pytest.approx(cka.compute(), abs=1e-5)


def test_class_independence_single_class_detector_and_shared_prototype():
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    features = torch.tensor([[1.0, 1.0], [1.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    features[:, 1] = torch.tensor([1.0, 2.0, 1.0, 2.0, 1.0, 2.0])
    ci = metrics.ClassIndependence(3)
    ci.update(features[:3], labels[:3])
    ci.update(features[3:], labels[3:])
    out = ci.compute()
    # prototype 0 fires on class 0 only: independence 0; prototype 1 on all equally: 1 - 1/3
    assert out["class_independence_min"] == pytest.approx(0.0)
    assert out["class_independence"] == pytest.approx((0.0 + 2 / 3) / 2)
    assert out["class_independence_entropy"] == pytest.approx(0.5)


def test_structural_grounding_rewards_sharing_between_similar_classes():
    gt = np.zeros((4, 4))
    gt[0, 1] = gt[1, 0] = 0.9
    gt[2, 3] = gt[3, 2] = 0.1
    shared = torch.tensor([[1.0, 1.0, 0, 0], [1.0, 1.0, 0, 0], [0, 0, 1.0, 1.0], [0, 0, 1.0, 1.0]])
    disjoint = torch.eye(4)
    assert metrics.structural_grounding(shared, gt, top_k=1) == pytest.approx(1 / 0.9)
    assert metrics.structural_grounding(disjoint, gt, top_k=1) == pytest.approx(0.0)


def test_spatial_diversity_counts_distinct_peaks():
    weight = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])  # class 0: 2 prototypes, class 1: 3
    maps = torch.zeros(2, 3, 4)
    maps[0, 0, 0] = maps[0, 1, 0] = 1.0                       # class-0 image: both peak on patch 0
    maps[1, 0, 0] = maps[1, 1, 1] = maps[1, 2, 2] = 1.0       # class-1 image: three distinct peaks
    sid = metrics.SpatialDiversity(weight, ks=(2, 3, 5))
    assert sid.ks == [2, 3]                                    # k=5 exceeds every class
    sid.update(maps, torch.tensor([0, 1]))
    out = sid.compute()
    assert out["sid_max@2"] == pytest.approx((0.5 + 1.0) / 2)
    assert out["sid_max@3"] == pytest.approx(1.0)              # only the class-1 image has 3
    assert 0 < out["sid_avg@3"] <= 1


def test_spearman_and_grid_map():
    a = torch.tensor([0.1, 0.4, 0.2, 0.9])
    assert metrics.spearman(a, a * 2 + 1) == pytest.approx(1.0)
    assert metrics.spearman(a, -a) == pytest.approx(-1.0)
    # 16x16 model grid onto the 14x14 DINOv3 grid, with Python's half-to-even round
    rows = (metrics.grid_index_map((16, 16), (14, 14)).view(16, 16)[:, 0] // 14).tolist()
    assert rows == [0, 1, 2, 3, 4, 4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13]


def test_simulability_is_one_when_the_reference_agrees():
    g = torch.Generator().manual_seed(0)
    patches = torch.randn(3000, 8, generator=g)
    protos = torch.randn(3, 8, generator=g)
    # reference = the adapter space itself: activation order and reference similarity agree
    # up to the anchor, so the correlation is high; a random reference gives ~0
    same = metrics.simulability(patches, protos, torch.nn.functional.normalize(patches, dim=1), bps=1000)
    rand = metrics.simulability(patches, protos, torch.nn.functional.normalize(torch.randn(3000, 8, generator=g),
                                                                               dim=1), bps=1000)
    assert same["simulability"] > 0.8 and abs(rand["simulability"]) < 0.2


def _fake_run(tmp_path):
    cfg = load_config(None, [
        f"experiment.output_dir={json.dumps(str(tmp_path / 'runs'))}", "experiment.device=cpu",
        f"data.cache_dir={json.dumps(str(tmp_path / 'cache'))}", f"data.root={json.dumps(str(tmp_path))}",
        "data.num_workers=0", "metrics.batch_size=5", "metrics.sid_ks=[2, 5]",
    ])
    _write_fake_cache(cfg, True, 12)
    _write_fake_cache(cfg, False, 4)
    _write_fake_cache(reference_config(cfg), True, 12, n_tokens=10, dim=8, seed=5)  # 3x3 reference grid
    (tmp_path / "images.txt").write_text("")
    (tmp_path / "attributes").mkdir()
    (tmp_path / "attributes/class_attribute_labels_continuous.txt").write_text(
        "\n".join(" ".join(str(v) for v in row) for row in np.random.RandomState(0).rand(3, 5)))
    return cfg


def test_metrics_stage_on_a_fake_cache(tmp_path):
    from protoqpm.data import TokenDataset, cache_dir
    cfg = _fake_run(tmp_path)
    train, test = TokenDataset(cache_dir(cfg, True)), TokenDataset(cache_dir(cfg, False))
    torch.manual_seed(0)
    model = ProtoQPM(3, in_dim=24, hidden_size=32, n_features=16, n_prototypes=8)
    weight = torch.tensor([[1.0, 1.0, 0, 0], [0, 1.0, 1.0, 0], [0, 0, 1.0, 1.0]])
    model.make_sparse(torch.tensor([1, 3, 4, 6]), weight, torch.zeros(4), torch.ones(4))
    out = stage_metrics(cfg, {"finetune": model}, train, test, torch.device("cpu"))["finetune"]
    for key in ("class_independence", "class_independence_min", "linear_cka", "sid_max@2", "sid_avg@2",
                "structural_grounding", "simulability"):
        assert key in out, key
    assert "sid_max@5" not in out
    assert 0 <= out["class_independence_min"] <= out["class_independence"] <= 1
    assert 0 <= out["linear_cka"] <= 1 and -1 <= out["simulability"] <= 1
