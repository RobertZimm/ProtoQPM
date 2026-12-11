"""Legacy-checkpoint converter on a synthetic run in the legacy layout."""
import pytest
import torch
import yaml

from protoqpm.converter import check_supported, convert, legacy_to_config
from protoqpm.model import ProtoQPM
from protoqpm.train import load_checkpoint

C, D, P, K = 200, 768, 12, 8


def _legacy_cfg(**model):
    return {
        "arch": "dinov2", "model_type": "base_reg", "dataset": "CUB2011", "sldd_mode": "qpm",
        "use_prototypes": True, "seed": 3,
        "data": {"img_size": 224, "crop": True},
        "model": {"n_layers": 2, "hidden_size": 32, "n_features": 16, "use_batch_norm": True,
                  "use_dropout": False, "activation": "gelu", "n_prototypes": P, "proto_method": "other",
                  "arch": "linear", "arch_type": "normal", "feature_maps_focus": "above_mean_mask",
                  "pooling_type": "max", "proto_similarity_method": "cosine", **model},
        "dense": {"epochs": 15, "batch_size": 32, "start_lr": 0.001, "weight_decay": 0.0007, "dropout": 0.2},
        "finetune": {"n_features": K, "n_per_class": 2, "use_normalisation": True, "epochs": 15,
                     "start_lr": 0.005, "weight_decay": 0.0008, "batch_size": 16, "mip_gap": 0.005,
                     "time_limit": 10800, "rpl_weight": 1, "rpl_temperature": 0.3, "rpl_worst_k_fraction": 0.1},
        "projection": {"use_projection": True, "functional_mode": "knn"},
    }


def _to_legacy(state):
    """ProtoQPM state dict -> legacy key names (seq.*, proto_layer.*, sldd_layer.*)."""
    out = {}
    for k, v in state.items():
        if k.startswith("mlp."):
            out["seq." + k[4:]] = v
        elif k == "prototypes":
            out["proto_layer.prototypes"] = v
            out["proto_layer._previous_prototypes"] = torch.zeros_like(v)
        elif k.startswith("classifier."):
            out["sldd_layer." + k[11:]] = v
    return out


@pytest.fixture
def legacy_run(tmp_path):
    cfg = _legacy_cfg()
    run = tmp_path / "CUB2011" / "0"
    (run / "ft" / "qpm_constants_saved").mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    model = ProtoQPM(num_classes=C, in_dim=D, hidden_size=32, n_features=16, n_prototypes=P).eval()
    torch.save(_to_legacy(model.state_dict()), run / "Trained_DenseModel.pth")
    sel = torch.arange(K)
    weight = (torch.rand(C, K) > 0.7).float()
    mean, std = torch.randn(K), torch.rand(K) + 0.5
    torch.save(sel, run / "ft/qpm_constants_saved/sel.pt")
    torch.save(weight, run / "ft/qpm_constants_saved/weight.pt")
    legacy = _to_legacy(model.state_dict())
    del legacy["sldd_layer.weight"], legacy["sldd_layer.bias"]
    legacy.update({"sldd_layer.layer.weight": weight, "sldd_layer.mean": mean, "sldd_layer.std": std})
    models = run / "ft/projection/models"
    models.mkdir(parents=True)
    torch.save(legacy, models / f"qpm_{K}_2_FinetunedModel_knn.pth")
    torch.save(legacy, run / f"ft/qpm_{K}_2_FinetunedModel.pth")
    return run, model, (sel, weight, mean, std)


def test_convert_dense_and_qpm(legacy_run, tmp_path):
    run, model, (sel, weight, mean, std) = legacy_run
    x = torch.randn(2, 17, D)
    out = convert(run / "Trained_DenseModel.pth", tmp_path / "dense.pth")
    dense, ckpt = load_checkpoint(out)
    assert not dense.is_sparse and torch.allclose(dense(x).logits, model(x).logits)
    assert ckpt["config"]["experiment"]["seed"] == 3 and ckpt["config"]["data"]["dataset"] == "cub"

    out = convert(run, tmp_path / "final.pth")  # run folder -> the projected model
    final, ckpt = load_checkpoint(out)
    model.make_sparse(sel, weight, mean, std)
    assert final.is_sparse and ckpt["projected"]
    assert torch.allclose(final(x).logits, model(x).logits, atol=1e-6)
    assert ckpt["config"]["qpm"]["n_prototypes_selected"] == K and len(ckpt["class_names"]) == C
    assert ckpt["config"]["finetune"]["pg_weight"] == 1.0 and ckpt["config"]["finetune"]["pg_temperature"] == 0.3


def test_dropout_index_mapping_and_options():
    cfg = legacy_to_config(_legacy_cfg(n_layers=3, use_dropout=True, pooling_type="smooth_max",
                                           feature_maps_focus=None, init_method="soft_max"))
    assert cfg.model.n_layers == 3 and cfg.model.feature_maps_focus == "none"
    from protoqpm.converter import _mlp_index_map
    mapping = _mlp_index_map(_legacy_cfg(n_layers=3, use_dropout=True))
    assert mapping == {0: 0, 1: 1, 2: 2, 4: 3, 5: 4, 6: 5, 8: 6, 9: 7, 10: 8}  # dropout at 3 and 7


def test_input_norm_follows_the_legacy_config():
    cfg = legacy_to_config(_legacy_cfg())
    assert cfg.data.normalization == "dataset_minmax" and cfg.data.dataset_stats == "cub2011"
    imagenet = _legacy_cfg()
    imagenet["data"]["input_norm"] = "imagenet"
    assert legacy_to_config(imagenet).data.normalization == "imagenet"


def test_unsupported_models_are_refused():
    with pytest.raises(ValueError, match="relu_shift"):
        check_supported(_legacy_cfg(relu_shift=0.1))
    with pytest.raises(ValueError, match="arch"):
        check_supported(_legacy_cfg(arch="transformer"))
    bad = _legacy_cfg()
    bad["sldd_mode"] = "qsenn"
    with pytest.raises(ValueError, match="sldd_mode"):
        check_supported(bad)


def test_convert_to_safetensors(legacy_run, tmp_path):
    """A .safetensors output loads to the same model and carries dataset-relative prototype sources."""
    import json

    import pytest

    from protoqpm import hub
    run, model, (sel, weight, mean, std) = legacy_run
    info = {str(p): {"img_path": f"/somewhere/private/train/class_{p % C}/img_{p}.jpg", "spatial_idx": p,
                     "spatial_location": {"h": p // 4, "w": p % 4}} for p in range(P)}
    (run / "ft/projection/prototype_info.json").write_text(json.dumps(info))
    x = torch.randn(2, 17, D)

    pth = convert(run, tmp_path / "final.pth")
    out = convert(run, tmp_path / "final.safetensors")
    final, ckpt = load_checkpoint(out)
    reference, ref_ckpt = load_checkpoint(pth)
    assert final.is_sparse and ckpt["projected"]
    assert torch.equal(final(x).logits, reference(x).logits)
    assert {k: v for k, v in ckpt.items() if k != "state_dict"} == \
        json.loads(json.dumps({k: v for k, v in ref_ckpt.items() if k != "state_dict"}))

    sources = ckpt["prototypes"]
    assert len(sources) == P and sources[3]["image"] == f"class_{3 % C}/img_3.jpg"
    assert sources[3]["patch_row"] == 0 and sources[3]["patch_col"] == 3
    assert [s["selected"] for s in sources] == [p in set(sel.tolist()) for p in range(P)]
    assert "private" not in json.dumps({k: v for k, v in ckpt.items() if k != "state_dict"})

    again = hub.export(pth, tmp_path / "exported.safetensors")
    assert torch.equal(load_checkpoint(again)[0](x).logits, reference(x).logits)

    assert hub.is_released_name("dinov2_base_reg/cub/200_6/seed_2847391")
    assert hub.is_released_name("siglip2_base/cub_uncropped/200_6/seed_2847391/finetune")
    assert not hub.is_released_name("runs/cub/final.pth") and not hub.is_released_name("cub/200_6/seed_2847391")
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pth")
