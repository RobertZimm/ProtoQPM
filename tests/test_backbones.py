"""Backbone registry and loaders, with randomly initialised weights (no downloads)."""
from types import SimpleNamespace

import pytest
import torch

from protoqpm import backbone as bb
from protoqpm.config import load_config


def _cfg(tmp_path, arch, model_type):
    return SimpleNamespace(arch=arch, model_type=model_type, weights_dir=str(tmp_path), weights="")


def _save(tmp_path, spec, model):
    path = tmp_path / spec.arch / spec.weights
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def _random_weights(tmp_path, spec):
    """Write a random checkpoint where the loader expects the real one."""
    if spec.arch == "dinov2":
        from protoqpm.upstream.dinov2.models import vision_transformer as vits
        _save(tmp_path, spec, getattr(vits, spec.builder)(patch_size=14, img_size=518,
                                                          num_register_tokens=spec.n_regs, block_chunks=0,
                                                          init_values=1e-5))
    elif spec.arch == "dino":
        from protoqpm.upstream.dino import vision_transformer as vits
        _save(tmp_path, spec, getattr(vits, spec.builder)(patch_size=spec.patch_size))
    elif spec.arch == "dinov3":
        from protoqpm.upstream.dinov3.hub import backbones as hub
        _save(tmp_path, spec, getattr(hub, spec.builder)(pretrained=False))
    elif spec.arch == "resnet50":
        from torchvision.models import resnet50
        _save(tmp_path, spec, resnet50())


@pytest.mark.parametrize("arch,model_type,n_patches", [
    ("dinov2", "small", 256),
    ("dinov2", "small_reg", 256),
    ("dino", "small", 196),
    ("dinov3", "small", 196),
    ("dinov3", "convnext_tiny", 49),
    ("resnet50", "imagenet", 49),
])
def test_loaders_produce_tokens(tmp_path, arch, model_type, n_patches):
    spec = bb.get_spec(arch, model_type)
    _random_weights(tmp_path, spec)
    model = bb.load_backbone(_cfg(tmp_path, arch, model_type), image_size=224)
    tokens = bb.extract_tokens(model, torch.randn(2, 3, 224, 224))
    assert tokens.shape == (2, n_patches + 1, spec.embed_dim)
    assert not any(p.requires_grad for p in model.parameters())


def test_registry_and_errors(tmp_path):
    assert ("dinov2", "base_reg") in bb.REGISTRY
    assert bb.get_spec("dinov2", "dinotxt_large").base == "large_reg"
    assert {s.arch for s in bb.list_backbones()} == {
        "dinov2", "dinov3", "dino", "ijepa", "siglip2", "neco", "sinder", "resnet50"}
    with pytest.raises(ValueError, match="Available"):
        bb.get_spec("dinov2", "huge")
    with pytest.raises(ValueError, match="Unknown backbone.arch"):
        bb.get_spec("vgg", "16")
    with pytest.raises(FileNotFoundError, match="gated"):  # DINOv3 has no public URL
        bb.weights_file(bb.get_spec("dinov3", "base"), str(tmp_path))


def test_normalization():
    cfg = load_config(None, ["backbone.arch=siglip2", "backbone.model_type=base"])
    assert bb.input_normalization(cfg) == (bb.IMAGENET_MEAN, bb.IMAGENET_STD)
    cfg = load_config(None, ["backbone.arch=siglip2", "backbone.model_type=base", "data.normalization=backbone"])
    assert bb.input_normalization(cfg) == (bb.SIGLIP_MEAN, bb.SIGLIP_STD)


def test_partial_load_strips_prefixes():
    model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Linear(3, 2))
    state = {"state_dict": {f"model.backbone.{k}": torch.zeros_like(v) for k, v in model.state_dict().items()}}
    bb._load_partial(model, state, "test")
    assert all((v == 0).all() for v in model.state_dict().values())
    with pytest.raises(RuntimeError):
        bb._load_partial(model, {"other": torch.zeros(1)}, "test")
