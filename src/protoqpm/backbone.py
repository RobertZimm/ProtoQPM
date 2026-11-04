"""Frozen backbones.

Every image becomes a token tensor of shape ``(n_patches + 1, dim)``: the
final-layer patch tokens followed by one global token. The global token is the
CLS token where the encoder has one, otherwise the mean over the patch tokens
(iJEPA, SigLIP2). Register /
storage tokens are dropped.

A backbone is selected by ``(arch, model_type)``:

=========  ==========================================================================
arch       model_type
=========  ==========================================================================
dinov2     small, small_reg, base, base_reg, large, large_reg, giant, giant_reg, dinotxt_large
dinov3     small, small_plus, base, large, huge_plus, 7b, convnext_tiny,
           convnext_small, convnext_base, convnext_large, dinotxt_large
dino       small, base, small_8, base_8
ijepa      h14_in1k, h16_in1k, g16_in22k, h14_in22k
siglip2    base
neco       small, small_reg, base, base_reg
sinder     default
resnet50   imagenet
=========  ==========================================================================

The model code of DINO, DINOv2, DINOv3 and iJEPA is vendored under
``protoqpm.upstream`` (see the LICENSE file in each sub-folder), so no
``torch.hub`` repository is fetched at run time. Weights are read from
``<weights_dir>/<arch>/<file>`` and downloaded there automatically when a
public URL exists (see :func:`describe_weights`).
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import torch
from torch import nn

log = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)

_FB = "https://dl.fbaipublicfiles.com"
_NECO = "https://huggingface.co/FunAILab/NeCo/resolve/main"
_SINDER_URL = "https://drive.google.com/file/d/1g0Aq5qXYuMmVrN9-gGwC9ybwlCDFAw-l/view"
_DINOV3_URL = "https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/"


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Spec:
    arch: str
    model_type: str
    embed_dim: int
    patch_size: int | None          # None: grid depends on the network (ConvNeXt, ResNet)
    has_cls_token: bool = True
    weights: str = ""               # file name under <weights_dir>/<arch>/
    url: str = ""                   # public download URL ("" = manual download)
    builder: str = ""               # constructor name in the vendored code
    n_regs: int = 0                 # DINOv2 register tokens
    img_size: int = 224             # iJEPA: resolution the positional embedding was built for
    hf_id: str = ""                 # SigLIP2: Hugging Face model id
    base: str = ""                  # neco/sinder: DINOv2 model they finetune; dinotxt: ViT entry
    extra: tuple = ()               # extra files (dinotxt head)


def _dinov2(model_type, builder, size, embed_dim, regs):
    file = f"dinov2_vit{size}14{'_reg4' if regs else ''}_pretrain.pth"
    return Spec("dinov2", model_type, embed_dim, 14, weights=file, builder=builder, n_regs=regs,
                url=f"{_FB}/dinov2/dinov2_vit{size}14{'_reg4' if regs else ''}/{file}")


def _dino(model_type, file, builder, patch, embed_dim):
    return Spec("dino", model_type, embed_dim, patch, weights=file, builder=builder,
                url=f"{_FB}/dino/{file.removesuffix('.pth')}/{file}")


def _dinov3(model_type, file, builder, embed_dim, patch=16):
    return Spec("dinov3", model_type, embed_dim, patch, weights=file, builder=builder)


def _ijepa(model_type, file, builder, patch, img, embed_dim):
    return Spec("ijepa", model_type, embed_dim, patch, has_cls_token=False, weights=file,
                builder=builder, img_size=img, url=f"{_FB}/ijepa/{file}")


def _neco(model_type, hf_path, base, embed_dim):
    return Spec("neco", model_type, embed_dim, 14, weights=Path(hf_path).name.replace(
        "neco_on_", f"neco_{model_type}_"), url=f"{_NECO}/{hf_path}", base=base)


_SPECS = [
    _dinov2("small", "vit_small", "s", 384, 0),
    _dinov2("small_reg", "vit_small", "s", 384, 4),
    _dinov2("base", "vit_base", "b", 768, 0),
    _dinov2("base_reg", "vit_base", "b", 768, 4),
    _dinov2("large", "vit_large", "l", 1024, 0),
    _dinov2("large_reg", "vit_large", "l", 1024, 4),
    _dinov2("giant", "vit_giant2", "g", 1536, 0),
    _dinov2("giant_reg", "vit_giant2", "g", 1536, 4),
    # DINOTxt on DINOv2: its vision tower is the DINOv2 ViT-L/14 reg4 backbone, and the
    # features come from that backbone (not the text-aligned head), so it loads large_reg
    Spec("dinov2", "dinotxt_large", 1024, 14, base="large_reg"),
    _dinov3("small", "dinov3_vits16_pretrain_lvd1689m-08c60483.pth", "dinov3_vits16", 384),
    _dinov3("small_plus", "dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth", "dinov3_vits16plus", 384),
    _dinov3("base", "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth", "dinov3_vitb16", 768),
    _dinov3("large", "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth", "dinov3_vitl16", 1024),
    _dinov3("huge_plus", "dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth", "dinov3_vith16plus", 1280),
    _dinov3("7b", "dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth", "dinov3_vit7b16", 4096),
    _dinov3("convnext_tiny", "dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth", "dinov3_convnext_tiny", 768, None),
    _dinov3("convnext_small", "dinov3_convnext_small_pretrain_lvd1689m-296db49d.pth", "dinov3_convnext_small", 768, None),
    _dinov3("convnext_base", "dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth", "dinov3_convnext_base", 1024, None),
    _dinov3("convnext_large", "dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth", "dinov3_convnext_large", 1536, None),
    Spec("dinov3", "dinotxt_large", 1024, 16, base="large",
         weights="dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth",
         builder="dinov3_vitl16_dinotxt_tet1280d20h24l"),
    _dino("small", "dino_deitsmall16_pretrain.pth", "vit_small", 16, 384),
    _dino("base", "dino_vitbase16_pretrain.pth", "vit_base", 16, 768),
    _dino("small_8", "dino_deitsmall8_pretrain.pth", "vit_small", 8, 384),
    _dino("base_8", "dino_vitbase8_pretrain.pth", "vit_base", 8, 768),
    _ijepa("h14_in1k", "IN1K-vit.h.14-300e.pth.tar", "vit_huge", 14, 224, 1280),
    _ijepa("h16_in1k", "IN1K-vit.h.16-448px-300e.pth.tar", "vit_huge", 16, 448, 1280),
    _ijepa("g16_in22k", "IN22K-vit.g.16-600e.pth.tar", "vit_giant", 16, 224, 1408),
    _ijepa("h14_in22k", "IN22K-vit.h.14-900e.pth.tar", "vit_huge", 14, 224, 1280),
    Spec("siglip2", "base", 768, 16, has_cls_token=False, hf_id="google/siglip2-base-patch16-224"),
    _neco("small", "vit-small/dinov2-architectures/neco_on_dinov2_vit14_model.ckpt", "small", 384),
    _neco("small_reg", "vit-small/dinov2-architectures/neco_on_dinov2r_vit14_model.ckpt", "small_reg", 384),
    _neco("base", "vit-base/dino-architectures/neco_on_dinov2_vit14_model.ckpt", "base", 768),
    _neco("base_reg", "vit-base/dinov2-architectures/neco_on_dinov2r_vit14_model.ckpt", "base_reg", 768),
    Spec("sinder", "default", 1536, 14, weights="sinder.pth", base="giant"),
    Spec("resnet50", "imagenet", 2048, None, weights="resnet50-0676ba61.pth",  # torchvision IMAGENET1K_V1
         url="https://download.pytorch.org/models/resnet50-0676ba61.pth"),
]
REGISTRY: dict[tuple[str, str], Spec] = {(s.arch, s.model_type): s for s in _SPECS}


def get_spec(arch: str, model_type: str) -> Spec:
    try:
        return REGISTRY[(arch, model_type)]
    except KeyError:
        known = sorted({a for a, _ in REGISTRY})
        if arch not in known:
            raise ValueError(f"Unknown backbone.arch={arch!r}. Available: {known}") from None
        types = sorted(m for a, m in REGISTRY if a == arch)
        raise ValueError(f"Unknown backbone.model_type={model_type!r} for arch {arch!r}. "
                         f"Available: {types}") from None


def list_backbones() -> list[Spec]:
    return list(_SPECS)


def default_normalization(spec: Spec) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Input statistics the backbone was pretrained with."""
    return (SIGLIP_MEAN, SIGLIP_STD) if spec.arch == "siglip2" else (IMAGENET_MEAN, IMAGENET_STD)


# Per-dataset image statistics for ``data.normalization = "dataset_minmax"``.
DATASET_STATS = {
    "imagenet": (IMAGENET_MEAN, IMAGENET_STD),
    "cub2011": ((0.4853, 0.4964, 0.4295), (0.2300, 0.2258, 0.2625)),
    "traveling_birds": ((0.4584, 0.4369, 0.3957), (0.2610, 0.2569, 0.2722)),
    "stanford_cars": ((0.4593, 0.4466, 0.4453), (0.2920, 0.2910, 0.2988)),
    "fgvc_aircraft": ((0.4827, 0.5130, 0.5352), (0.2236, 0.2170, 0.2478)),
}


def input_normalization(cfg) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """``(mean, std)`` for ``cfg.data.normalization``.

    * ``imagenet``: ImageNet statistics for every backbone
    * ``backbone``: each backbone's own pretraining statistics (differs only for SigLIP2)
    * ``dataset_minmax``: the statistics of ``data.dataset_stats``; the image is then
      min-max rescaled to [0, 1] (see :func:`uses_minmax`)
    """
    if cfg.data.normalization == "imagenet":
        return IMAGENET_MEAN, IMAGENET_STD
    if cfg.data.normalization == "backbone":
        return default_normalization(get_spec(cfg.backbone.arch, cfg.backbone.model_type))
    if cfg.data.normalization == "dataset_minmax":
        if cfg.data.dataset_stats not in DATASET_STATS:
            raise ValueError(f"data.dataset_stats must be one of {sorted(DATASET_STATS)}, "
                             f"got {cfg.data.dataset_stats!r}")
        return DATASET_STATS[cfg.data.dataset_stats]
    raise ValueError(f"data.normalization must be 'imagenet', 'backbone' or 'dataset_minmax', "
                     f"got {cfg.data.normalization!r}")


def uses_minmax(cfg) -> bool:
    return cfg.data.normalization == "dataset_minmax"


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------

def _is_url(path: str) -> bool:
    return urlparse(path).scheme in ("http", "https")


def _manual_hint(spec: Spec) -> str:
    if spec.arch == "dinov3":
        return (f"DINOv3 weights are gated: request access at {_DINOV3_URL}, then download "
                f"{spec.weights} from the e-mailed links (or set backbone.weights to the e-mailed URL).")
    if spec.arch == "sinder":
        return f"Download sinder.pth from the SINDER release ({_SINDER_URL})."
    return "Download it from the backbone's official release."


def weights_file(spec: Spec, weights_dir: str, override: str = "", file: str | None = None,
                 url: str | None = None) -> Path:
    """Local path of a checkpoint, downloading it first when a URL is known."""
    file = file or spec.weights
    url = spec.url if url is None else url
    if override:
        if _is_url(override):
            url, file = override, Path(urlparse(override).path).name
        else:
            path = Path(override).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"backbone.weights={override!r} does not exist.")
            return path
    path = Path(weights_dir).expanduser() / spec.arch / file
    if path.is_file():
        return path
    if not url:
        raise FileNotFoundError(f"Weights for {spec.arch}/{spec.model_type} not found at {path}. "
                                + _manual_hint(spec))
    path.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s -> %s", url.split("?")[0], path)
    tmp = path.with_name(path.name + ".part")
    torch.hub.download_url_to_file(url, str(tmp), progress=True)
    os.replace(tmp, path)
    return path


def describe_weights(spec: Spec, weights_dir: str) -> str:
    if spec.arch == "siglip2":
        return f"Hugging Face {spec.hf_id} (downloaded automatically into {weights_dir}/siglip2)"
    if spec.arch == "dinov2" and spec.base:
        spec = get_spec("dinov2", spec.base)
    where = Path(weights_dir).expanduser() / spec.arch / spec.weights
    return f"{where} ({'auto-download' if spec.url else 'manual download'})"


def _load_state(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def _load_partial(model: nn.Module, state: dict, name: str) -> None:
    """``strict=False`` load that refuses to silently load nothing (finetuned checkpoints)."""
    if isinstance(state.get("state_dict"), dict):  # Lightning checkpoints
        state = state["state_dict"]
    own = model.state_dict()
    for prefix in ("", "module.", "model.", "backbone.", "model.backbone.", "student.backbone.",
                   "teacher.backbone.", "feature_extractor.model."):
        cand = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        hits = [k for k in cand if k in own and own[k].shape == cand[k].shape]
        if len(hits) >= 0.5 * len(own):
            missing = [k for k in own if k not in hits]
            model.load_state_dict({k: cand[k] for k in hits}, strict=False)
            log.info("%s: loaded %d/%d tensors (prefix %r)%s", name, len(hits), len(own), prefix,
                     f", kept pretrained values for {len(missing)}" if missing else "")
            return
    raise RuntimeError(f"{name}: checkpoint keys do not match the model "
                       f"(first keys: {list(state)[:5]})")


# ---------------------------------------------------------------------------
# Loaders: each returns a module mapping images to (patches (B,N,D), cls (B,D) | None)
# ---------------------------------------------------------------------------

class _ForwardFeatures(nn.Module):
    """Models whose ``forward_features`` returns the DINOv2/DINOv3 token dict."""

    def __init__(self, model: nn.Module, features: Callable | None = None):
        super().__init__()
        self.model = model
        self._features = features

    def forward(self, x):
        out = (self._features or self.model.forward_features)(x)
        return out["x_norm_patchtokens"], out["x_norm_clstoken"]


class _DINO(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x, is_training=True)  # (B, 1 + N, D), layer-normed
        return out[:, 1:], out[:, 0]


class _PatchesOnly(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x), None


class _SigLIP2(nn.Module):
    def __init__(self, model, image_size: int):
        super().__init__()
        self.model = model
        self.interpolate = image_size != model.config.image_size

    def forward(self, x):
        kwargs = {"interpolate_pos_encoding": True} if self.interpolate else {}
        return self.model(pixel_values=x, **kwargs).last_hidden_state, None


class _ResNet(nn.Module):
    """Last-stage ResNet feature map as patch tokens; global average pool as global token."""

    def __init__(self, model):
        super().__init__()
        self.body = nn.Sequential(*list(model.children())[:-2])

    def forward(self, x):
        fmap = self.body(x)  # (B, C, h, w)
        patches = fmap.flatten(2).transpose(1, 2)
        return patches, patches.mean(dim=1)


def _build_dinov2(spec: Spec, path: Path, strict: bool = True) -> nn.Module:
    from .upstream.dinov2.models import vision_transformer as vits
    kwargs = dict(patch_size=14, img_size=518, num_register_tokens=spec.n_regs, init_values=1e-5,
                  block_chunks=0)
    if spec.builder == "vit_giant2":
        kwargs["ffn_layer"] = "swiglufused"  # as in the official ViT-g/14 release
    model = getattr(vits, spec.builder)(**kwargs)
    model.load_state_dict(_load_state(path), strict=strict)
    # positional-embedding interpolation of the original ProtoQPM feature stores
    model.interpolate_antialias = False
    model.interpolate_offset = 0.1
    return model


def _load_dinov2(spec, cfg):
    if spec.base:  # dinotxt_large: the DINOv2 backbone it is built on
        spec = get_spec("dinov2", spec.base)
    path = weights_file(spec, cfg.weights_dir, cfg.weights)
    return _ForwardFeatures(_build_dinov2(spec, path))


def _load_finetuned_dinov2(spec, cfg):
    """NeCo / SINDER: official DINOv2 weights, overwritten by the finetuned checkpoint."""
    base = get_spec("dinov2", spec.base)
    model = _build_dinov2(base, weights_file(base, cfg.weights_dir))
    _load_partial(model, _load_state(weights_file(spec, cfg.weights_dir, cfg.weights)),
                  f"{spec.arch}/{spec.model_type}")
    if spec.arch == "sinder":
        model.interpolate_antialias = True  # as in SINDER's own loader
    return _ForwardFeatures(model)


def _load_dinov3(spec, cfg):
    from .upstream.dinov3.hub import backbones as hub
    if spec.model_type == "dinotxt_large":
        from .upstream.dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l
        vit = get_spec("dinov3", spec.base)
        head = weights_file(spec, cfg.weights_dir, cfg.weights)
        backbone_path = weights_file(vit, cfg.weights_dir)
        model, _tokenizer = dinov3_vitl16_dinotxt_tet1280d20h24l(
            weights=str(head), backbone_weights=str(backbone_path))
        return _ForwardFeatures(model, model.visual_model.backbone.forward_features)
    model = getattr(hub, spec.builder)(pretrained=False)
    model.load_state_dict(_load_state(weights_file(spec, cfg.weights_dir, cfg.weights)), strict=True)
    return _ForwardFeatures(model)


def _load_dino(spec, cfg):
    from .upstream.dino import vision_transformer as vits
    model = getattr(vits, spec.builder)(patch_size=spec.patch_size)
    model.load_state_dict(_load_state(weights_file(spec, cfg.weights_dir, cfg.weights)), strict=True)
    return _DINO(model)


def _load_ijepa(spec, cfg, image_size):
    from .upstream.ijepa import vision_transformer as vits
    model = getattr(vits, spec.builder)(patch_size=spec.patch_size, img_size=image_size)
    ckpt = torch.load(weights_file(spec, cfg.weights_dir, cfg.weights), map_location="cpu",
                      weights_only=False)
    state = {k.removeprefix("module."): v for k, v in ckpt["target_encoder"].items()}
    if image_size != spec.img_size:
        # The positional embedding is a fixed 2-D sin-cos table, so the one built for the
        # requested grid is used instead of the checkpoint's table for its native grid.
        log.info("ijepa/%s was trained at %d px; using the sin-cos positional embedding for %d px",
                 spec.model_type, spec.img_size, image_size)
        state.pop("pos_embed")
        model.load_state_dict(state, strict=False)
    else:
        model.load_state_dict(state, strict=True)
    return _PatchesOnly(model)


def _load_siglip2(spec, cfg, image_size):
    try:
        from transformers import AutoModel
    except ImportError as e:  # pragma: no cover
        raise ImportError("SigLIP2 needs Hugging Face transformers: pip install 'protoqpm[siglip]'") from e
    model = AutoModel.from_pretrained(spec.hf_id, cache_dir=str(Path(cfg.weights_dir).expanduser() / "siglip2"))
    return _SigLIP2(model.vision_model, image_size)


def _load_resnet(spec, cfg):
    from torchvision.models import resnet50
    model = resnet50()
    model.load_state_dict(_load_state(weights_file(spec, cfg.weights_dir, cfg.weights)))
    return _ResNet(model)


def load_backbone(backbone_cfg, image_size: int = 224, device: str | torch.device = "cpu") -> nn.Module:
    """Build a frozen backbone from a ``[backbone]`` config section (dataclass or dict).

    The returned module maps ``(B, 3, H, W)`` images to ``(patches, cls_or_None)``.
    """
    if isinstance(backbone_cfg, dict):
        from types import SimpleNamespace
        backbone_cfg = SimpleNamespace(**backbone_cfg)
    spec = get_spec(backbone_cfg.arch, backbone_cfg.model_type)
    log.info("Loading backbone %s/%s", spec.arch, spec.model_type)
    if spec.arch == "dinov2":
        model = _load_dinov2(spec, backbone_cfg)
    elif spec.arch in ("neco", "sinder"):
        model = _load_finetuned_dinov2(spec, backbone_cfg)
    elif spec.arch == "dinov3":
        model = _load_dinov3(spec, backbone_cfg)
    elif spec.arch == "dino":
        model = _load_dino(spec, backbone_cfg)
    elif spec.arch == "ijepa":
        model = _load_ijepa(spec, backbone_cfg, image_size)
    elif spec.arch == "siglip2":
        model = _load_siglip2(spec, backbone_cfg, image_size)
    elif spec.arch == "resnet50":
        model = _load_resnet(spec, backbone_cfg)
    else:  # pragma: no cover
        raise ValueError(spec.arch)
    model.spec = spec
    model.requires_grad_(False)
    return model.eval().to(device)


@torch.no_grad()
def extract_tokens(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """``(B, 3, H, W)`` normalised images -> ``(B, n_patches + 1, dim)`` tokens.

    The last token is the CLS token, or the patch-token mean for CLS-less encoders.
    """
    patches, cls = backbone(images)
    if cls is None:
        cls = patches.mean(dim=1)
    return torch.cat([patches, cls.unsqueeze(1)], dim=1).float()
