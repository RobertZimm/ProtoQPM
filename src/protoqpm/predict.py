"""Inference on raw images with a trained ProtoQPM model."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from PIL import Image

from .backbone import extract_tokens, load_backbone
from .backbone import input_normalization
from .config import from_dict
from .data import image_transform
from .train import load_checkpoint, resolve_device


@dataclass
class PrototypeEvidence:
    prototype: int              # prototype index in the model
    score: float                # standardised activation (what the classifier sums)
    activation: float           # raw max cosine activation in [0, 1]
    heatmap: torch.Tensor       # (side, side) activation map over the image patches
    source: dict | None = None  # training patch the prototype was projected to


@dataclass
class Prediction:
    label: int
    class_name: str
    probabilities: torch.Tensor                 # (C,)
    top: list[tuple[str, float]]                # top-k (class name, probability)
    evidence: list[PrototypeEvidence] = field(default_factory=list)  # prototypes of the predicted class


class Predictor:
    """Loads backbone + ProtoQPM head and explains predictions with prototypes.

    >>> predictor = Predictor("runs/cub/ft/projection/models/qpm_200_6_FinetunedModel_knn.pth")
    >>> pred = predictor("bird.jpg")
    >>> pred.class_name, [e.prototype for e in pred.evidence]
    """

    def __init__(self, checkpoint: str | Path, device: str = "auto"):
        self.device = resolve_device(device)
        self.model, ckpt = load_checkpoint(checkpoint)
        self.model.to(self.device)
        cfg = ckpt["config"]
        self.class_names: list[str] = ckpt["class_names"]
        self.prototype_sources = {p["prototype"]: p for p in (ckpt.get("prototypes") or [])}
        config = from_dict(cfg)
        self.backbone = load_backbone(config.backbone, config.data.img_size, self.device)
        self.transform = image_transform(config.data.img_size, *input_normalization(config))

    @torch.no_grad()
    def __call__(self, image: str | Path | Image.Image, top_k: int = 5) -> Prediction:
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        out = self.model(extract_tokens(self.backbone, x))
        probs = out.logits.softmax(-1)[0].cpu()
        label = int(probs.argmax())
        values, idx = probs.topk(min(top_k, len(probs)))
        pred = Prediction(label=label, class_name=self.class_names[label], probabilities=probs,
                          top=[(self.class_names[i], float(v)) for v, i in zip(values, idx)])
        if self.model.is_sparse:
            head = self.model.classifier
            side = int(round(out.maps.shape[-1] ** 0.5))
            standardised = (out.scores[0, head.selection] - head.mean) / head.std.clamp(min=1e-6)
            for k in torch.nonzero(head.weight[label]).flatten().tolist():
                p = int(head.selection[k])
                pred.evidence.append(PrototypeEvidence(
                    prototype=p, score=float(standardised[k]), activation=float(out.scores[0, p]),
                    heatmap=out.maps[0, p].reshape(side, side).cpu(),
                    source=self.prototype_sources.get(p)))
            pred.evidence.sort(key=lambda e: -e.score)
        return pred
