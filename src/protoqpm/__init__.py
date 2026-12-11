"""ProtoQPM: prototype-based Quadratic Programming Models on frozen DINOv2 features."""
from .config import Config, load_config
from .model import ProtoQPM
from .predict import Predictor
from .train import evaluate, load_checkpoint, run

load_pretrained = load_checkpoint  # reads released model names, e.g. "dinov2_base_reg/cub/200_6/seed_2847391"

__all__ = ["Config", "load_config", "ProtoQPM", "Predictor", "run", "evaluate", "load_checkpoint", "load_pretrained"]
__version__ = "0.1.0"
