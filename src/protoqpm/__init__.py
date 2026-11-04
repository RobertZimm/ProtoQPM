"""ProtoQPM: prototype-based Quadratic Programming Models on frozen DINOv2 features."""
from .config import Config, load_config
from .model import ProtoQPM
from .predict import Predictor
from .train import evaluate, load_checkpoint, run

__all__ = ["Config", "load_config", "ProtoQPM", "Predictor", "run", "evaluate", "load_checkpoint"]
__version__ = "0.1.0"
