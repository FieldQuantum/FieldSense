"""FSmodel: a machine-learning interatomic potential (inference)."""
from .calculator import FSCalculator, build_graph, rotations
from .model import FSModel
from .weights import load_model

__all__ = ["FSCalculator", "FSModel", "build_graph", "load_model", "rotations"]
__version__ = "0.5.1"
