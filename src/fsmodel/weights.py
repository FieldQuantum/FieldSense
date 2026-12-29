"""Weights file: torch.save({"format": "fsmodel-weights-1", "state_dict": {...}}), tensors only (loads with weights_only=True)."""
from __future__ import annotations

import torch

from .model import FSModel

FORMAT = "fsmodel-weights-1"


def load_model(path, device="cpu") -> FSModel:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob.get("format") != FORMAT:
        raise ValueError(f"not an {FORMAT} file: {path}")
    model = FSModel()
    model.load_state_dict({k: v.to(torch.float32) for k, v in blob["state_dict"].items()}, strict=True)
    return model.to(device).eval()
