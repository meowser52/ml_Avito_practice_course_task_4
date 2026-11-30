"""IoU exactly as graded: per image |P&G| / |P|G|; both empty -> 1, one empty -> 0; mean over images."""

import logging
from collections import defaultdict
from typing import Dict, List, Union

import numpy as np
import torch

logger = logging.getLogger(__name__)

ArrayLike = Union[np.ndarray, torch.Tensor]


def iou_score(pred: ArrayLike, gt: ArrayLike) -> float:
    """IoU of two boolean masks of the same shape, with the empty-mask convention above.

    Works on numpy arrays (single-threaded) or torch tensors (on their device); mixed inputs
    are converted to numpy.
    """
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: prediction {tuple(pred.shape)} vs ground truth {tuple(gt.shape)}")
    if isinstance(pred, torch.Tensor) and isinstance(gt, torch.Tensor):
        p, g = pred.bool(), gt.to(pred.device).bool()
        union = int((p | g).sum())
        intersection = int((p & g).sum()) if union else 0
    else:
        p_np = (pred.cpu().numpy() if isinstance(pred, torch.Tensor) else np.asarray(pred)).astype(bool)
        g_np = (gt.cpu().numpy() if isinstance(gt, torch.Tensor) else np.asarray(gt)).astype(bool)
        union = int(np.logical_or(p_np, g_np).sum())
        intersection = int(np.logical_and(p_np, g_np).sum()) if union else 0
    if union == 0:
        return 1.0
    return intersection / union


class IoUMeter:
    """Collects per-image IoU values for several named variants."""

    def __init__(self) -> None:
        self.values: Dict[str, List[float]] = defaultdict(list)

    def update(self, name: str, value: float) -> None:
        self.values[name].append(float(value))

    def mean(self, name: str) -> float:
        vals = self.values.get(name, [])
        return float(np.mean(vals)) if vals else float("nan")

    def summary(self) -> Dict[str, float]:
        return {name: self.mean(name) for name in sorted(self.values)}

    def count(self, name: str) -> int:
        return len(self.values.get(name, []))


__all__ = ["iou_score", "IoUMeter"]
