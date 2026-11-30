"""Network output -> final binary mask at the original image resolution."""

import math
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def prob_to_logit(threshold: float) -> float:
    """Probability threshold -> equivalent threshold on logits (0.5 -> 0.0)."""
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold must be in (0, 1), got {threshold}")
    return math.log(threshold / (1.0 - threshold))


def upsample_logits(logits: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    """(C, h, w) logits -> (C, H, W) by bilinear interpolation (done on logits, before the threshold)."""
    return F.interpolate(logits[None].float(), size=size, mode="bilinear", align_corners=False)[0]


def logits_to_mask(logit_map: torch.Tensor, size: Tuple[int, int], threshold: float = 0.5) -> torch.Tensor:
    """(h, w) logits of one target -> boolean (H, W) mask: upsample, then sigmoid(x) > threshold."""
    return upsample_logits(logit_map[None], size)[0] > prob_to_logit(threshold)


def flip_tta(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Average logits of the image and of its horizontal mirror."""
    logits = model(images)
    flipped = model(torch.flip(images, dims=[3]))
    return (logits + torch.flip(flipped, dims=[3])) / 2.0


def to_png_array(mask: torch.Tensor) -> np.ndarray:
    """Boolean mask -> uint8 array with 255 for the bird and 0 for the background."""
    return mask.to(torch.uint8).mul_(255).cpu().numpy()


def save_mask_png(mask: torch.Tensor, root: Path, key: str) -> Path:
    """Write `<root>/<key>.png` as a single-channel 0/255 PNG (key keeps the relative path)."""
    out_path = Path(root) / f"{key}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_png_array(mask)).save(out_path)
    return out_path


__all__ = ["prob_to_logit", "upsample_logits", "logits_to_mask", "flip_tta", "to_png_array", "save_mask_png"]
