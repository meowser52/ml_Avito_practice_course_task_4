"""Image grids for TensorBoard and the report: image | ground truth | prediction overlay."""

import logging
from typing import Sequence

import torch
from torchvision.utils import make_grid

logger = logging.getLogger(__name__)


def denormalize(images: torch.Tensor, mean: Sequence[float], std: Sequence[float]) -> torch.Tensor:
    mean_t = torch.tensor(list(mean), device=images.device).view(1, -1, 1, 1)
    std_t = torch.tensor(list(std), device=images.device).view(1, -1, 1, 1)
    return (images * std_t + mean_t).clamp(0.0, 1.0)


def overlay(images: torch.Tensor, masks: torch.Tensor, color: Sequence[float], alpha: float = 0.5) -> torch.Tensor:
    """images (B,3,H,W) in [0,1], masks (B,H,W) bool -> tinted images."""
    color_t = torch.tensor(list(color), device=images.device).view(1, 3, 1, 1)
    m = masks[:, None].float() * alpha
    return images * (1 - m) + color_t * m


def comparison_grid(
    images: torch.Tensor,
    gt_masks: torch.Tensor,
    pred_masks: torch.Tensor,
    mean: Sequence[float],
    std: Sequence[float],
) -> torch.Tensor:
    """Rows of [image, GT overlay (green), prediction overlay (red)] -> (3, H', W') grid."""
    rgb = denormalize(images.float().cpu(), mean, std)
    gt = overlay(rgb, gt_masks.cpu().bool(), (0.0, 1.0, 0.0))
    pred = overlay(rgb, pred_masks.cpu().bool(), (1.0, 0.0, 0.0))
    tiles = torch.stack([rgb, gt, pred], dim=1).flatten(0, 1)
    return make_grid(tiles, nrow=3, padding=2, pad_value=1.0)


__all__ = ["denormalize", "overlay", "comparison_grid"]
